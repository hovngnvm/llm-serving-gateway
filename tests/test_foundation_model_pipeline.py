"""Tests for dataset validator, train smoke-test, eval engine, manifest builder, and CLI runner."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import httpx
import yaml

from training.run_pipeline import run_pipeline
from training.src.config_schema import PipelineConfig, load_pipeline_config
from training.src.dataset_validator import DatasetValidator
from training.src.eval_engine import EvalEngine
from training.src.manifest_builder import ManifestBuilder
from training.src.train_engine import TrainEngine
from training.src.utils.paths import PROJECT_ROOT, resolve_path


def _build_isolated_config(
    tmp_root: Path,
    raw_records: list[dict[str, object]] | None = None,
) -> tuple[str, PipelineConfig]:
    dev_cfg_path = PROJECT_ROOT / "training" / "configs" / "dev.yaml"
    raw_cfg = yaml.safe_load(dev_cfg_path.read_text(encoding="utf-8"))

    records = raw_records or [
        {
            "instruction": "Trích xuất giao dịch.",
            "input": "Chuyển khoản CCCD 079123456789 SĐT 0912345678 số tiền 5000000 VND.",
            "output": json.dumps({"transaction_type": "TRANSFER", "amount": 5000000, "currency": "VND"}),
        },
        {
            "instruction": "Trích xuất giao dịch.",
            "input": "Nạp tiền STK 1903456789012 số tiền 2000000 VND.",
            "output": json.dumps({"transaction_type": "DEPOSIT", "amount": 2000000, "currency": "VND"}),
        },
        {
            "instruction": "Trích xuất giao dịch.",
            "input": "Rút tiền tại ATM số tiền 1000000 VND.",
            "output": json.dumps({"transaction_type": "WITHDRAW", "amount": 1000000, "currency": "VND"}),
        },
    ]
    raw_path = tmp_root / "raw.jsonl"
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    raw_cfg["dataset"]["raw_data_path"] = str(raw_path)
    raw_cfg["dataset"]["processed_dir"] = str(tmp_root / "processed")
    raw_cfg["training"]["output_dir"] = str(tmp_root / "runs" / "dev")
    cfg_path = tmp_root / "dev_test.yaml"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, allow_unicode=True), encoding="utf-8")
    return str(cfg_path), load_pipeline_config(str(cfg_path))


class TestFoundationModelPipeline(unittest.TestCase):
    def test_dataset_validation_aligns_user_assistant_pii_and_keeps_numbers(self) -> None:
        """Check aligned PII placeholders across user/assistant while preserving numeric JSON fields."""
        records = [
            {
                "instruction": "sys",
                "input": "Khách hàng CCCD 079123456789 chuyển khoản SĐT 0912345678 số tiền 5000000",
                "output": json.dumps({"sender_id": "079123456789", "amount": 5000000, "currency": "VND"}),
            },
            {
                "instruction": "sys",
                "input": "Khách hàng CCCD 001999888777 nạp tiền số tiền 3000000",
                "output": json.dumps({"sender_id": "001999888777", "amount": 3000000, "currency": "VND"}),
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            _, cfg = _build_isolated_config(Path(td), raw_records=records)
            report = DatasetValidator(cfg.dataset, seed=cfg.seed).process()

            self.assertEqual(report["status"], "success")
            self.assertEqual(report["train_sample_count"], 1)
            self.assertEqual(report["val_sample_count"], 1)

            combined_lines = (
                resolve_path(report["artifacts"]["train_file"]).read_text(encoding="utf-8").splitlines()
                + resolve_path(report["artifacts"]["val_file"]).read_text(encoding="utf-8").splitlines()
            )
            parsed_samples = [json.loads(line) for line in combined_lines]
            combined_text = "\n".join(combined_lines)
            self.assertNotIn("079123456789", combined_text)
            self.assertNotIn("0912345678", combined_text)
            self.assertIn("CITIZEN_ID", report["pii_audit_counts"])

            aligned_sample = next(s for s in parsed_samples if "<PHONE_NUMBER_1>" in s["messages"][1]["content"])
            assistant_json = json.loads(aligned_sample["messages"][2]["content"])
            self.assertEqual(assistant_json["sender_id"], "<CITIZEN_ID_1>")
            self.assertIs(type(assistant_json["amount"]), int)
            self.assertEqual(assistant_json["amount"], 5000000)

    def test_dataset_validator_rejects_fewer_than_two_samples(self) -> None:
        """Verify DatasetValidator fails cleanly when fewer than 2 unique samples exist."""
        with tempfile.TemporaryDirectory() as td:
            _, cfg = _build_isolated_config(
                Path(td),
                raw_records=[{"instruction": "sys", "input": "CCCD 079123456789", "output": "{}"}],
            )
            with self.assertRaises(ValueError):
                DatasetValidator(cfg.dataset, seed=42).process()

    def test_train_dry_run_smoke_and_manifest_contract(self) -> None:
        """Check dry-run, LoRA artifact creation, and manifest.json contract cleanly in isolation."""
        with tempfile.TemporaryDirectory() as td:
            _, cfg = _build_isolated_config(Path(td))
            dataset_report = DatasetValidator(cfg.dataset, seed=cfg.seed).process()
            train_engine = TrainEngine(cfg)

            dry_run = train_engine.execute_dry_run(dataset_report["artifacts"]["train_file"])
            self.assertEqual(dry_run["status"], "passed")
            self.assertGreater(dry_run["trainable_parameters"], 0)

            smoke_res = train_engine.execute_contract_verification()
            self.assertEqual(smoke_res["status"], "success")
            adapter_dir = resolve_path(smoke_res["adapter_dir"])
            self.assertTrue((adapter_dir / "adapter_config.json").exists())
            self.assertTrue((adapter_dir / "adapter_model.bin").exists())

            manifest = ManifestBuilder(cfg).build_manifest(dataset_report=dataset_report, train_report=smoke_res)
            self.assertEqual(manifest["manifest_version"], "1.0.0")
            self.assertEqual(manifest["pipeline_name"], cfg.pipeline_name)
            self.assertEqual(manifest["intent_routing"]["adapter_name"], "financial_adapter")
            self.assertTrue((resolve_path(cfg.training.output_dir) / "manifest.json").exists())

    def test_eval_engine_offline_and_live_mode(self) -> None:
        """Verify offline schema check leaves live metrics None and live eval aligns prompts & usage=None."""
        with tempfile.TemporaryDirectory() as td:
            _, cfg = _build_isolated_config(Path(td))
            ds_report = DatasetValidator(cfg.dataset, seed=cfg.seed).process()
            val_file = ds_report["artifacts"]["val_file"]

            eval_engine = EvalEngine(cfg)
            with patch.object(eval_engine, "probe_live_server", return_value=False):
                offline_res = eval_engine.evaluate(val_file)
            self.assertEqual(offline_res["execution_mode"], "offline_schema_check_only")
            self.assertIsNone(offline_res["benchmark_results"]["base_zero_shot"]["json_validity_rate"])
            self.assertIsNone(offline_res["benchmark_results"]["lora_adapter"]["avg_latency_ms"])
            self.assertEqual(offline_res["benchmark_results"]["dataset_contract_check"]["ground_truth_valid_json_rate"], 100.0)

            mock_resp = MagicMock(spec=httpx.Response)
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": '{"transaction_type": "TRANSFER"}'}}],
                "usage": None,
            }
            with patch.object(eval_engine, "probe_live_server", return_value=True), \
                 patch.object(httpx.Client, "post", return_value=mock_resp) as mock_post:
                live_res = eval_engine.evaluate(val_file)
                _, _, fallback_tokens = eval_engine.query_model("ping")

            self.assertEqual(live_res["execution_mode"], "live_llm_inference")
            self.assertEqual(mock_post.call_count, 2 * live_res["val_sample_count"] + 1)
            self.assertEqual(live_res["benchmark_results"]["base_zero_shot"]["json_validity_rate"], 100.0)
            self.assertEqual(live_res["benchmark_results"]["lora_adapter"]["json_validity_rate"], 100.0)
            self.assertGreaterEqual(fallback_tokens, 1)
            base_msgs = mock_post.call_args_list[0].kwargs["json"]["messages"]
            lora_msgs = mock_post.call_args_list[1].kwargs["json"]["messages"]
            self.assertEqual(base_msgs[0]["content"], lora_msgs[0]["content"])

    def test_eval_engine_evaluate_json_payload_contract(self) -> None:
        """Check evaluate_json_payload across valid float tolerance, partial < 0.70, invalid JSON, and non-dict."""
        with tempfile.TemporaryDirectory() as td:
            _, cfg = _build_isolated_config(Path(td))
            engine = EvalEngine(cfg)
            gt = {"transaction_type": "TRANSFER", "amount": 100.0, "currency": "VND", "sender_account": "<BANK_ACCOUNT_1>"}

            valid, comp, acc = engine.evaluate_json_payload(
                '```json\n{"transaction_type": "transfer", "amount": 100.0005, "currency": "VND", "sender_account": "<BANK_ACCOUNT_1>"}\n```',
                gt,
            )
            self.assertEqual((valid, comp, acc), (True, True, 1.0))

            p_valid, p_comp, p_acc = engine.evaluate_json_payload('{"transaction_type": "TRANSFER", "amount": 100.0}', gt)
            self.assertEqual((p_valid, p_comp, p_acc), (True, False, 0.5))

            self.assertEqual(engine.evaluate_json_payload("{bad json", gt), (False, False, 0.0))
            self.assertEqual(engine.evaluate_json_payload('[{"amount": 100}]', gt), (False, False, 0.0))

    def test_cli_orchestrator_smoke_test(self) -> None:
        """Check full CLI pipeline run writes manifest and evaluation_report in isolated temp dir."""
        with tempfile.TemporaryDirectory() as td:
            cfg_path, cfg = _build_isolated_config(Path(td))
            with patch.object(EvalEngine, "probe_live_server", return_value=False):
                run_pipeline(cfg_path, mode="smoke-test", target_stage=0)

            out_dir = resolve_path(cfg.training.output_dir)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            eval_report = json.loads((out_dir / "eval" / "evaluation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["manifest_version"], "1.0.0")
            self.assertEqual(eval_report["status"], "success")
