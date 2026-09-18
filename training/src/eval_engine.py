"""Evaluate base and LoRA models on JSON validity, schema compliance, field accuracy, and latency."""

import os
import json
import time
from pathlib import Path
from typing import Any
import httpx
from training.src.config_schema import PipelineConfig
from training.src.utils.paths import resolve_path
from training.src.utils.logger import get_logger

logger = get_logger(__name__)

PROBE_TIMEOUT_SECONDS = 2.0
QUERY_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_EVAL_TOKENS = 256
COMPLIANCE_THRESHOLD = 0.70
FLOAT_EQUALS_EPSILON = 1e-3


class EvalEngine:
    def __init__(
        self,
        config: PipelineConfig,
        endpoint_url: str | None = None
    ) -> None:
        self.config = config
        self.endpoint_url = endpoint_url or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        self.output_dir = resolve_path(config.training.output_dir)
        self.eval_dir = self.output_dir / "eval"
        self._client: httpx.Client | None = None

    def get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(timeout=QUERY_TIMEOUT_SECONDS)
        return self._client

    def probe_live_server(self) -> bool:
        """Return True if the inference server responds on /models."""
        try:
            res = self.get_client().get(f"{self.endpoint_url}/models", timeout=PROBE_TIMEOUT_SECONDS)
            return res.status_code == 200
        except Exception:
            return False

    def query_model(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model_name: str | None = None
    ) -> tuple[str, float, int]:
        """Send a chat completion request and return (text, latency_ms, completion_tokens)."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        target_model = model_name or self.config.model.base_model_name
        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": DEFAULT_MAX_EVAL_TOKENS,
        }

        t_start = time.perf_counter()
        try:
            res = self.get_client().post(f"{self.endpoint_url}/chat/completions", json=payload)
            latency_ms = (time.perf_counter() - t_start) * 1000
            if res.status_code == 200:
                data = res.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                raw_tokens = usage.get("completion_tokens")
                tokens = int(raw_tokens) if isinstance(raw_tokens, (int, float)) else len(content.split())
                return content, round(latency_ms, 2), max(1, tokens)
            else:
                return f"HTTP_ERROR_{res.status_code}", round(latency_ms, 2), 0
        except Exception as e:
            latency_ms = (time.perf_counter() - t_start) * 1000
            return f"CONNECTION_ERROR: {e}", round(latency_ms, 2), 0

    def evaluate_json_payload(self, text_output: str, ground_truth: dict[str, Any]) -> tuple[bool, bool, float]:
        """Compare model output against ground truth and return (is_valid_json, is_compliant, field_accuracy)."""
        cleaned = text_output.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            parsed = json.loads(cleaned)
            is_valid_json = isinstance(parsed, dict)
        except Exception:
            return False, False, 0.0

        if not is_valid_json:
            return False, False, 0.0

        gt_keys = set(ground_truth.keys())
        parsed_keys = set(parsed.keys())
        matched_keys = gt_keys.intersection(parsed_keys)
        is_compliant = (len(matched_keys) / max(1, len(gt_keys))) >= COMPLIANCE_THRESHOLD

        correct_fields = 0
        for k, gt_val in ground_truth.items():
            if k in parsed:
                p_val = parsed[k]
                if str(p_val).strip().lower() == str(gt_val).strip().lower():
                    correct_fields += 1
                elif isinstance(gt_val, (int, float)) and isinstance(p_val, (int, float)):
                    if abs(float(gt_val) - float(p_val)) < FLOAT_EQUALS_EPSILON:
                        correct_fields += 1

        field_acc = correct_fields / max(1, len(gt_keys))
        return True, is_compliant, field_acc

    def evaluate(self, val_path: str, adapter_path: str | None = None) -> dict[str, Any]:
        """Run evaluation across the validation split."""
        logger.info("Executing Stage 3: Evaluation Engine (Base Zero-Shot vs LoRA Fine-Tuned)...")
        start_time = time.time()
        val_file = resolve_path(val_path)

        if not val_file.exists():
            raise FileNotFoundError(f"Validation dataset not found: {val_path}")

        val_samples = []
        with open(val_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    val_samples.append(json.loads(line))

        sample_count = len(val_samples)
        if sample_count == 0:
            raise ValueError(f"Validation dataset at {val_path} is empty.")

        parsed_ground_truths = []
        for sample in val_samples:
            target_str = next((m["content"] for m in sample["messages"] if m["role"] == "assistant"), "{}")
            try:
                parsed_gt = json.loads(target_str) if isinstance(target_str, str) else target_str
            except Exception:
                parsed_gt = {"raw": target_str}
            parsed_ground_truths.append(parsed_gt)

        is_live = self.probe_live_server()
        execution_mode = "live_llm_inference" if is_live else "offline_schema_check_only"
        logger.info(f"Evaluation Mode: {execution_mode.upper()} (vLLM reachable: {is_live})")

        predictions_log = []

        system_instruction = (
            "You are an expert financial transaction extraction engine. "
            "Extract transaction details from the user input into a strict JSON object with keys: "
            "transaction_type, amount, currency, sender_name, sender_account, receiver_name, receiver_account, timestamp."
        )

        if is_live:
            base_valid_count, base_comp_count, base_acc_sum, base_latencies = 0, 0, 0.0, []
            lora_valid_count, lora_comp_count, lora_acc_sum, lora_latencies = 0, 0, 0.0, []

            for idx, (sample, gt) in enumerate(zip(val_samples, parsed_ground_truths)):
                user_prompt = next((m["content"] for m in sample["messages"] if m["role"] == "user"), "")
                sample_system_prompt = next(
                    (m["content"] for m in sample["messages"] if m["role"] == "system"),
                    system_instruction,
                )

                base_output, base_lat, _ = self.query_model(
                    user_prompt, system_prompt=sample_system_prompt, temperature=0.0
                )
                lora_output, lora_lat, _ = self.query_model(
                    user_prompt,
                    system_prompt=sample_system_prompt,
                    temperature=0.0,
                    model_name=self.config.intent_routing.adapter_name,
                )

                base_is_valid, base_is_comp, base_field_acc = self.evaluate_json_payload(base_output, gt)
                lora_is_valid, lora_is_comp, lora_field_acc = self.evaluate_json_payload(lora_output, gt)

                base_valid_count += int(base_is_valid)
                base_comp_count += int(base_is_comp)
                base_acc_sum += base_field_acc
                base_latencies.append(base_lat)

                lora_valid_count += int(lora_is_valid)
                lora_comp_count += int(lora_is_comp)
                lora_acc_sum += lora_field_acc
                lora_latencies.append(lora_lat)

                predictions_log.append({
                    "sample_id": idx + 1,
                    "input_prompt": user_prompt,
                    "ground_truth": gt,
                    "base_zero_shot_pred": base_output,
                    "lora_adapter_pred": lora_output,
                    "latencies_ms": {"base": base_lat, "lora": lora_lat},
                })

            n = max(1, sample_count)
            benchmark_results = {
                "base_zero_shot": {
                    "description": "Base Model Zero-Shot Prompting",
                    "json_validity_rate": round((base_valid_count / n) * 100, 2),
                    "schema_compliance_rate": round((base_comp_count / n) * 100, 2),
                    "field_level_accuracy": round((base_acc_sum / n) * 100, 2),
                    "avg_latency_ms": round(sum(base_latencies) / max(1, len(base_latencies)), 2),
                },
                "lora_adapter": {
                    "description": "Fine-Tuned LoRA Domain Adapter",
                    "json_validity_rate": round((lora_valid_count / n) * 100, 2),
                    "schema_compliance_rate": round((lora_comp_count / n) * 100, 2),
                    "field_level_accuracy": round((lora_acc_sum / n) * 100, 2),
                    "avg_latency_ms": round(sum(lora_latencies) / max(1, len(lora_latencies)), 2),
                },
            }
            summary_conclusion = (
                f"Evaluation Complete: LoRA achieved {benchmark_results['lora_adapter']['json_validity_rate']}% JSON validity "
                f"vs {benchmark_results['base_zero_shot']['json_validity_rate']}% Base Zero-Shot. "
                f"Average Latency: {benchmark_results['lora_adapter']['avg_latency_ms']}ms."
            )
        else:
            gt_valid_count = sum(
                1 for gt in parsed_ground_truths if isinstance(gt, dict) and gt and "raw" not in gt
            )
            gt_valid_rate = round((gt_valid_count / max(1, sample_count)) * 100, 2)
            for idx, (sample, gt) in enumerate(zip(val_samples, parsed_ground_truths)):
                user_prompt = next((m["content"] for m in sample["messages"] if m["role"] == "user"), "")
                predictions_log.append({
                    "sample_id": idx + 1,
                    "input_prompt": user_prompt,
                    "ground_truth": gt,
                    "status": "skipped_vllm_offline",
                })
            offline_metrics = {
                "status": "skipped_vllm_offline",
                "json_validity_rate": None,
                "schema_compliance_rate": None,
                "field_level_accuracy": None,
                "avg_latency_ms": None,
            }
            benchmark_results = {
                "base_zero_shot": {"description": "Base Model Zero-Shot Prompting", **offline_metrics},
                "lora_adapter": {"description": "Fine-Tuned LoRA Domain Adapter", **offline_metrics},
                "dataset_contract_check": {
                    "ground_truth_valid_json_rate": gt_valid_rate,
                    "sample_count": sample_count,
                },
            }
            summary_conclusion = (
                f"Offline Schema Check Only: vLLM server unreachable; validated {gt_valid_count}/{sample_count} "
                f"ground-truth JSON records ({gt_valid_rate}%). Live inference metrics skipped."
            )

        self.eval_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.eval_dir / "evaluation_report.json"
        pred_path = self.eval_dir / "predictions.jsonl"

        eval_report = {
            "status": "success",
            "execution_mode": execution_mode,
            "evaluation_duration_seconds": round(time.time() - start_time, 3),
            "val_sample_count": sample_count,
            "evaluated_metrics": self.config.evaluation.metrics,
            "benchmark_results": benchmark_results,
            "summary_conclusion": summary_conclusion,
        }

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(eval_report, f, indent=2, ensure_ascii=False)

        with open(pred_path, "w", encoding="utf-8") as f:
            for p in predictions_log:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        return eval_report
