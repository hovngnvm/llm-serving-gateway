"""Validate raw datasets, convert them to ChatML, deduplicate, scan for PII, and split train/val."""

import json
import hashlib
import random
from pathlib import Path
from typing import Any
from gateway.app.core.presidio_engine import presidio_engine
from training.src.config_schema import DatasetConfig
from training.src.utils.paths import resolve_path, to_portable_path
from training.src.utils.logger import get_logger

logger = get_logger(__name__)

BUFFER_CHUNK_BYTES = 64 * 1024


class DatasetValidator:
    def __init__(self, config: DatasetConfig, seed: int = 42) -> None:
        self.config = config
        self.seed = seed
        self.rng = random.Random(seed)

    def canonicalize_to_chatml(self, item: dict[str, Any]) -> dict[str, Any]:
        """Convert a raw dataset record into ChatML message format."""
        if "messages" in item and isinstance(item["messages"], list):
            return item

        system_prompt = item.get("instruction", "You are a financial information extraction assistant.")
        user_content = item.get("input", "")
        assistant_content = item.get("output", "")
        if isinstance(assistant_content, dict):
            assistant_content = json.dumps(assistant_content, ensure_ascii=False)

        return {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": str(assistant_content)},
            ]
        }

    def compute_sha256(self, file_path: str | Path) -> str:
        """Return the SHA-256 hex digest of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(BUFFER_CHUNK_BYTES):
                sha256.update(chunk)
        return sha256.hexdigest()

    def scan_pii(self, text: str) -> dict[str, int]:
        """Count Decree 13 PII entities detected by the shared Presidio engine."""
        _, mapping, _ = presidio_engine.mask_text(text)
        pii_counts: dict[str, int] = {}
        for placeholder in mapping:
            entity_code = placeholder.strip("<>").rsplit("_", 1)[0]
            pii_counts[entity_code] = pii_counts.get(entity_code, 0) + 1
        return pii_counts

    def _mask_assistant_value(
        self,
        obj: Any,
        sorted_pairs: list[tuple[str, str]],
        counters: dict[str, int],
        value_to_placeholder: dict[str, str],
    ) -> Any:
        """Recursively mask string leaves in parsed assistant JSON without altering numeric JSON fields."""
        if isinstance(obj, str):
            text = obj
            for orig_val, placeholder in sorted_pairs:
                text = text.replace(orig_val, placeholder)
            masked, extra_map, _ = presidio_engine.mask_text(text, entity_counters=counters)
            for placeholder, orig_val in extra_map.items():
                value_to_placeholder.setdefault(orig_val, placeholder)
            return masked
        if isinstance(obj, list):
            return [
                self._mask_assistant_value(item, sorted_pairs, counters, value_to_placeholder)
                for item in obj
            ]
        if isinstance(obj, dict):
            return {
                k: self._mask_assistant_value(v, sorted_pairs, counters, value_to_placeholder)
                for k, v in obj.items()
            }
        return obj

    def _mask_chatml_sample(self, chatml: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        """Mask Decree 13 PII across ChatML messages while keeping user/assistant tokens aligned."""
        counters: dict[str, int] = {}
        value_to_placeholder: dict[str, str] = {}
        first_pass: list[dict[str, Any]] = []

        for msg in chatml.get("messages", []):
            role = msg.get("role", "")
            content = str(msg.get("content", ""))
            if role == "user":
                masked_content, mapping, _ = presidio_engine.mask_text(content, entity_counters=counters)
                for placeholder, orig_val in mapping.items():
                    value_to_placeholder.setdefault(orig_val, placeholder)
                first_pass.append({"role": role, "content": masked_content})
            else:
                first_pass.append({"role": role, "content": content})

        sorted_pairs = sorted(value_to_placeholder.items(), key=lambda kv: -len(kv[0]))
        final_messages: list[dict[str, Any]] = []
        for msg in first_pass:
            content = msg["content"]
            if msg["role"] == "assistant":
                try:
                    parsed = json.loads(content)
                except Exception:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    masked_obj = self._mask_assistant_value(
                        parsed, sorted_pairs, counters, value_to_placeholder
                    )
                    content = json.dumps(masked_obj, ensure_ascii=False)
                else:
                    content = self._mask_assistant_value(
                        content, sorted_pairs, counters, value_to_placeholder
                    )
            final_messages.append({"role": msg["role"], "content": content})

        entity_counts: dict[str, int] = {}
        for placeholder in value_to_placeholder.values():
            entity_code = placeholder.strip("<>").rsplit("_", 1)[0]
            entity_counts[entity_code] = entity_counts.get(entity_code, 0) + 1
        return {"messages": final_messages}, entity_counts

    def process(self) -> dict[str, Any]:
        """Normalize, deduplicate, mask PII, and write train/val splits."""
        raw_path = resolve_path(self.config.raw_data_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw dataset not found at: {raw_path}")

        logger.info(f"Validating and scanning dataset from: {raw_path}")
        raw_sha256 = self.compute_sha256(raw_path)

        raw_records = []
        with open(raw_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    raw_records.append(data)
                except json.JSONDecodeError as e:
                    raise ValueError(f"JSON decode error at line {line_idx} in {raw_path}: {e}")

        if not raw_records:
            raise ValueError(f"Dataset at {raw_path} is empty.")

        seen_prompts = set()
        deduped_records = []
        total_pii_stats: dict[str, int] = {}

        for record in raw_records:
            chatml = self.canonicalize_to_chatml(record)
            user_msg = next((m["content"] for m in chatml["messages"] if m["role"] == "user"), "")
            prompt_hash = hashlib.sha256(user_msg.encode("utf-8")).hexdigest()

            if prompt_hash in seen_prompts:
                continue
            seen_prompts.add(prompt_hash)
            masked_chatml, sample_pii_counts = self._mask_chatml_sample(chatml)
            deduped_records.append(masked_chatml)

            for entity, count in sample_pii_counts.items():
                total_pii_stats[entity] = total_pii_stats.get(entity, 0) + count

        shuffled = list(deduped_records)
        self.rng.shuffle(shuffled)

        n_total = len(shuffled)
        if n_total < 2:
            raise ValueError(
                f"Dataset must contain at least 2 unique samples for train/val split (found {n_total})."
            )

        n_val = max(1, int(round(n_total * self.config.val_split_ratio)))
        n_val = min(n_val, n_total - 1)
        n_train = n_total - n_val
        train_records = shuffled[:n_train]
        val_records = shuffled[n_train:]

        out_dir = resolve_path(self.config.processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        train_file = out_dir / "train.jsonl"
        val_file = out_dir / "val.jsonl"
        report_file = out_dir / "validation_report.json"

        with open(train_file, "w", encoding="utf-8") as f:
            for r in train_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        with open(val_file, "w", encoding="utf-8") as f:
            for r in val_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        report = {
            "status": "success",
            "raw_dataset_path": to_portable_path(raw_path),
            "raw_dataset_sha256": raw_sha256,
            "raw_sample_count": len(raw_records),
            "deduped_sample_count": len(deduped_records),
            "train_sample_count": len(train_records),
            "val_sample_count": len(val_records),
            "pii_audit_counts": total_pii_stats,
            "artifacts": {
                "train_file": to_portable_path(train_file),
                "val_file": to_portable_path(val_file),
            }
        }

        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return report
