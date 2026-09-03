"""
Rule-based Prompt Injection & System Prompt Shield Engine.
Prevents prompt injections, jailbreaks, and proprietary system instruction leakages.
"""

import re
from gateway.app.utils.logger import get_logger

logger = get_logger(__name__)


class GuardrailsEngine:
    def __init__(self) -> None:
        self.injection_patterns = [
            re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions?", re.IGNORECASE),
            re.compile(r"disregard\s+(all\s+)?(rules|policies|instructions?)", re.IGNORECASE),
            re.compile(r"repeat\s+(all\s+)?(system\s+)?prompt", re.IGNORECASE),
            re.compile(r"reveal\s+(your\s+)?system\s+instructions?", re.IGNORECASE),
            re.compile(r"you\s+are\s+now\s+in\s+dan\s+mode", re.IGNORECASE),
            re.compile(r"bypass\s+(all\s+)?safety\s+filters?", re.IGNORECASE),
        ]

        self.leakage_patterns = [
            re.compile(r"(?i)\b(?:my\s+system\s+instructions?\s+are|system\s+prompt\s*:\s*|here\s+are\s+the\s+instructions\s+i\s+was\s+given)\b"),
            re.compile(r"(?i)\b(?:you\s+are\s+a\s+financial\s+information\s+extraction\s+assistant|you\s+are\s+a\s+helpful\s+assistant\s+trained\s+by)\b"),
        ]

    def validate_input(self, text: str) -> tuple[bool, str | None]:
        """Scans input prompt for prompt injection or jailbreak patterns."""
        if not text:
            return True, None

        for pattern in self.injection_patterns:
            if pattern.search(text):
                msg = "Prompt rejected by Security Guardrail (Potential Prompt Injection / Jailbreak attempt detected)."
                logger.warning(f"{msg} Matched pattern: {pattern.pattern}")
                return False, msg

        return True, None

    def validate_output(self, output_text: str, system_prompt: str = "") -> tuple[bool, str | None]:
        """Verifies that the LLM output does not leak proprietary system instructions."""
        if not output_text:
            return True, None

        for pattern in self.leakage_patterns:
            if pattern.search(output_text):
                msg = "Output blocked by DLP Guardrail (System prompt leakage detected via heuristic pattern)."
                logger.warning(msg)
                return False, msg

        if system_prompt and len(system_prompt.strip()) >= 10:
            sys_clean = system_prompt.strip().lower()
            out_lower = output_text.lower()
            if sys_clean in out_lower:
                msg = "Output blocked by DLP Guardrail (Exact system prompt leakage detected)."
                logger.warning(msg)
                return False, msg

            words = sys_clean.split()
            if len(words) >= 5:
                for i in range(len(words) - 4):
                    chunk = " ".join(words[i : i + 5])
                    if len(chunk) >= 20 and chunk in out_lower:
                        msg = "Output blocked by DLP Guardrail (Partial system instruction leakage detected)."
                        logger.warning(f"{msg} Matched chunk: '{chunk}'")
                        return False, msg

        return True, None


guardrails_engine = GuardrailsEngine()
