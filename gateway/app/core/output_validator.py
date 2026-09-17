"""JSON output parser, syntax repairer, and Pydantic schema validator."""

import json
from typing import Any, Literal
import json_repair
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator, ValidationError
from gateway.app.utils.logger import get_logger

logger = get_logger(__name__)

FLOAT_TOLERANCE = 0.01


class FinancialTransactionSchema(BaseModel):
    """Schema for extracted financial transactions."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    transaction_type: str | None = Field(default="TRANSACTION")
    amount: float | None = Field(default=None, ge=0.0)
    currency: Literal["VND", "USD", "EUR", "JPY", ""] | None = "VND"
    sender_name: str | None = None
    sender_account: str | None = None
    receiver_name: str | None = None
    receiver_account: str | None = None
    subtotal: float | None = Field(default=None, ge=0.0)
    tax: float | None = Field(default=None, ge=0.0, validation_alias=AliasChoices("tax", "tax_amount"))
    total: float | None = Field(default=None, ge=0.0, validation_alias=AliasChoices("total", "total_amount"))

    @model_validator(mode="after")
    def verify_math_balance(self) -> "FinancialTransactionSchema":
        """Check that subtotal plus tax equals total when all three are present."""
        if self.subtotal is not None and self.tax is not None and self.total is not None:
            expected = round(self.subtotal + self.tax, 2)
            if abs(expected - round(self.total, 2)) > FLOAT_TOLERANCE:
                raise ValueError(
                    f"Arithmetic imbalance: subtotal ({self.subtotal}) + tax ({self.tax}) = {expected}, but total is {self.total}"
                )
        return self


class OutputValidator:
    """Parse, repair, and validate JSON from model outputs."""

    def __init__(self) -> None:
        self.validation_count = 0
        self.auto_repair_count = 0

    def extract_json_string(self, text: str) -> str | None:
        """Extract a JSON substring from markdown fences or surrounding brackets."""
        if not text or not text.strip():
            return None

        cleaned = text.strip()
        if "```" in cleaned:
            parts = cleaned.split("```")
            if len(parts) > 1:
                return parts[1].removeprefix("json").strip()

        if cleaned.startswith("{") or cleaned.startswith("["):
            return cleaned

        # Scan for opening/closing brackets (allowing truncated JSON for json_repair)
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1:
            if last_brace > first_brace:
                return cleaned[first_brace:last_brace + 1].strip()
            return cleaned[first_brace:].strip()

        first_bracket = cleaned.find("[")
        last_bracket = cleaned.rfind("]")
        if first_bracket != -1:
            if last_bracket > first_bracket:
                return cleaned[first_bracket:last_bracket + 1].strip()
            return cleaned[first_bracket:].strip()

        return None

    def parse_and_validate(
        self,
        raw_text: str,
        schema_class: type[BaseModel] | None = None,
    ) -> tuple[dict[str, Any] | None, bool, list[str], bool]:
        """
        Extract, repair, and optionally validate JSON from raw model output.
        Returns (parsed_dict, is_valid, errors, was_repaired).
        """
        json_str = self.extract_json_string(raw_text)
        if not json_str:
            return None, False, ["No JSON structure detected in output."], False

        raw_dict = None
        was_repaired = False

        # 1. Standard JSON Parse
        try:
            raw_dict = json.loads(json_str)
        except json.JSONDecodeError:
            # 2. Syntax Auto-Repair via json-repair
            try:
                repaired = json_repair.repair_json(json_str, return_objects=True)
                if isinstance(repaired, (dict, list)):
                    raw_dict = repaired
                    was_repaired = True
                    self.auto_repair_count += 1
            except Exception as repair_err:
                logger.debug(f"json_repair attempt failed: {repair_err}")

        if not isinstance(raw_dict, dict):
            if isinstance(raw_dict, list):
                raw_dict = {"items": raw_dict}
            else:
                return None, False, ["Failed to decode valid JSON object."], was_repaired

        # 3. Optional Declarative Pydantic Schema Validation
        if schema_class is not None:
            try:
                validated_model = schema_class.model_validate(raw_dict)
                self.validation_count += 1
                return validated_model.model_dump(exclude_none=True), True, [], was_repaired
            except ValidationError as err:
                error_messages: list[str] = []
                for e in err.errors():
                    loc_str = ".".join(str(x) for x in e.get("loc", ())) if e.get("loc") else "schema"
                    error_messages.append(f"{loc_str}: {e['msg']}")
                logger.warning(f"Schema validation warning: {'; '.join(error_messages)}")
                return raw_dict, False, error_messages, was_repaired

        # Generic valid dictionary
        self.validation_count += 1
        return raw_dict, True, [], was_repaired


output_validator = OutputValidator()
