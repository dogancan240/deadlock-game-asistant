from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GuardrailDecision(BaseModel):
    stage: str
    status: str = Field(..., description="pass, warn, block, or needs_clarification")
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status in {"pass", "warn"}

    @property
    def blocked(self) -> bool:
        return self.status == "block"

    @classmethod
    def pass_(cls, stage: str, reason: str, **details: Any) -> "GuardrailDecision":
        return cls(stage=stage, status="pass", reason=reason, details=details)

    @classmethod
    def warn(cls, stage: str, reason: str, **details: Any) -> "GuardrailDecision":
        return cls(stage=stage, status="warn", reason=reason, details=details)

    @classmethod
    def block(cls, stage: str, reason: str, **details: Any) -> "GuardrailDecision":
        return cls(stage=stage, status="block", reason=reason, details=details)

    @classmethod
    def needs_clarification(cls, stage: str, reason: str, **details: Any) -> "GuardrailDecision":
        return cls(stage=stage, status="needs_clarification", reason=reason, details=details)

