"""Runtime triage service for SafeWatch backend integration."""

from __future__ import annotations

import os
import time
from typing import Any, Dict

from safewatch_intelligence.schema import format_prompt, parse_and_validate


def conservative_abstention(reason: str) -> Dict[str, Any]:
    """Return a schema-valid abstention record requiring human review."""
    return {
        "category": "insufficient_information",
        "severity": "unknown",
        "urgency": "human_context_check",
        "evidence_needed": [
            "human operator verification",
            "corroborating incident context",
        ],
        "human_review_required": True,
        "_meta": {
            "source": "conservative_fallback",
            "reason": reason,
        },
    }


class SafeWatchTriageService:
    """Converts unstructured incident reports into schema-validated triage records."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.getenv("SAFEWATCH_TRIAGE_MODEL", "")
        self.api_key = os.getenv("ADAPTION_API_KEY", "")

    def triage(self, incident_report: str) -> Dict[str, Any]:
        if not incident_report or not incident_report.strip():
            raise ValueError("incident_report must be a non-empty string.")

        if not (self.api_key and self.model_id):
            return conservative_abstention(
                "ADAPTION_API_KEY or SAFEWATCH_TRIAGE_MODEL not configured"
            )

        t0 = time.perf_counter()
        try:
            from adaption import Adaption

            client = Adaption(api_key=self.api_key)
            resp = client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": format_prompt(incident_report)}],
                temperature=0.0,
            )
            raw = resp.choices[0].message.content or ""
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            return conservative_abstention(f"Model inference failed: {exc}")

        ok, parsed, errors = parse_and_validate(raw)
        if not ok or parsed is None:
            return conservative_abstention(
                f"Model output failed schema validation: {'; '.join(errors)}"
            )

        parsed["_meta"] = {
            "source": "adaption_model",
            "model": self.model_id,
            "latency_ms": latency_ms,
        }
        return parsed
