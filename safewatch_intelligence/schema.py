"""Schema contract and strict validation for SafeWatch Intelligence triage records."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

ALLOWED_CATEGORIES: Tuple[str, ...] = (
    "access_control_fault",
    "blocked_egress",
    "chemical_exposure_concern",
    "combined_facility_hazard",
    "electrical_hazard",
    "equipment_anomaly",
    "falling_object_near_miss",
    "fire_smoke_alarm",
    "hazard_communication",
    "heat_stress_concern",
    "insufficient_information",
    "machine_safeguarding",
    "medical_emergency_report",
    "minor_injury",
    "restricted_area_access",
    "slip_trip_fall",
    "system_or_camera_fault",
    "unverified_event",
    "vehicle_pedestrian_separation",
)

ALLOWED_SEVERITIES: Tuple[str, ...] = (
    "critical",
    "high",
    "medium",
    "low",
    "unknown",
)

ALLOWED_URGENCIES: Tuple[str, ...] = (
    "emergency_response_protocol",
    "immediate_human_verification",
    "prompt_review",
    "routine_review",
    "human_context_check",
)

ABSTENTION_CATEGORIES: Tuple[str, ...] = (
    "insufficient_information",
    "unverified_event",
)

PROMPT_PREFIX = (
    "Classify this safety incident report. Do not infer intent or identity. "
    "If evidence is insufficient, say so. Return only the required JSON.\n\n"
    "Incident report:\n"
)


def format_prompt(incident_report: str) -> str:
    """Format a raw incident narrative into the canonical triage prompt."""
    return f"{PROMPT_PREFIX}{incident_report.strip()}"


def validate_triage_record(record: Any) -> Tuple[bool, List[str]]:
    """Validate a parsed triage JSON object against the SafeWatch schema contract."""
    errors: List[str] = []
    if not isinstance(record, dict):
        return False, ["Output must be a JSON object."]

    required_keys = {
        "category",
        "severity",
        "urgency",
        "evidence_needed",
        "human_review_required",
    }
    missing = sorted(required_keys - set(record.keys()))
    if missing:
        errors.append(f"Missing keys: {', '.join(missing)}")

    category = record.get("category")
    if category not in ALLOWED_CATEGORIES:
        errors.append(f"Invalid category: {category!r}")

    severity = record.get("severity")
    if severity not in ALLOWED_SEVERITIES:
        errors.append(f"Invalid severity: {severity!r}")

    urgency = record.get("urgency")
    if urgency not in ALLOWED_URGENCIES:
        errors.append(f"Invalid urgency: {urgency!r}")

    evidence = record.get("evidence_needed")
    if (
        not isinstance(evidence, list)
        or not evidence
        or not all(isinstance(item, str) and item.strip() for item in evidence)
    ):
        errors.append("evidence_needed must be a non-empty list of non-empty strings.")

    if record.get("human_review_required") is not True:
        errors.append("human_review_required must be boolean true.")

    return len(errors) == 0, errors


def parse_and_validate(raw_text: str) -> Tuple[bool, Dict[str, Any] | None, List[str]]:
    """Parse JSON from model output (stripping markdown fences if present) and validate."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except Exception as exc:
        return False, None, [f"Invalid JSON: {exc}"]

    ok, errors = validate_triage_record(parsed)
    return ok, parsed if ok else None, errors
