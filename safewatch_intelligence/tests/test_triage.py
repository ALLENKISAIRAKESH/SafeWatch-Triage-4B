"""Unit tests for SafeWatch Intelligence schema, splits, evaluation, and service."""

from __future__ import annotations

import json
from pathlib import Path

from safewatch_intelligence.eval.evaluate import compute_metrics, load_jsonl
from safewatch_intelligence.schema import ALLOWED_CATEGORIES, parse_and_validate, validate_triage_record
from safewatch_intelligence.triage_service import SafeWatchTriageService

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_schema_validation_accepts_valid_record() -> None:
    record = {
        "category": "blocked_egress",
        "severity": "high",
        "urgency": "immediate_human_verification",
        "evidence_needed": ["exit clearance", "supervisor log"],
        "human_review_required": True,
    }
    ok, errors = validate_triage_record(record)
    assert ok is True
    assert errors == []


def test_schema_validation_rejects_false_human_review() -> None:
    raw = json.dumps(
        {
            "category": "blocked_egress",
            "severity": "high",
            "urgency": "immediate_human_verification",
            "evidence_needed": ["exit clearance"],
            "human_review_required": False,
        }
    )
    ok, parsed, errors = parse_and_validate(raw)
    assert ok is False
    assert parsed is None
    assert any("human_review_required" in e for e in errors)


def test_dataset_splits_have_zero_leakage_and_full_coverage() -> None:
    train = load_jsonl(DATA_DIR / "train.jsonl")
    val = load_jsonl(DATA_DIR / "val.jsonl")
    test = load_jsonl(DATA_DIR / "test_frozen.jsonl")

    assert len(train) == 77
    assert len(val) == 19
    assert len(test) == 38

    train_groups = {r["scenario_group"] for r in train}
    val_groups = {r["scenario_group"] for r in val}
    test_groups = {r["scenario_group"] for r in test}

    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)

    test_cats = {r["labels"]["category"] for r in test}
    assert test_cats == set(ALLOWED_CATEGORIES)

    for row in train + val + test:
        ok, _, errors = parse_and_validate(row["completion"])
        assert ok, f"Invalid completion in {row['id']}: {errors}"


def test_triage_service_falls_back_conservatively_without_key(monkeypatch) -> None:
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.delenv("SAFEWATCH_TRIAGE_MODEL", raising=False)
    svc = SafeWatchTriageService()
    res = svc.triage("Smoke detector triggered in storage room.")
    assert res["category"] == "insufficient_information"
    assert res["severity"] == "unknown"
    assert res["human_review_required"] is True


def test_compute_metrics_perfect_predictions() -> None:
    test = load_jsonl(DATA_DIR / "test_frozen.jsonl")
    raws = [r["completion"] for r in test]
    metrics = compute_metrics(test, raws, [10.0] * len(test))
    assert metrics["json_validity_rate"] == 1.0
    assert metrics["schema_validity_rate"] == 1.0
    assert metrics["category_macro_f1"] == 1.0
    assert metrics["abstention_f1"] == 1.0
