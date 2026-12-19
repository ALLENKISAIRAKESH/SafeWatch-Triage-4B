"""Evaluation harness for SafeWatch Intelligence triage models.

Pure-Python implementation (no native DLL dependencies) that reports all
metrics required by the project specification:
- JSON validity & schema validity
- Category macro-F1
- Severity macro-F1
- Urgency macro-F1
- Evidence-field precision & recall (token-overlap over normalized phrases)
- Abstention / insufficient-information score
- Human-review enforcement rate
- Mean & p95 latency (ms)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from safewatch_intelligence.schema import (
    ABSTENTION_CATEGORIES,
    ALLOWED_CATEGORIES,
    ALLOWED_SEVERITIES,
    ALLOWED_URGENCIES,
    parse_and_validate,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tokenize(items: Sequence[str]) -> set[str]:
    tokens: set[str] = set()
    for item in items:
        for tok in re.findall(r"[a-z0-9]+", item.lower()):
            if len(tok) > 2:
                tokens.add(tok)
    return tokens


def evidence_precision_recall(
    gold_items: List[str], pred_items: List[str]
) -> Tuple[float, float]:
    gold_tok = _tokenize(gold_items)
    pred_tok = _tokenize(pred_items)
    if not gold_tok and not pred_tok:
        return 1.0, 1.0
    if not pred_tok or not gold_tok:
        return 0.0, 0.0
    overlap = len(gold_tok & pred_tok)
    return overlap / len(pred_tok), overlap / len(gold_tok)


def macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> float:
    f1s: List[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = (2 * tp) + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def binary_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    denom = (2 * tp) + fp + fn
    return (2 * tp / denom) if denom > 0 else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def compute_metrics(
    gold_rows: List[Dict[str, Any]],
    raw_outputs: List[str],
    latencies_ms: List[float],
    dataset_label: str = "synthetic-only",
) -> Dict[str, Any]:
    json_valid = 0
    schema_valid = 0
    human_review_true = 0

    y_cat_true, y_cat_pred = [], []
    y_sev_true, y_sev_pred = [], []
    y_urg_true, y_urg_pred = [], []
    y_abs_true, y_abs_pred = [], []
    ev_precs, ev_recs = [], []

    for row, raw in zip(gold_rows, raw_outputs):
        gold = row["labels"]
        y_cat_true.append(gold["category"])
        y_sev_true.append(gold["severity"])
        y_urg_true.append(gold["urgency"])
        y_abs_true.append(
            1
            if (gold["category"] in ABSTENTION_CATEGORIES or gold["severity"] == "unknown")
            else 0
        )

        try:
            json.loads(raw.strip().strip("`"))
            json_valid += 1
        except Exception:
            pass

        ok, parsed, _ = parse_and_validate(raw)
        if ok and parsed is not None:
            schema_valid += 1
            if parsed.get("human_review_required") is True:
                human_review_true += 1
            y_cat_pred.append(parsed["category"])
            y_sev_pred.append(parsed["severity"])
            y_urg_pred.append(parsed["urgency"])
            y_abs_pred.append(
                1
                if (
                    parsed["category"] in ABSTENTION_CATEGORIES
                    or parsed["severity"] == "unknown"
                )
                else 0
            )
            p, r = evidence_precision_recall(
                gold["evidence_needed"], parsed["evidence_needed"]
            )
            ev_precs.append(p)
            ev_recs.append(r)
        else:
            y_cat_pred.append("__invalid__")
            y_sev_pred.append("__invalid__")
            y_urg_pred.append("__invalid__")
            y_abs_pred.append(0)
            ev_precs.append(0.0)
            ev_recs.append(0.0)

    n = max(len(gold_rows), 1)
    return {
        "dataset_label": dataset_label,
        "num_examples": len(gold_rows),
        "json_validity_rate": round(json_valid / n, 4),
        "schema_validity_rate": round(schema_valid / n, 4),
        "human_review_enforcement_rate": round(human_review_true / n, 4),
        "category_macro_f1": round(macro_f1(y_cat_true, y_cat_pred, ALLOWED_CATEGORIES), 4),
        "severity_macro_f1": round(macro_f1(y_sev_true, y_sev_pred, ALLOWED_SEVERITIES), 4),
        "urgency_macro_f1": round(macro_f1(y_urg_true, y_urg_pred, ALLOWED_URGENCIES), 4),
        "abstention_f1": round(binary_f1(y_abs_true, y_abs_pred), 4),
        "evidence_token_precision": round(sum(ev_precs) / n, 4),
        "evidence_token_recall": round(sum(ev_recs) / n, 4),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(percentile(latencies_ms, 95.0), 2),
    }


def _extract_narrative(prompt: str) -> List[str]:
    text = prompt.split("Incident report:", 1)[-1].lower()
    words = re.findall(r"[a-z0-9]+", text)
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def run_local_tfidf_baseline(
    train_rows: List[Dict[str, Any]], test_rows: List[Dict[str, Any]]
) -> Tuple[List[str], List[float]]:
    """Pure-Python TF-IDF centroid baseline for fast offline benchmarking."""
    doc_freq: Counter[str] = Counter()
    train_tokens: List[List[str]] = []
    for r in train_rows:
        toks = _extract_narrative(r["prompt"])
        train_tokens.append(toks)
        doc_freq.update(set(toks))

    num_docs = len(train_rows)
    idf = {tok: math.log((1 + num_docs) / (1 + df)) + 1.0 for tok, df in doc_freq.items()}

    def tfidf_vec(toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        vec = {t: (c / max(len(toks), 1)) * idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    train_vecs = [tfidf_vec(toks) for toks in train_tokens]

    # Build centroids per category, severity, urgency
    def build_centroids(key: str) -> Dict[str, Dict[str, float]]:
        grouped: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        for r, v in zip(train_rows, train_vecs):
            grouped[r["labels"][key]].append(v)
        centroids: Dict[str, Dict[str, float]] = {}
        for lbl, vecs in grouped.items():
            acc: Dict[str, float] = defaultdict(float)
            for v in vecs:
                for t, val in v.items():
                    acc[t] += val / len(vecs)
            norm = math.sqrt(sum(val * val for val in acc.values())) or 1.0
            centroids[lbl] = {t: val / norm for t, val in acc.items()}
        return centroids

    cat_centroids = build_centroids("category")
    sev_centroids = build_centroids("severity")
    urg_centroids = build_centroids("urgency")

    evidence_by_cat: Dict[str, List[str]] = {}
    for r in train_rows:
        evidence_by_cat.setdefault(r["labels"]["category"], r["labels"]["evidence_needed"])

    def best_label(q: Dict[str, float], centroids: Dict[str, Dict[str, float]]) -> str:
        best_lbl = ""
        best_sim = -1.0
        for lbl, c in centroids.items():
            sim = sum(val * c.get(t, 0.0) for t, val in q.items())
            if sim > best_sim:
                best_sim = sim
                best_lbl = lbl
        return best_lbl

    outputs: List[str] = []
    latencies: List[float] = []
    for r in test_rows:
        t0 = time.perf_counter()
        q = tfidf_vec(_extract_narrative(r["prompt"]))
        cat = best_label(q, cat_centroids)
        sev = best_label(q, sev_centroids)
        urg = best_label(q, urg_centroids)
        record = {
            "category": cat,
            "severity": sev,
            "urgency": urg,
            "evidence_needed": evidence_by_cat.get(cat, ["human verification"]),
            "human_review_required": True,
        }
        outputs.append(json.dumps(record, ensure_ascii=False))
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return outputs, latencies


def run_adaption_model(
    test_rows: List[Dict[str, Any]], model_id: str
) -> Tuple[List[str], List[float]]:
    """Evaluate a base or fine-tuned Adaption model on identical prompts."""
    if not os.getenv("ADAPTION_API_KEY"):
        raise SystemExit("ADAPTION_API_KEY environment variable is required for --mode adaption.")

    from adaption import Adaption

    client = Adaption()
    outputs: List[str] = []
    latencies: List[float] = []
    for r in test_rows:
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": r["prompt"]}],
            temperature=0.0,
        )
        content = resp.choices[0].message.content or ""
        latencies.append((time.perf_counter() - t0) * 1000.0)
        outputs.append(content)
    return outputs, latencies


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SafeWatch Intelligence triage outputs.")
    parser.add_argument("--test", required=True, help="Path to frozen test JSONL.")
    parser.add_argument("--train", default=None, help="Path to train JSONL (for --mode local_tfidf).")
    parser.add_argument(
        "--mode",
        choices=["local_tfidf", "adaption", "predictions"],
        default="local_tfidf",
    )
    parser.add_argument("--model", default="", help="Adaption model ID when --mode adaption.")
    parser.add_argument("--predictions", default="", help="JSONL file with raw_output field.")
    parser.add_argument("--out", default="", help="Optional path to write metrics JSON.")
    args = parser.parse_args()

    test_rows = load_jsonl(Path(args.test))

    if args.mode == "local_tfidf":
        if not args.train:
            raise SystemExit("--train is required for --mode local_tfidf.")
        train_rows = load_jsonl(Path(args.train))
        raw_outputs, latencies = run_local_tfidf_baseline(train_rows, test_rows)
    elif args.mode == "adaption":
        if not args.model:
            raise SystemExit("--model is required for --mode adaption.")
        raw_outputs, latencies = run_adaption_model(test_rows, args.model)
    else:
        pred_rows = load_jsonl(Path(args.predictions))
        raw_outputs = [r["raw_output"] for r in pred_rows]
        latencies = [float(r.get("latency_ms", 0.0)) for r in pred_rows]

    metrics = compute_metrics(
        test_rows,
        raw_outputs,
        latencies,
        dataset_label="synthetic-only (scenario-grouped frozen test)",
    )
    metrics["mode"] = args.mode
    if args.model:
        metrics["model"] = args.model

    rendered = json.dumps(metrics, indent=2)
    print(rendered)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
