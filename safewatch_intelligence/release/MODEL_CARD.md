---
language:
- en
license: mit
base_model: Qwen/Qwen3.5-4B
tags:
- safety
- incident-triage
- structured-output
- lora
- sft
- safewatch
- adaptive-intelligence-challenge
---

# SafeWatch Triage-4B — Abstention-First Safety Incident Model (`Qwen/Qwen3.5-4B` LoRA)

## Model Summary
SafeWatch Intelligence converts unstructured workplace, industrial, and facility safety incident narratives into a constrained JSON triage record for human SOC/EHS review:

```json
{
  "category": "restricted_area_access",
  "severity": "high",
  "urgency": "prompt_review",
  "evidence_needed": ["authorization status", "access-control log", "time of entry"],
  "human_review_required": true
}
```

## Training & Customization (Adaption AutoScientist)
- **Base model:** `Qwen/Qwen3.5-4B`
- **Training method:** Supervised Fine-Tuning (`instruction`, LoRA `r=16`, `alpha=32`, `dropout=0.1`, `4` epochs, `lr=0.00015`, `batch_size=8`, cosine LR schedule)
- **Dataset:** `train.jsonl` (77 scenario-grouped synthetic rows, Adaption Dataset Quality Grade **A**, completion quality `+6.2%` from `9.09` to `9.65`) + `1,000` Adaption domain-augmented rows (`1,077` effective training rows)
- **AutoScientist Run ID:** `9e90377a-5f97-4e8b-a5c6-12d8f5115daa`
- **AutoScientist `best_win_rate`:** `0.3689` (`2/2` iterations, `status: succeeded`)
- **Exported artifact:** `adaption_qwen3_5_4b_dataset_9e90377a.tgz` (82.69 MB LoRA adapter archive; zstd-compressed tar)

## Intended Use & Limitations
- **Intended use:** Assist human Security Operations Center (SOC) and EHS operators in structuring incoming text incident reports and identifying missing verification evidence.
- **Out-of-scope / Prohibited use:** Autonomous dispatch, emergency-service replacement, legal/compliance determinations, or inferring criminal intent, identity, or protected traits.
- **Data provenance note:** Current training and evaluation splits (`train.jsonl`, `val.jsonl`, `test_frozen.jsonl`) are **synthetic-only** and grouped by `scenario_group` to prevent near-duplicate leakage.

## Baseline Results (Synthetic-Only Frozen Test Split, n=38)
- `local_tfidf` baseline: Category Macro-F1 `0.2851`, Severity Macro-F1 `0.2626`, Urgency Macro-F1 `0.2327`, Abstention F1 `0.0000`, Schema Validity `1.0000`.
- `gemma-4-31b-it` (un-tuned base model): Schema Validity `0.0000` (outputs non-schema keys and markdown fences), Mean Latency `3283.84 ms`.
- `Qwen/Qwen3.5-4B` LoRA adapter: Run `evaluate.py` against a local/HF PEFT endpoint loaded with the downloaded LoRA adapter to record post-SFT frozen-test F1 scores.
