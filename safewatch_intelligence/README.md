# SafeWatch Triage-4B — Abstention-First Safety Incident Model

An open-weight language model capability for [SafeWatch](../README.md) that converts unstructured workplace and facility safety incident reports into a schema-validated JSON triage record for **mandatory human review**.

## Safety & Scope Guardrails
- **Not** a threat-prediction system, autonomous dispatch system, or substitute for emergency services.
- **Abstention-first:** Unknown or ambiguous reports must return `insufficient_information` / `unverified_event` with `severity: "unknown"` and `urgency: "human_context_check"`.
- **Human-in-the-loop:** Every output enforces `"human_review_required": true`.
- **No intent/identity inference:** Never infers criminal intent, identity, protected traits, or culpability.

## Structure
- `schema.py` — Controlled 19-category taxonomy, severity/urgency enums, and strict JSON validator.
- `data/` — `seed_examples.jsonl` (20 seed rows), `train.jsonl` (77 rows), `val.jsonl` (19 rows), `test_frozen.jsonl` (38 rows). All splits are grouped by `scenario_group` with **0 scenario overlap**. All current rows are **synthetic-only**.
- `scripts/build_dataset.py` — Deterministic scenario-grouped dataset builder.
- `scripts/run_adaption_sft.py` — Adaption SFT launcher (`training_type="instruction_dataset"`).
- `eval/evaluate.py` — Pure-Python evaluation harness reporting JSON/schema validity, category/severity/urgency macro-F1, abstention F1, evidence token precision/recall, and latency.
- `triage_service.py` — Runtime service wired into `POST /api/v1/triage` in `backend/backend.py`.
- `release/` — Hugging Face `MODEL_CARD.md`, Kaggle `dataset-metadata.json`, and `SOCIAL_POSTS.md`.

## Measured Baselines & Training (Synthetic-Only Frozen Test Split, n=38)
| Model / Mode | JSON Valid | Schema Valid | Category Macro-F1 | Severity Macro-F1 | Urgency Macro-F1 | Abstention F1 |
|---|---:|---:|---:|---:|---:|---:|
| `local_tfidf` (offline baseline) | 1.0000 | 1.0000 | 0.2851 | 0.2626 | 0.2327 | 0.0000 |
| `gemma-4-31b-it` (un-tuned base) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

- **Adaption Dataset Adaptation:** `3725eb49-2eb4-4ac9-a63a-d9bfbb1bb2db` — Grade **A**, completion quality `+6.2%` (`9.09` → `9.65`).
- **Adaption AutoScientist SFT:** `9e90377a-5f97-4e8b-a5c6-12d8f5115daa` on `Qwen/Qwen3.5-4B` (`+1,000` domain-augmented rows, LoRA `r=16, alpha=32, 4 epochs`), `best_win_rate: 0.3689`, adapter downloaded as `adaption_qwen3_5_4b_dataset_9e90377a.tgz` (82.69 MB).

## Quickstart
```bash
# 1. Run unit tests
python -m pytest safewatch_intelligence/tests/test_triage.py -v

# 2. Run offline baseline on frozen test split
python safewatch_intelligence/eval/evaluate.py --mode local_tfidf \
  --train safewatch_intelligence/data/train.jsonl \
  --test safewatch_intelligence/data/test_frozen.jsonl

# 3. Run Adaption SFT + evaluate (requires ADAPTION_API_KEY)
python safewatch_intelligence/scripts/run_adaption_sft.py --base-model <SUPPORTED_ADAPTION_MODEL>
python safewatch_intelligence/eval/evaluate.py --mode adaption \
  --model <FINE_TUNED_MODEL_ID> \
  --test safewatch_intelligence/data/test_frozen.jsonl
```
