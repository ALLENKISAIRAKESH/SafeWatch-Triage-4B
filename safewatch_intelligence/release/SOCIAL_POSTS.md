# SafeWatch Intelligence — Submission & Social Post Drafts

## LinkedIn Post Draft
Built **SafeWatch Triage-4B (Abstention-First Safety Incident Model)** for the **Adaptive Intelligence Challenge (Build, Customize & Release Your Model)**!

Unstructured workplace and facility safety reports are noisy, incomplete, and risky to auto-escalate. Instead of building another black-box classifier that guesses when evidence is missing, SafeWatch Intelligence converts incident narratives into a **schema-validated JSON triage record** (`category`, `severity`, `urgency`, `evidence_needed`, and mandatory `human_review_required: true`) with explicit **abstention** (`insufficient_information` / `unknown`) when context is lacking.

What we built:
- Controlled 19-category safety taxonomy + strict JSON schema validator
- Scenario-grouped `train` / `val` / `test_frozen` splits (zero scenario leakage)
- Evaluation harness measuring macro-F1, abstention F1, evidence precision/recall, and latency
- Direct integration into our open-source **SafeWatch** SOC platform (`POST /api/v1/triage`)

GitHub: https://github.com/ALLENKISAIRAKESH/SafeWatch-Triage-4B
#AdaptiveIntelligenceChallenge #OpenSourceAI #SafetyTech #MLOps #HumanInTheLoop

---

## X (Twitter) Post Draft
Built **SafeWatch Triage-4B** for the Adaptive Intelligence Challenge!

An open-weight triage model that turns unstructured safety incident reports into strict JSON (`category`, `severity`, `urgency`, `evidence_needed`, `human_review_required: true`) — and abstains (`insufficient_information`) instead of guessing.

Integrated into SafeWatch SOC: https://github.com/ALLENKISAIRAKESH/SAFE_WATCH_
#BuildCustomizeRelease #OpenWeights #SafetyAI
