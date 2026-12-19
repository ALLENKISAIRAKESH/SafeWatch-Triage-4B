"""Launch Adaption SFT (instruction tuning) and evaluate on the frozen test split.

Requires ADAPTION_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from adaption import Adaption

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SafeWatch Intelligence SFT on Adaption.")
    parser.add_argument("--base-model", required=True, help="Supported Adaption base model ID.")
    parser.add_argument("--dataset-name", default="safewatch-intelligence-triage")
    args = parser.parse_args()

    if not os.getenv("ADAPTION_API_KEY"):
        raise SystemExit("Set ADAPTION_API_KEY before running Adaption SFT.")

    client = Adaption()
    train_path = DATA_DIR / "train.jsonl"

    print(f"Uploading {train_path}...")
    uploaded = client.datasets.upload_file(
        str(train_path),
        name=args.dataset_name,
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = uploaded.dataset_id
    print(f"Uploaded dataset_id={dataset_id}")

    print(f"Launching SFT on base_model={args.base_model}...")
    job = client.datasets.adapt(
        dataset_id=dataset_id,
        training_type="instruction_dataset",
        job_specification={"base_model": args.base_model},
    )
    print("Adapt job launched:", job)
    print("Waiting for completion...")
    status = client.datasets.wait_for_completion(dataset_id)
    print("Final status:", status)


if __name__ == "__main__":
    main()
