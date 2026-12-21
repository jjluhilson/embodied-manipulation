"""Download a Hugging Face dataset into a local directory."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET_DIR = Path(__file__).resolve().parents[1] / "demo_data"
REPO_ID = "jjluhilson/henry_pnp_repo"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO_ID, help="Dataset repository to pull (default: %(default)s)")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help=(
            "Download directory. Supplied relative paths use the current working directory. "
            "The default is ../demo_data relative to this script's directory (%(default)s)."
        ),
    )
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()

    snapshot_download(repo_id=args.repo_id, repo_type="dataset", local_dir=dataset_dir)
    print(f"Downloaded {args.repo_id} to {dataset_dir}")
