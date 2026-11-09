"""Delete a local episode using LeRobot's editor, which keeps an original-data backup."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "demo_data"
REPO_ID = "jjluhilson/henry_pnp_repo"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_index", type=int, help="Zero-based episode index to delete")
    args = parser.parse_args()

    info_path = DATASET_DIR / "meta/info.json"
    if not info_path.is_file():
        parser.error(f"Dataset metadata not found: {info_path}")
    with info_path.open() as file:
        info = json.load(file)
    if not 0 <= args.episode_index < info["total_episodes"]:
        parser.error(f"Episode index must be between 0 and {info['total_episodes'] - 1}")
    if info["total_episodes"] == 1:
        parser.error("LeRobot cannot delete the dataset's only episode")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_edit_dataset",
            "--repo_id",
            REPO_ID,
            "--root",
            str(DATASET_DIR),
            "--new_repo_id",
            REPO_ID,
            "--new_root",
            str(DATASET_DIR),
            "--operation.type",
            "delete_episodes",
            "--operation.episode_indices",
            json.dumps([args.episode_index]),
        ],
        check=True,
    )
