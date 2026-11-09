"""Upload the local dataset to Hugging Face. Authenticate first with `hf auth login`."""

import sys
from pathlib import Path

from lerobot.datasets import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_handler import Dataset

if __name__ == "__main__":
    dataset = LeRobotDataset(Dataset.REPO_ID, root=Dataset.DATASET_DIR)
    dataset.push_to_hub(private=False)
    print(f"Uploaded dataset: https://huggingface.co/datasets/{Dataset.REPO_ID}")
