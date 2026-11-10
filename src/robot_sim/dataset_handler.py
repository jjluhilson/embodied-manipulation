import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from huggingface_hub import snapshot_download
from lerobot.datasets import LeRobotDataset


class Dataset:
    REPO_ID = "jjluhilson/henry_pnp_repo"
    DATASET_DIR = "/root/ros_ws/src/robot_sim/demo_data/"
    ROBOT_NAME = "henry"

    def __init__(self, fps: int = 25, img_size: int = 480, pull_from_hub: bool = False):
        create_new = True  # whether to create new dataset or load existing

        if pull_from_hub:
            snapshot_download(repo_id=self.REPO_ID, repo_type="dataset", local_dir=self.DATASET_DIR)
            create_new = False
        elif os.path.exists(self.DATASET_DIR):
            print(f"Directory {self.DATASET_DIR} already exists.")
            ans = input("Do you want to delete it? (y/n) ")
            if ans == "y":
                import shutil

                shutil.rmtree(self.DATASET_DIR)
            else:
                create_new = False

        if create_new:
            self.dataset = LeRobotDataset.create(
                repo_id=self.REPO_ID,
                root=self.DATASET_DIR,
                robot_type=self.ROBOT_NAME,
                fps=fps,
                features={
                    "observation.workspace_image": {
                        "dtype": "image",
                        "shape": (img_size, img_size, 3),
                        "names": ["height", "width", "channels"],
                    },
                    "observation.end_effector_image": {
                        "dtype": "image",
                        "shape": (img_size, img_size, 3),
                        "names": ["height", "width", "channel"],
                    },
                    "observation.state": {
                        "dtype": "float32",
                        "shape": (6,),
                        "names": ["state"],  # heading, radius, height, pitch, pump, solenoid
                    },
                    "cube_position": {
                        "dtype": "float32",
                        "shape": (3,),
                        "names": ["cube_position"],  # live x, y, z
                    },
                    "cube_attached": {
                        "dtype": "bool",
                        "shape": (1,),
                        "names": ["cube_attached"],
                    },
                    "plate_position": {
                        "dtype": "float32",
                        "shape": (3,),
                        "names": ["plate_position"],  # x, y, z
                    },
                    "action": {
                        "dtype": "float32",
                        "shape": (6,),
                        "names": ["action"],  # heading, radius, height, pitch deltas. pump, solenoid
                    },
                },
                image_writer_threads=4,
            )
        else:
            self.dataset = LeRobotDataset.resume(self.REPO_ID, self.DATASET_DIR)

    def push_to_hub(self, private: bool = True):
        self.dataset.finalize()
        self.dataset.push_to_hub(private=private)


@dataclass
class Frame:
    episode_index: int
    frame_index: int  # index within the episode
    timestamp: float
    workspace_image: np.ndarray  # (H, W, 3) uint8 RGB
    end_effector_image: np.ndarray  # (H, W, 3) uint8 RGB
    state: np.ndarray  # (6,) heading, radius, height, pitch, pump, solenoid
    action: np.ndarray  # (6,) heading, radius, height, pitch deltas, pump, solenoid
    cube_position: np.ndarray  # (3,) live x, y, z
    cube_attached: np.ndarray  # (1,) bool
    plate_position: np.ndarray  # (3,) x, y, z


class DatasetSampler:
    REPO_ID = "jjluhilson/henry_pnp_repo"
    DATASET_DIR = "/root/ros_ws/src/robot_sim/demo_data/"

    def __init__(self, pull_from_hub: bool = False):
        if pull_from_hub:
            snapshot_download(repo_id=self.REPO_ID, repo_type="dataset", local_dir=self.DATASET_DIR)
        self.dataset = LeRobotDataset(self.REPO_ID, root=self.DATASET_DIR)
        self.fps = self.dataset.fps

    @property
    def num_episodes(self) -> int:
        return self.dataset.meta.total_episodes

    def episode_indexes(self, ep_idx: int) -> Tuple[int, int]:
        episode = self.dataset.meta.episodes[ep_idx]
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        return start, end

    def episode(self, ep_idx):
        start_idx, end_idx = self.episode_indexes(ep_idx)
        return self.dataset[start_idx:end_idx]
