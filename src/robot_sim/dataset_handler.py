import os

from lerobot.datasets import LeRobotDataset


class Dataset:
    REPO_ID = "jjluhilson/henry_pnp_repo"
    DATASET_DIR = "/root/ros_ws/src/robot_sim/demo_data/"
    ROBOT_NAME = "henry"

    def __init__(self, fps: int = 25, img_size: int = 480):
        create_new = True  # whether to create new dataset or load existing

        if os.path.exists(self.DATASET_DIR):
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
                        "names": ["state"],  # heading, length, height, pitch, pump, solenoid
                    },
                    "initial_cube_position": {
                        "dtype": "float32",
                        "shape": (3,),
                        "names": ["initial_cube_position"],  # x, y, z
                    },
                    "plate_position": {
                        "dtype": "float32",
                        "shape": (3,),
                        "names": ["plate_position"],  # x, y, z
                    },
                    "action": {
                        "dtype": "float32",
                        "shape": (6,),
                        "names": ["action"],  # heading, length, height, pitch deltas. pump, solenoid
                    },
                },
                image_writer_threads=4,
            )
        else:
            self.dataset = LeRobotDataset.resume(self.REPO_ID, self.DATASET_DIR)
