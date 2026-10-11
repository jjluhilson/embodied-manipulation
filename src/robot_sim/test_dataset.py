from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset.create(
    repo_id="jjluhilson/henry_pnp_repo",
    root="./demo_data/",
    robot_type="henry",
    fps=25,
    features={
        "observation.workspace_image": {
            "dtype": "image",
            "shape": (480, 480, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.end_effector_image": {
            "dtype": "image",
            "shape": (480, 480, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": ["state"],  # heading, length, height, pitch, pump, solenoid
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": ["action"],  # heading, length, height, pitch deltas. pump, solenoid
        },
    },
    image_writer_threads=4,
)
