"""Build a pause-compressed LeRobot dataset from keyboard demonstrations.

Each retained observation stays paired with its original following action.
Solenoid actions stay ON from the first release to episode end; observed
solenoid states stay ON from the following frame.
Retained frames become consecutive frames at the original FPS. This removes
human waiting time rather than preserving the duration of removed pauses.
Idle frames are retained from 0.2 s before attachment through 0.4 s after,
and from the first solenoid activation through the end of each episode.
"""

import copy
import json
from pathlib import Path

import numpy as np

GENERATED_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def is_active_frame(action, state, motion_epsilon: float) -> bool:
    """Keep motion or an absolute gripper command that changes the current state."""
    action = np.asarray(action)
    state = np.asarray(state)
    if action.shape != (6,) or state.shape != (6,) or not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError("Expected six finite action and robot-state values")
    moving = np.any(np.abs(action[:4]) > motion_epsilon)
    switching_gripper = np.any((action[4:] >= 0.5) != (state[4:] >= 0.5))
    return bool(moving or switching_gripper)


def to_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def preprocess_dataset(
    repo_id: str,
    source_root: Path,
    destination_root: Path,
    *,
    episodes: list[int] | None = None,
    motion_epsilon: float = 1e-4,
) -> str:
    """Write an independent dataset with regenerated metadata, timestamps, and stats."""
    from lerobot.datasets import LeRobotDataset

    if not np.isfinite(motion_epsilon) or motion_epsilon < 0:
        raise ValueError("motion_epsilon must be non-negative and finite")
    if destination_root.exists():
        raise FileExistsError(
            f"Preprocessed dataset already exists: {destination_root}; choose a new training output directory"
        )

    source = LeRobotDataset(repo_id, root=source_root, episodes=episodes)
    if "cube_attached" not in source.meta.features:
        raise ValueError("Settling windows require the recorded cube_attached feature")
    episode_frames = {}
    for index in range(
        source.num_frames
    ):  # annotate frames with information - if has an action (active), if cube attached, if solenoid active
        frame = source[index]
        episode_index = int(frame["episode_index"])
        episode = episode_frames.setdefault(
            episode_index,
            {
                "source_frames": 0,
                "indices": [],
                "source_frame_indices": [],
                "active": [],
                "attached": [],
                "solenoid": [],
            },
        )
        episode["source_frames"] += 1
        action = to_numpy(frame["action"])
        episode["indices"].append(index)
        episode["source_frame_indices"].append(int(frame["frame_index"]))
        episode["active"].append(is_active_frame(action, to_numpy(frame["observation.state"]), motion_epsilon))
        episode["attached"].append(bool(to_numpy(frame["cube_attached"]).item()))
        episode["solenoid"].append(bool(action[5] >= 0.5))

    for episode in episode_frames.values():  # use annotated frames to keep active frames or ones within specified timing of cube attachment. also all frames after the solenoid releases
        # Select windows on original frame times before compressing pauses.
        times = np.asarray(episode["source_frame_indices"], dtype=np.float64) / source.fps  # converted to seconds
        keep = np.asarray(episode["active"], dtype=bool)
        attached = np.asarray(episode["attached"], dtype=bool)
        for start in np.flatnonzero(
            attached & ~np.r_[False, attached[:-1]]
        ):  # for each transition to True indice ('start') in attached
            keep |= (times >= times[start] - 0.2 - 1e-9) & (
                times <= times[start] + 0.4 + 1e-9
            )  # preserve frames between -0.2 and +0.4 s from attachment (with a small FP rounding tolerance)

        releases = np.flatnonzero(episode["solenoid"])
        if len(releases):
            keep[releases[0] :] = True

        episode["retained_indices"] = [index for index, retained in zip(episode["indices"], keep) if retained]
        episode["source_frame_indices"] = [
            index for index, retained in zip(episode["source_frame_indices"], keep) if retained
        ]
    retained_frames = sum(len(episode["retained_indices"]) for episode in episode_frames.values())
    if not retained_frames:
        raise ValueError(f"Selected episodes have no active frames at motion_epsilon={motion_epsilon}")

    features = copy.deepcopy(
        {key: value for key, value in source.meta.features.items() if key not in GENERATED_FEATURES}
    )
    for feature in features.values():
        feature["shape"] = tuple(feature["shape"])
        if feature["dtype"] == "video":
            feature["dtype"] = "image"
            feature.pop("info", None)

    filtered_repo_id = f"{repo_id}_active"
    destination = LeRobotDataset.create(
        repo_id=filtered_repo_id,
        root=destination_root,
        fps=source.fps,
        robot_type=source.meta.robot_type,
        features=features,
        use_videos=False,
        image_writer_threads=4,
    )
    episode_manifest = []
    try:
        for episode_index, episode in episode_frames.items():
            retained_indices = episode["retained_indices"]
            output_episode = destination.num_episodes if retained_indices else None
            solenoid_latched = False
            for index in retained_indices:
                frame = source[index]
                output_frame = {"task": frame["task"]}
                for key, feature in features.items():
                    value = to_numpy(frame[key])
                    if feature["dtype"] == "image":
                        # LeRobot reads float CHW RGB; its writer accepts HWC uint8 RGB.
                        value = value.transpose(1, 2, 0)
                        value = (np.clip(value, 0, 1) * 255).round().astype(np.uint8)
                    elif value.ndim == 0 and feature["shape"] == (1,):
                        # LeRobot reads one-element features such as bools as scalars.
                        value = value.reshape(1)
                    output_frame[key] = value.copy()
                # The observation precedes this frame's action.
                if solenoid_latched:
                    output_frame["observation.state"][5] = 1.0
                solenoid_latched = solenoid_latched or bool(output_frame["action"][5] >= 0.5)
                if solenoid_latched:
                    output_frame["action"][5] = 1.0
                destination.add_frame(output_frame)
            if retained_indices:
                # Keep episode boundaries: ACT chunks must not span demonstrations.
                destination.save_episode()
            entry = {
                "source_episode": episode_index,
                "output_episode": output_episode,
                "source_frames": episode["source_frames"],
                "retained_frames": len(retained_indices),
                "removed_frames": episode["source_frames"] - len(retained_indices),
                "source_frame_indices": episode["source_frame_indices"],
            }
            episode_manifest.append(entry)
            print(
                f"Episode {episode_index}: kept {entry['retained_frames']}/{entry['source_frames']} frames; "
                f"removed {entry['removed_frames']} idle frames"
                + (" (empty episode skipped)" if not retained_indices else ""),
                flush=True,
            )
    finally:
        destination.finalize()

    manifest = {
        "source_repo_id": repo_id,
        "source_root": str(source_root),
        "episodes": episode_manifest,
        "source_frames": source.num_frames,
        "retained_frames": retained_frames,
        "removed_frames": source.num_frames - retained_frames,
        "motion_epsilon": motion_epsilon,
        "solenoid_action_latched": True,
        "solenoid_state_latched": True,
        "attachment_window_seconds": {"before": 0.2, "after": 0.4},
        "preserve_release_to_episode_end": True,
        "fps": source.fps,
        "timing": "Idle frames outside protected windows removed; retained actions are consecutive at the source FPS.",
    }
    (destination_root / "preprocessing.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Kept {retained_frames}/{source.num_frames} frames across {destination.num_episodes} episodes.\n"
        f"Preprocessed dataset: {destination_root}",
        flush=True,
    )
    return filtered_repo_id
