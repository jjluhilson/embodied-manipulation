import math
import time

import cv2
import kinematics.kinematics as kinematics
import mujoco
import numpy as np
from dataset_handler import DatasetSampler
from mujoco_env import MujocoEnv

IMG_SIZE = 480
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4"]


def to_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def recorded_to_bgr(img) -> np.ndarray:
    """LeRobot gives CHW float [0, 1] RGB; convert to HWC uint8 BGR for OpenCV."""
    arr = to_numpy(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
    return cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)


def label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    mujoco_env = MujocoEnv(listen_to_ros=False)

    ds = DatasetSampler()

    frame_dt = 1.0 / ds.fps
    ticks_per_action = round(frame_dt / mujoco_env.control_dt)
    if ticks_per_action < 1 or not math.isclose(ticks_per_action * mujoco_env.control_dt, frame_dt, abs_tol=1e-9):
        raise ValueError("The recorded frame interval must be an integer multiple of the control interval")

    renderer = mujoco.Renderer(mujoco_env.model, height=IMG_SIZE, width=IMG_SIZE)

    iteration_count = 0
    last_time = time.perf_counter()

    try:
        for ep_idx in range(ds.num_episodes):
            total_frames = 0
            zero_action_frames = 0
            for frame in ds.episode(ep_idx):
                total_frames += 1
                action = to_numpy(frame["action"])
                if np.all(action == 0):
                    zero_action_frames += 1

                if frame["frame_index"] == 0:
                    start_time = time.perf_counter()
                    last_time = time.perf_counter()

                    control_step = 0
                    loop_iteration = 0
                    iteration_count = 0

                    state = to_numpy(frame["observation.state"])

                    mujoco_env.release_cube()
                    mujoco_env.set_arm_state(
                        state=kinematics.RobotState(
                            heading=state[0],
                            radius=state[1],
                            height=state[2],
                            ee_pitch=state[3],
                            pump=state[4],
                            solenoid=state[5],
                        )
                    )
                    mujoco_env.set_cube_position(frame["cube_position"])
                    mujoco_env.set_plate_position(frame["plate_position"])

                recorded_workspace_frame_bgr = label(
                    recorded_to_bgr(frame["observation.workspace_image"]), "recorded ws view"
                )
                recorded_ee_camera_frame_bgr = label(
                    recorded_to_bgr(frame["observation.end_effector_image"]), "recorded ee view"
                )

                recorded_frame = cv2.hconcat([recorded_workspace_frame_bgr, recorded_ee_camera_frame_bgr])

                # Render from the "workspace" camera and show it with OpenCV
                renderer.update_scene(mujoco_env.data, camera="workspace")
                workspace_frame = renderer.render()  # RGB
                workspace_frame_bgr = label(cv2.cvtColor(workspace_frame, cv2.COLOR_RGB2BGR), "live workspace view")

                # Render from the end effector camera and show it with OpenCV
                renderer.update_scene(mujoco_env.data, camera="ee_camera")
                ee_camera_frame = renderer.render()  # RGB
                ee_camera_frame_bgr = label(cv2.cvtColor(ee_camera_frame, cv2.COLOR_RGB2BGR), "live ee view")

                live_frame = cv2.hconcat([workspace_frame_bgr, ee_camera_frame_bgr])

                combined_frame = cv2.vconcat([recorded_frame, live_frame])

                cv2.imshow("Recorded (top) vs live (bottom)", combined_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                # Match inference: spread each frame's motion over its control ticks.
                delta = kinematics.RobotStateDelta(
                    heading=float(action[0]) / ticks_per_action,
                    radius=float(action[1]) / ticks_per_action,
                    height=float(action[2]) / ticks_per_action,
                    ee_pitch=float(action[3]) / ticks_per_action,
                    pump=bool(action[4] >= 0.5),
                    solenoid=bool(action[5] >= 0.5),
                )

                for _ in range(ticks_per_action):
                    mujoco_env.robot_state_tracker.update_state(state_delta=delta)
                    mujoco_env.step_env()
            else:
                # Hold the final command for up to 0.2 s so the released cube can settle.
                for _ in range(round(0.2 / mujoco_env.control_dt)):
                    if mujoco_env.cube_rested_on_plate:
                        break
                    mujoco_env.step_env()
                print(
                    f"Episode {ep_idx}: {zero_action_frames}/{total_frames} frames have zero action; "
                    f"cube settled on plate: {mujoco_env.cube_rested_on_plate}"
                )
    finally:
        cv2.destroyAllWindows()
