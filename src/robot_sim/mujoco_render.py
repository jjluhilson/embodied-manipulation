import argparse
import math
import time
from dataclasses import astuple

import cv2
import kinematics.kinematics as kinematics
import mujoco
import numpy as np
from dataset_handler import Dataset
from mujoco_env import MujocoEnv

IMG_SIZE = 480

L1 = 0.1205
L2 = 0.14
L3 = 0.124
L41 = 0.02733
L42 = 0.02525
L4 = math.hypot(L41, L42)


def label(img: np.ndarray, text: str, position: tuple[int, int] = (10, 28)) -> np.ndarray:
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Record demonstration episodes")
    parser.add_argument(
        "--pull-from-hub", action="store_true", help="Download the Hugging Face dataset before recording"
    )
    parser.add_argument("--push-to-hub", action="store_true", help="Upload saved episodes to Hugging Face on exit")
    args = parser.parse_args()
    if (args.pull_from_hub or args.push_to_hub) and not args.record:
        parser.error("--pull-from-hub and --push-to-hub require --record")

    mujoco_env = MujocoEnv()

    renderer = mujoco.Renderer(mujoco_env.model, height=IMG_SIZE, width=IMG_SIZE)

    record = args.record
    if record:
        dataset_handler = Dataset(fps=mujoco_env.RENDER_HZ, img_size=IMG_SIZE, pull_from_hub=args.pull_from_hub)
        dataset = dataset_handler.dataset

    iteration_count = 0
    last_time = time.perf_counter()

    steps_per_render = round(mujoco_env.render_dt / mujoco_env.control_dt)
    control_step = 0

    iteration_count = 0
    last_time = time.perf_counter()

    mujoco_env.reset_scene()

    # timer used for catch-up behaviour
    start_time = time.perf_counter()
    loop_iteration = 0

    # tuple containing frame dict + previous commanded state to calculate action
    if record:
        pending_data = None

    try:
        while True:
            step_start = time.perf_counter()

            if control_step == 0:  # render
                heading, radius, height, pitch = kinematics.forward_kinematics(
                    *mujoco_env.joint_angles
                )  # measured not recorded values

                # Render from the "workspace" camera and show it with OpenCV
                renderer.update_scene(mujoco_env.data, camera="workspace")
                workspace_frame = renderer.render()  # RGB
                workspace_frame_bgr = label(cv2.cvtColor(workspace_frame, cv2.COLOR_RGB2BGR), "ws view")

                # Render from the end effector camera and show it with OpenCV
                renderer.update_scene(mujoco_env.data, camera="ee_camera")
                ee_camera_frame = renderer.render()  # RGB
                ee_camera_frame_bgr = label(cv2.cvtColor(ee_camera_frame, cv2.COLOR_RGB2BGR), "ee view")

                combined_frame = cv2.hconcat([workspace_frame_bgr, ee_camera_frame_bgr])
                label(
                    combined_frame,
                    f"ee_pitch: {math.degrees(pitch):+.1f} deg ({pitch:+.3f} rad)  "
                    f"pump: {'ON' if mujoco_env.commanded_robot_state.pump else 'OFF'}",
                    (10, combined_frame.shape[0] - 15),
                )

                cv2.imshow("Dual camera view", combined_frame)

                if record:
                    # always grab the previous commanded robot state (even if idle) so delta is accurate
                    commanded_robot_state = mujoco_env.commanded_robot_state

                    if mujoco_env.start_recording and pending_data is not None:
                        prev_frame, prev_commanded_state = pending_data
                        action_delta = commanded_robot_state - prev_commanded_state
                        prev_frame["action"] = np.array(astuple(action_delta)).astype(np.float32)
                        dataset.add_frame(prev_frame)

                    # record dataset frame - done one frame later so we know what action was applied following these observations
                    pending_data = (
                        {
                            "observation.workspace_image": workspace_frame,
                            "observation.end_effector_image": ee_camera_frame,
                            "observation.state": np.array(
                                [
                                    heading,
                                    radius,
                                    height,
                                    pitch,
                                    commanded_robot_state.pump,
                                    commanded_robot_state.solenoid,
                                ]
                            ).astype(np.float32),
                            "cube_position": mujoco_env.cube_position.astype(np.float32),
                            "cube_attached": np.array([mujoco_env.attached], dtype=np.bool_),
                            "plate_position": np.array(mujoco_env.plate.initial_position).astype(np.float32),
                            "task": "Move the cube to the green plate",
                        },
                        commanded_robot_state,
                    )

                if mujoco_env.cube_rested_on_plate:
                    if record:
                        dataset.save_episode()
                    mujoco_env.reset_scene()
                    if record:
                        dataset.clear_episode_buffer()
                        pending_data = None
                    # reset timer per episode
                    start_time = time.perf_counter()
                    loop_iteration = 0
                    continue  # capture the reset pose before stepping env so next episodes first delta is accurate

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            mujoco_env.step_env()
            control_step = (control_step + 1) % steps_per_render

            loop_iteration += 1
            target_time = start_time + loop_iteration * mujoco_env.control_dt
            sleep_time = target_time - time.perf_counter()

            if sleep_time > 0:
                time.sleep(sleep_time)  # wait to maintain desired frequency

            if iteration_count % 10 == 0:
                current_time = time.perf_counter()
                elapsed = current_time - last_time
                frequency = 10 / elapsed

                last_time = current_time

            iteration_count += 1
    finally:
        if record:
            dataset.clear_episode_buffer()
            dataset.finalize()
        cv2.destroyAllWindows()
        if record and args.push_to_hub:
            dataset_handler.push_to_hub(private=False)
