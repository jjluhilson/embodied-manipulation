import math
import time

import cv2
import mujoco
import numpy as np
from dataset_handler import Dataset
from mujoco_env import MujocoEnv

IMG_SIZE = 480
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4"]

L1 = 0.1205
L2 = 0.14
L3 = 0.124
L41 = 0.02733
L42 = 0.02525
L4 = math.sqrt(L41**2 + L42**2)


def forward_kinematics(theta0, theta1, theta2, theta3):  # TODO: move to kinematics.py
    """Not true forward kinematics
    Instead computing the heading,radius,height,pitch in the format expected by the model"""
    a2 = theta1 + math.pi / 2
    a3 = theta1 + theta2 + math.pi / 2
    pitch = -(theta1 + theta2 + theta3 + math.pi / 2)

    # wrist point in the arm's vertical plane
    radius = L2 * math.cos(a2) + L3 * math.cos(a3)
    height = L2 * math.sin(a2) + L3 * math.sin(a3)

    # undo the wrist offsets your IK applies, to get the tool tip
    radius = radius - L42 * math.sin(pitch) + L41 * math.cos(pitch)
    z = height - L42 * math.cos(pitch) - L41 * math.sin(pitch) + L1

    return theta0, radius, z, pitch  # heading, radius, height, pitch


if __name__ == "__main__":
    mujoco_env = MujocoEnv()

    renderer = mujoco.Renderer(mujoco_env.model, height=IMG_SIZE, width=IMG_SIZE)

    record = input("Do you wish to record data? y/n: ").upper() == "Y"
    if record:
        dataset = Dataset(fps=mujoco_env.RENDER_HZ, img_size=IMG_SIZE).dataset

    joint_qpos_indices = np.array([mujoco_env.model.joint(name).qposadr for name in JOINT_NAMES])

    iteration_count = 0
    last_time = time.perf_counter()

    steps_per_render = round(mujoco_env.render_dt / mujoco_env.control_dt)
    control_step = 0

    start_time = time.perf_counter()
    loop_iteration = 0

    iteration_count = 0
    last_time = time.perf_counter()

    mujoco_env.reset_scene()

    previous_robot_state = mujoco_env.robot_state

    try:
        while True:
            step_start = time.perf_counter()

            mujoco_env.step_env()
            control_step = (control_step + 1) % steps_per_render

            if control_step == 0:  # render
                # Render from the "workspace" camera and show it with OpenCV
                renderer.update_scene(mujoco_env.data, camera="workspace")
                workspace_frame = renderer.render()  # RGB
                workspace_frame_bgr = cv2.cvtColor(workspace_frame, cv2.COLOR_RGB2BGR)

                # Render from the end effector camera and show it with OpenCV
                renderer.update_scene(mujoco_env.data, camera="ee_camera")
                ee_camera_frame = renderer.render()  # RGB
                ee_camera_frame_bgr = cv2.cvtColor(ee_camera_frame, cv2.COLOR_RGB2BGR)

                combined_frame = cv2.hconcat([workspace_frame_bgr, ee_camera_frame_bgr])

                cv2.imshow("Dual camera view", combined_frame)

                # if record and mujoco_env.start_recording:
                if record and mujoco_env.start_recording:
                    joint_angles = mujoco_env.data.qpos[joint_qpos_indices]
                    heading, radius, height, pitch = forward_kinematics(
                        joint_angles[0][0], joint_angles[1][0], joint_angles[2][0], joint_angles[3][0]
                    )

                    # compute commanded robot state (action) delta since last frame was recorded
                    robot_state = mujoco_env.robot_state
                    delta = robot_state - previous_robot_state
                    previous_robot_state = robot_state

                    # record dataset frame
                    dataset.add_frame(
                        {
                            "observation.workspace_image": workspace_frame,
                            "observation.end_effector_image": ee_camera_frame,
                            "observation.state": np.array(
                                [heading, radius, height, pitch, mujoco_env.pump, mujoco_env.solenoid]
                            ).astype(np.float32),
                            "action": np.concatenate(  # TODO: use action deltas here
                                (mujoco_env.data.ctrl, [mujoco_env.pump, mujoco_env.solenoid])
                            ).astype(np.float32),
                            "initial_cube_position": np.array(mujoco_env.cube.initial_position).astype(np.float32),
                            "plate_position": np.array(mujoco_env.plate.initial_position).astype(np.float32),
                            "task": "Move the cube to the green plate",
                        },
                    )

                if mujoco_env.cube_rested_on_plate:  # TODO: stops too fast, give it a few frames
                    if record:
                        dataset.save_episode()
                    mujoco_env.reset_scene()
                    if record:
                        dataset.clear_episode_buffer()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            loop_iteration += 1
            target_time = start_time + loop_iteration * mujoco_env.control_dt
            sleep_time = target_time - time.perf_counter()

            if sleep_time > 0:
                time.sleep(sleep_time)  # wait to maintain desired frequency

            if iteration_count % 10 == 0:
                current_time = time.perf_counter()
                elapsed = current_time - last_time
                frequency = 10 / elapsed

                # drift = time.perf_counter() - target_time
                # print(f"Loop frequency: {frequency:.2f} Hz | drift: {drift * 1000:+.1f}ms")
                last_time = current_time

            iteration_count += 1
    finally:
        if record:
            dataset.clear_episode_buffer()
            dataset.finalize()
        cv2.destroyAllWindows()
