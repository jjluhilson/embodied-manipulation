import time

import cv2
import kinematics.kinematics as kinematics
import mujoco
from dataset_handler import DatasetSampler
from mujoco_env import MujocoEnv

IMG_SIZE = 480
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4"]


# def play_episode(): ...


if __name__ == "__main__":
    mujoco_env = MujocoEnv(listen_to_ros=False)

    ds = DatasetSampler()

    renderer = mujoco.Renderer(mujoco_env.model, height=IMG_SIZE, width=IMG_SIZE)

    iteration_count = 0
    last_time = time.perf_counter()

    steps_per_render = round(mujoco_env.render_dt / mujoco_env.control_dt)

    try:
        for ep_idx in range(ds.num_episodes):
            for frame in ds.episode(ep_idx):
                if frame["frame_index"] == 0:
                    start_time = time.perf_counter()
                    last_time = time.perf_counter()

                    control_step = 0
                    loop_iteration = 0
                    iteration_count = 0
                    mujoco_env.set_cube_position(frame["initial_cube_position"])
                    mujoco_env.set_plate_position(frame["plate_position"])

                step_start = time.perf_counter()

                mujoco_env.step_env()
                control_step = (control_step + 1) % steps_per_render

                if control_step == 0:  # render
                    robot_state = frame["observation.state"].numpy()
                    ctrl = kinematics.robot_state_to_joint_angles(*robot_state[:4])
                    mujoco_env.data.ctrl = ctrl  # TODO: remove and actually try to recreate the inputs
                    mujoco_env.pump = robot_state[4]
                    mujoco_env.solenoid = robot_state[5]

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
        cv2.destroyAllWindows()
