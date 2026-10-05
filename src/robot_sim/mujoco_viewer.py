import time

import mujoco
import mujoco.viewer
import numpy as np
from mujoco_env import MujocoEnv


def set_free_camera_from_named(model, data, viewer, cam_name, distance=1.0):
    """Initialize the viewer's free camera to match a named XML camera"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id == -1:
        raise ValueError(f"Camera '{cam_name}' not found in the model.")

    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)

    # MuJoCo cameras look along their local -z axis
    forward = -cam_mat[:, 2]

    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = cam_pos + forward * distance
    viewer.cam.distance = distance
    viewer.cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    viewer.cam.elevation = np.degrees(np.arcsin(forward[2]))


if __name__ == "__main__":
    mujoco_env = MujocoEnv()

    iteration_count = 0
    last_time = time.perf_counter()

    # Launch the native passive viewer
    with mujoco.viewer.launch_passive(mujoco_env.model, mujoco_env.data) as viewer:
        set_free_camera_from_named(mujoco_env.model, mujoco_env.data, viewer, "workspace", distance=1)

        while viewer.is_running():
            step_start = time.perf_counter()

            mujoco_env.step_env()

            # Sync changes to the viewer to update the 3D window
            viewer.sync()

            # Pace to real time
            elapsed = time.perf_counter() - step_start
            sleep_time = mujoco_env.control_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

            iteration_count += 1

            if iteration_count % 10 == 0:
                current_time = time.perf_counter()
                elapsed = current_time - last_time

                frequency = 10 / elapsed
                print(f"Loop frequency: {frequency:.2f} Hz")

                last_time = current_time
