import time

import cv2
import mujoco
from mujoco_env import MujocoEnv

if __name__ == "__main__":
    mujoco_env = MujocoEnv()

    # Offscreen renderer, viewing through the "workspace" camera
    renderer = mujoco.Renderer(mujoco_env.model, height=480, width=640)

    try:
        while True:
            step_start = time.perf_counter()

            mujoco_env.step_env()

            # Render from the "workspace" camera and show it with OpenCV
            renderer.update_scene(mujoco_env.data, camera="workspace")
            frame = renderer.render()  # RGB
            cv2.imshow("workspace", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # Pace to real time
            elapsed = time.perf_counter() - step_start
            sleep_time = mujoco_env.control_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        cv2.destroyAllWindows()
