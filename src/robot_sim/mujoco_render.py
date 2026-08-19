import time

import cv2
import mujoco
from mujoco_env import MujocoEnv


if __name__ == "__main__":
    mujoco_env = MujocoEnv()

    # Offscreen renderer, viewing through the "workspace" camera
    renderer = mujoco.Renderer(mujoco_env.model, height=480, width=640)

    iteration_count = 0
    last_time = time.perf_counter()

    # print(f"{dir(mujoco_env.model)=}")

    print("Number of geoms:", mujoco_env.model.ngeom)
    print("Number of meshes:", mujoco_env.model.nmesh)
    print("Number of vertices:", mujoco_env.model.nmeshvert)
    print("Number of faces:", mujoco_env.model.nmeshface)

    try:
        while True:
            step_start = time.perf_counter()

            mujoco_env.step_env()

            # Render from the "workspace" camera and show it with OpenCV
            renderer.update_scene(mujoco_env.data, camera="workspace")
            workspace_frame = renderer.render()  # RGB
            workspace_frame_bgr = cv2.cvtColor(workspace_frame, cv2.COLOR_RGB2BGR)

            # Render from the "workspace" camera and show it with OpenCV
            renderer.update_scene(mujoco_env.data, camera="ee_camera")
            ee_camera_frame = renderer.render()  # RGB
            ee_camera_frame_bgr = cv2.cvtColor(ee_camera_frame, cv2.COLOR_RGB2BGR)

            combined_frame = cv2.hconcat([workspace_frame_bgr, ee_camera_frame_bgr])

            cv2.imshow("Dual camera view", combined_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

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
    finally:
        cv2.destroyAllWindows()
