import time

import mujoco
import mujoco.viewer
from joint_states_socket_server import JointStatesSocketServer

MODEL_PATH = "/root/ros_ws/src/robot_sim/robot_description/henry.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# Socket receiver for joint state updates
socket_server = JointStatesSocketServer(host="127.0.0.1", port=5000)

control_hz = 50
control_dt = 1.0 / control_hz

# Need to step physics model multiple times to catch up with control loop
physics_dt = model.opt.timestep
steps_per_control = int(control_dt / physics_dt)

# Launch the native passive viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    try:
        while viewer.is_running():
            step_start = time.perf_counter()

            # apply latest robot joint angles
            data.ctrl = socket_server.latest_ctrl

            # step physics sim
            for _ in range(steps_per_control):
                mujoco.mj_step(model, data)

            # Sync changes to the viewer to update the 3D window
            viewer.sync()

            # Pace to real time
            elapsed = time.perf_counter() - step_start
            sleep_time = control_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        socket_server.close()
