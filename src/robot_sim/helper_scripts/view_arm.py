import mujoco
import mujoco.viewer

MODEL_PATH = "/root/ros_ws/src/robot_sim/robot_description/henry.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

mujoco.viewer.launch(model, data)
