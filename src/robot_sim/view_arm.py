import mujoco
import mujoco.viewer

MODEL_PATH = "/root/ros_ws/src/robot_sim/henry.xml"
OUTPUT_PATH = "/root/ros_ws/src/robot_sim/henry_corrected.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

real_masses = {
    "rotating_base_link": 0.2,
    "upper_arm_link": 0.15,
    "lower_arm_link": 0.12,
    "end_effector_mount_link": 0.02,
}

for name, real_mass in real_masses.items():
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id == -1:
        raise ValueError(f"No body named '{name}' in the model")

    old_mass = model.body_mass[body_id]
    scale = real_mass / old_mass

    model.body_mass[body_id] = real_mass
    model.body_inertia[body_id] *= scale
    print(f"{name}: {old_mass:.5f} kg -> {real_mass:.5f} kg  (inertia x{scale:.3f})")

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

mujoco.viewer.launch(model, data)
