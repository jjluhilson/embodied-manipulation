import mujoco
import numpy as np

MODEL_PATH = "/root/ros_ws/src/robot_sim/henry.xml"


def compute_pd_gains(model, data, natural_frequency=10.0, damping_ratio=1.0):
    mujoco.mj_forward(model, data)

    # Dense joint-space inertia matrix
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)

    print(f"{'Joint':20} {'Inertia':>10} {'kp':>10} {'kv':>10}")
    print("-" * 55)

    for i in range(model.nv):
        inertia = M[i, i]

        kp = inertia * natural_frequency**2
        kv = 2 * damping_ratio * inertia * natural_frequency

        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)

        print(f"{joint_name:20} {inertia:10.4f} {kp:10.2f} {kv:10.2f}")


model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

data.qpos = [0, 0, 0, 0]
mujoco.mj_forward(model, data)

compute_pd_gains(
    model,
    data,
    natural_frequency=10.0,
    damping_ratio=1.0,
)
