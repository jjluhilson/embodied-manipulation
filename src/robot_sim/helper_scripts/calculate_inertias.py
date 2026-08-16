import mujoco

MODEL_PATH = "/root/ros_ws/src/robot_sim/archived/henry.xml"
# MODEL_PATH = "/root/ros_ws/src/robot_controller/tmp/asset/robotis_omy/omy.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

print("<!-- Copy and paste these tags inside their respective <body ...> tags -->\n")


def print_inertias():
    for i in range(model.nbody):
        body = model.body(i)
        name = body.name

        # Skip the world body (id 0)
        if i == 0:
            continue

        # 3. Extract the compiled inertial properties
        mass = body.mass[0]

        # Center of mass position relative to the body frame
        pos = body.ipos

        # Orientation of the principal axes of inertia (quaternion: w, x, y, z)
        quat = body.iquat

        # Principal moments of inertia (diagonal of the inertia tensor)
        diaginertia = body.inertia

        # 4. Format as an MJCF XML tag
        print(f"<!-- Body: {name if name else f'Unnamed Body {i}'} -->")
        print(
            f"<inertial "
            f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
            f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}" '
            f'mass="{mass:.6f}" '
            f'diaginertia="{diaginertia[0]:.6f} {diaginertia[1]:.6f} {diaginertia[2]:.6f}"/>'
        )
        print()


print_inertias()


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

print_inertias()
