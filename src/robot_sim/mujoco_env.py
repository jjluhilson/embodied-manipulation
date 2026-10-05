import mujoco
import numpy as np
from joint_states_socket_server import JointStatesSocketServer


class MujocoEnv:
    MODEL_PATH = "/root/ros_ws/src/robot_sim/scene/scene.xml"
    ALIGNMENT_THRESHOLD = 0.9  # alignment tolerance for picking objects up

    CONTROL_HZ = 50
    RENDER_HZ = 25

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(self.MODEL_PATH)

        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Socket receiver for joint state updates
        self.socket_server = JointStatesSocketServer(host="127.0.0.1", port=5000)

        self.control_dt = 1.0 / self.CONTROL_HZ
        self.render_dt = 1.0 / self.RENDER_HZ

        # Need to step physics model multiple times to catch up with control loop
        physics_dt = self.model.opt.timestep
        self.steps_per_control = int(self.control_dt / physics_dt)

        # Mujoco object IDs
        self.weld_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "vacuum_weld")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "end_effector_link")
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.suction_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "suction_face")
        self.cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")

        self.attached = False

    def step_env(self):
        # apply latest robot joint angles
        self.data.ctrl = self.socket_server.latest_ctrl

        if self.socket_server.latest_pump and not self.socket_server.latest_solenoid and not self.attached:
            self.try_attach_cube()
        if self.socket_server.latest_solenoid and self.attached:
            self.release_cube()

        # step physics sim
        for _ in range(self.steps_per_control):
            mujoco.mj_step(self.model, self.data)

    def __del__(self):
        self.socket_server.close()

    @property
    def suction_face_touching_cube(self):
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            pair = {contact.geom1, contact.geom2}
            if pair != {self.suction_geom_id, self.cube_geom_id}:
                continue

            # contact.frame's first 3 elements are the world-frame contact normal
            normal = contact.frame[0:3]

            # face's outward direction in world frame - suction face points local +z here
            face_mat = self.data.geom_xmat[self.suction_geom_id].reshape(3, 3)
            face_normal = face_mat[:, 2]

            # normal may point either way depending on geom1/geom2 order; check both
            alignment = abs(np.dot(normal, face_normal))
            if alignment > self.ALIGNMENT_THRESHOLD:
                return True
        return False

    def attach_cube(self):
        ee_pos = self.data.xpos[self.ee_body_id]
        ee_quat = self.data.xquat[self.ee_body_id]
        cube_pos = self.data.xpos[self.cube_body_id]
        cube_quat = self.data.xquat[self.cube_body_id]

        ee_quat_inv = np.zeros(4)
        mujoco.mju_negQuat(ee_quat_inv, ee_quat)

        rel_pos = np.zeros(3)
        diff = cube_pos - ee_pos
        mujoco.mju_rotVecQuat(rel_pos, diff, ee_quat_inv)

        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, ee_quat_inv, cube_quat)

        self.model.eq_data[self.weld_id, 0:3] = 0.0  # anchor: leave at body2 origin
        self.model.eq_data[self.weld_id, 3:6] = rel_pos  # relpose position  (was [0:3])
        self.model.eq_data[self.weld_id, 6:10] = rel_quat  # relpose quaternion (was [3:7])
        self.model.eq_data[self.weld_id, 10] = 1.0  # torquescale: 1 = full torque coupling

        self.data.eq_active[self.weld_id] = 1
        self.attached = True

    def try_attach_cube(self):
        if self.suction_face_touching_cube:
            self.attach_cube()

    def release_cube(self):
        self.data.eq_active[self.weld_id] = 0
        self.attached = False
