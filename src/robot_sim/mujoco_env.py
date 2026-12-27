import math
import time
from typing import Tuple

import kinematics.kinematics as kinematics
import mujoco
import numpy as np
from joint_states_socket_server import JointStatesSocketServer
from kinematics.robot_state_tracker import RobotStateTracker


class Cube:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.joint_id = model.body_jntadr[self.body_id]
        self.qpos_addr = model.jnt_qposadr[self.joint_id]
        self.dof_adr = model.body_dofadr[self.body_id]

        self.initial_position = data.qpos[self.qpos_addr : self.qpos_addr + 3]


class Plate:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_plate")
        self.geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_plate_geom")
        self.mocap_idx = model.body_mocapid[self.body_id]

        self.initial_position = data.mocap_pos[self.mocap_idx]


class MujocoEnv:
    MODEL_PATH = "/root/ros_ws/src/robot_sim/scene/scene.xml"
    ALIGNMENT_THRESHOLD = 0.9  # alignment tolerance for picking objects up

    CONTROL_HZ = 50
    RENDER_HZ = 25

    DEFAULT_DOF = 4

    JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4"]

    def __init__(self, listen_to_ros: bool = True):
        self.model = mujoco.MjModel.from_xml_path(self.MODEL_PATH)
        joints = [self.model.joint(name) for name in self.JOINT_NAMES]
        self._joint_qpos_indices = [int(joint.qposadr[0]) for joint in joints]
        self._joint_dof_indices = [int(joint.dofadr[0]) for joint in joints]
        self.joint_limits = [  # grab joint limits from the model if they exist
            tuple(self.model.jnt_range[joint.id]) if self.model.jnt_limited[joint.id] else (-np.inf, np.inf)
            for joint in joints
        ]

        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Socket receiver for joint state updates
        self.listen_to_ros = listen_to_ros
        if self.listen_to_ros:
            self.socket_server = JointStatesSocketServer(host="127.0.0.1", port=5000)
            # self.latest_ctrl is only used to determine when to record or not. will only record if listening to ROS
            self.latest_ctrl = np.zeros(self.socket_server.DOF)
            self.start_recording = False
        else:
            # create independent robot state tracker for the sim when not depending on the ROS side tracker
            self.robot_state_tracker = RobotStateTracker(self.joint_limits)

        self.control_dt = 1.0 / self.CONTROL_HZ
        self.render_dt = 1.0 / self.RENDER_HZ

        # Need to step physics model multiple times to catch up with control loop
        physics_dt = self.model.opt.timestep
        self.steps_per_control = int(self.control_dt / physics_dt)

        # Mujoco object IDs
        self.weld_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "vacuum_weld")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "end_effector_link")
        self.suction_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "suction_face")

        self.cube = Cube(self.model, self.data)
        self.plate = Plate(self.model, self.data)

        self.attached = False

        self.commanded_robot_state = kinematics.RobotState()  # state as commanded via the action calculator. NOT the same as the recorded state by reading joints state in MuJoCo

    @property
    def joint_angles(self) -> np.ndarray:
        """Measured angles of the four arm joints."""
        return self.data.qpos[self._joint_qpos_indices]

    @property
    def cube_position(self) -> np.ndarray:
        """Current cube position in world coordinates."""
        return self.data.qpos[self.cube.qpos_addr : self.cube.qpos_addr + 3].copy()

    def step_env(self):
        # apply latest robot joint angles
        if self.listen_to_ros:
            # ensure ctrl and state stay in sync when being read from socket
            with self.socket_server.lock:
                commanded_ctrl = self.socket_server.latest_ctrl.copy()
                commanded_state = self.socket_server.latest_state
        else:
            # self.robot_state_tracker will be updated before step_env is called in playback/inference mode
            commanded_ctrl = self.robot_state_tracker.joint_angles
            commanded_state = self.robot_state_tracker.robot_state

        self.data.ctrl = commanded_ctrl
        self.commanded_robot_state = commanded_state  # NB: state != joint angles

        # starts recording AFTER first arm movement input
        if self.listen_to_ros and not self.start_recording and np.any(self.data.ctrl != self.latest_ctrl):
            print("Start recording")  # TODO: only send if in recording mode
            self.start_recording = True

        self.latest_ctrl = self.data.ctrl.copy()

        if self.commanded_robot_state.pump and not self.commanded_robot_state.solenoid and not self.attached:
            self.try_attach_cube()
        if self.commanded_robot_state.solenoid and self.attached:
            self.release_cube()

        # step physics sim
        for _ in range(self.steps_per_control):
            mujoco.mj_step(self.model, self.data)

    def __del__(self):
        if self.listen_to_ros:
            self.socket_server.close()

    def reset_scene(self):
        self.set_random_arm_state()
        self.randomise_cube_position()
        self.randomise_plate_position()

        if self.listen_to_ros:
            self.latest_ctrl = self.socket_server.latest_ctrl.copy()

            if self.start_recording:
                self.start_recording = False
                print("Stop recording")

    def set_random_arm_state(self):
        while True:  # try to generate new random arm state until reachable
            rand_heading = np.random.uniform(-np.pi / 2, np.pi / 2)
            rand_radius = np.random.uniform(0.02, 0.25)
            rand_height = np.random.uniform(0.15, 0.4)
            rand_pitch = np.random.uniform(-np.pi / 4, np.pi / 4)

            state = kinematics.RobotState(
                heading=rand_heading,
                radius=rand_radius,
                height=rand_height,
                ee_pitch=rand_pitch,
                pump=False,
                solenoid=False,
            )
            if kinematics.reachable(state, self.joint_limits):
                break

        self.set_arm_state(state)

    def set_arm_state(self, state: kinematics.RobotState):
        """Sets the arm state.
        Applies gripper commands regardless of reachability."""
        if self.listen_to_ros:
            self.socket_server.set_arm_state(state)
            time.sleep(0.2)  # allow ros to catch up
        else:
            self.robot_state_tracker.update_state(state=state)

        # Start recording/playback from rest, with measured joints near their targets.
        for _ in range(2 * self.CONTROL_HZ):  # at most two simulated seconds
            self.step_env()
            if np.allclose(self.joint_angles, self.data.ctrl, rtol=0, atol=1e-3) and np.allclose(
                self.data.qvel[self._joint_dof_indices], 0, rtol=0, atol=1e-2
            ):
                break
        else:
            raise RuntimeError("Arm did not settle within two simulated seconds after setting its state")

    def randomise_cube_position(self):
        r = np.random.uniform(0.1, 0.25)
        theta = np.random.uniform(-np.pi / 2, np.pi / 2)
        new_position = [
            r * np.cos(theta),
            r * np.sin(theta),
            0.03,
        ]

        self.set_cube_position(new_position)

    def set_cube_position(self, new_position: Tuple[float, float, float]):
        self.release_cube()

        self.data.qpos[self.cube.qpos_addr : self.cube.qpos_addr + 3] = new_position
        self.data.qpos[self.cube.qpos_addr + 3 : self.cube.qpos_addr + 7] = [1, 0, 0, 0]  # nominal orientation

        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

        self.cube.initial_position = new_position

    def randomise_plate_position(self):
        r = np.random.uniform(0.1, 0.25)
        theta = np.random.uniform(-np.pi / 2, np.pi / 2)
        new_position = [
            r * np.cos(theta),
            r * np.sin(theta),
            0.0005,
        ]

        self.set_plate_position(new_position)

    def set_plate_position(self, new_position: Tuple[float, float, float]):
        self.data.mocap_pos[self.plate.mocap_idx] = new_position

        mujoco.mj_forward(self.model, self.data)

        self.plate.initial_position = new_position

    @property
    def suction_face_touching_cube(self):
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            pair = {contact.geom1, contact.geom2}
            if pair != {self.suction_geom_id, self.cube.geom_id}:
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

    @property
    def cube_rested_on_plate(self):
        if self.attached:
            return False

        REST_LINEAR_VEL = 1e-4  # m/s, cube counts as stationary below this
        REST_ANGULAR_VEL = 1e-3  # rad/s
        SUPPORT_NORMAL_THRESHOLD = 0.998  # contact normal must be within ~3° of vertical

        supported = False
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if {contact.geom1, contact.geom2} != {self.plate.geom_id, self.cube.geom_id}:
                continue

            nz = contact.frame[2]
            if contact.geom1 == self.cube.geom_id:  # flip so nz > 0 is always when cube is above plate
                nz = -nz

            if nz > SUPPORT_NORMAL_THRESHOLD:  # nz = arccos(contact angle)
                supported = True
                break

        if not supported:
            return False

        qvel = self.data.qvel[self.cube.dof_adr : self.cube.dof_adr + 6]
        linear_speed = math.hypot(*qvel[:3])
        angular_speed = math.hypot(*qvel[3:])

        return bool(
            linear_speed < REST_LINEAR_VEL and angular_speed < REST_ANGULAR_VEL
        )  # linear and angular velocity ~ 0

    def attach_cube(self):
        ee_pos = self.data.xpos[self.ee_body_id]
        ee_quat = self.data.xquat[self.ee_body_id]
        cube_pos = self.data.xpos[self.cube.body_id]
        cube_quat = self.data.xquat[self.cube.body_id]

        ee_quat_inv = np.zeros(4)
        mujoco.mju_negQuat(ee_quat_inv, ee_quat)

        rel_pos = np.zeros(3)
        diff = cube_pos - ee_pos
        mujoco.mju_rotVecQuat(rel_pos, diff, ee_quat_inv)

        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, ee_quat_inv, cube_quat)

        self.model.eq_data[self.weld_id, 0:3] = 0.0  # anchor: leave at body2 origin
        self.model.eq_data[self.weld_id, 3:6] = rel_pos  # relpose position
        self.model.eq_data[self.weld_id, 6:10] = rel_quat  # relpose quaternion
        self.model.eq_data[self.weld_id, 10] = 1.0  # torquescale: 1 = full torque coupling

        self.data.eq_active[self.weld_id] = 1
        self.attached = True

    def try_attach_cube(self):
        if self.suction_face_touching_cube:
            self.attach_cube()

    def release_cube(self):
        self.data.eq_active[self.weld_id] = 0
        self.attached = False
