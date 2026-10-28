import socket
import struct
import threading

import numpy as np
import rospy
from sensor_msgs.msg import JointState

from robot_controller.msg import EndEffectorCommand, RobotStateMsg


class JointStateSocketClient:
    DOF = 4

    def __init__(self, host="127.0.0.1", port=5000):
        self.host = host
        self.port = port
        self.socket = None
        self.latest_joint_angles = np.zeros(self.DOF)
        self.latest_pump_command = False
        self.latest_solenoid_command = False

        self.lock = threading.Lock()

        # Connect to the MuJoCo socket server with retry logic
        self.connect_socket()

        rospy.Subscriber("/joint_states", JointState, self.joint_callback, queue_size=10)
        rospy.Subscriber("/end_effector_command", EndEffectorCommand, self.ee_command_callback, queue_size=10)

        self.pub = rospy.Publisher("/set_robot_state", RobotStateMsg, queue_size=10)

        threading.Thread(target=self.send_data, daemon=True).start()
        threading.Thread(target=self.receive_data, daemon=True).start()

    def connect_socket(self):
        while not rospy.is_shutdown():
            try:
                rospy.loginfo(f"Attempting to connect to MuJoCo socket at {self.host}:{self.port}...")
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((self.host, self.port))
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                rospy.loginfo("Connected to MuJoCo socket successfully!")
                break
            except socket.error:
                rospy.logwarn("Connection failed. Retrying in 1 second...")
                rospy.sleep(1.0)

    def send_data(self):
        rate = rospy.Rate(50)  # 50 Hz

        while not rospy.is_shutdown():
            with self.lock:
                latest_joint_angles = self.latest_joint_angles
                latest_pump_command = self.latest_pump_command
                latest_solenoid_command = self.latest_solenoid_command

            # Pack array of floats into binary format (8 bytes per double precision float)
            payload = struct.pack(
                f"<{self.DOF}d??", *latest_joint_angles, latest_pump_command, latest_solenoid_command
            )  # *object unpacks said object

            try:
                self.socket.sendall(payload)
            except socket.error:
                rospy.logerr("Lost connection to MuJoCo socket. Reconnecting...")
                self.connect_socket()

            rate.sleep()

    def joint_callback(self, msg):
        if len(msg.position) > 0:
            with self.lock:
                self.latest_joint_angles = msg.position

    def ee_command_callback(self, msg):
        with self.lock:
            self.latest_pump_command = msg.pump
            self.latest_solenoid_command = msg.solenoid

    def _recv_exact(self, conn: socket, size: int):
        buf = bytearray()
        while len(buf) < size:
            chunk = conn.recv(size - len(buf))
            if not chunk:
                # peer closed the connection
                return None
            buf.extend(chunk)
        return bytes(buf)

    def receive_data(self):
        response_format = "<4d"
        response_size = struct.calcsize(response_format)

        while not rospy.is_shutdown():
            conn = self.socket

            if conn is None:
                rospy.sleep(0.1)
                continue

            try:
                data = self._recv_exact(conn, response_size)

                if not data:
                    rospy.logwarn("MuJoCo socket disconnected.")
                    continue

                heading, radius, height, pitch = struct.unpack(response_format, data)
                rospy.loginfo(f"Received from MuJoCo: {heading, radius, height, pitch}")

                msg = RobotStateMsg()
                msg.heading = heading
                msg.radius = radius
                msg.height = height
                msg.pitch = pitch

                self.pub.publish(msg)

            except socket.error as exc:
                rospy.logerr(f"Error receiving from MuJoCo: {exc}")


if __name__ == "__main__":
    rospy.init_node("mujoco_socket_bridge", anonymous=True)
    bridge = JointStateSocketClient(host="127.0.0.1", port=5000)
    rospy.spin()
