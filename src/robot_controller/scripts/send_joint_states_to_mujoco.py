import socket
import struct

import numpy as np
import rospy
from sensor_msgs.msg import JointState


class JointStateSocketClient:
    DOF = 4

    def __init__(self, host="127.0.0.1", port=5000):
        self.host = host
        self.port = port
        self.socket = None
        self.latest_joint_angles = np.zeros(self.DOF)

        # Connect to the MuJoCo socket server with retry logic
        self.connect_socket()

        rospy.Subscriber("/joint_states", JointState, self.joint_callback, queue_size=10)

    def connect_socket(self):
        while not rospy.is_shutdown():
            try:
                rospy.loginfo(f"Attempting to connect to MuJoCo socket at {self.host}:{self.port}...")
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((self.host, self.port))
                rospy.loginfo("Connected to MuJoCo socket successfully!")
                break
            except socket.error:
                rospy.logwarn("Connection failed. Retrying in 1 second...")
                rospy.sleep(1.0)

    def joint_callback(self, msg):
        if len(msg.position) > 0:
            self.latest_joint_angles = msg.position

            # Pack array of floats into binary format (8 bytes per double precision float)
            payload = struct.pack(f"<{self.DOF}d", *self.latest_joint_angles)
            try:
                self.socket.sendall(payload)
            except socket.error:
                rospy.logerr("Lost connection to MuJoCo socket. Reconnecting...")
                self.connect_socket()


if __name__ == "__main__":
    rospy.init_node("mujoco_socket_bridge", anonymous=True)
    bridge = JointStateSocketClient(host="127.0.0.1", port=5000)
    rospy.spin()
