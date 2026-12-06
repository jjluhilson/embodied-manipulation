import socket
import struct
import threading

import rospy

from robot_controller.msg import EndEffectorCommandMsg, RobotCommand, RobotStateMsg


class JointStateSocketClient:
    DOF = 4

    def __init__(self, host="127.0.0.1", port=5000):
        self.host = host
        self.port = port
        self.socket = None

        self.latest_robot_command = None

        self.lock = threading.Lock()

        # Connect to the MuJoCo socket server with retry logic
        self.connect_socket()

        self.sub = rospy.Subscriber("/robot_command", RobotCommand, self.robot_command_callback, queue_size=10)

        self.pub = rospy.Publisher("/set_robot_state", RobotStateMsg, queue_size=10)

        threading.Thread(target=self.send_data, daemon=True).start()
        threading.Thread(target=self.receive_data, daemon=True).start()

    def connect_socket(self):
        rospy.loginfo("Connecting to MuJoCo socket at %s:%s...", self.host, self.port)
        while not rospy.is_shutdown():
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((self.host, self.port))
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                rospy.loginfo("Connected to MuJoCo socket successfully!")
                break
            except socket.error:
                rospy.logwarn_throttle(10.0, "MuJoCo socket unavailable; retrying every second.")
                rospy.sleep(1.0)

    def send_data(self):
        rate = rospy.Rate(50)  # 50 Hz

        while not rospy.is_shutdown():
            with self.lock:
                latest_robot_command = self.latest_robot_command
                if not latest_robot_command:
                    continue

            latest_joint_angles = latest_robot_command.joint_states.position

            # commanded robot state. corresponds directly to latest_joint_angles for sim but not for real
            latest_robot_state = latest_robot_command.robot_state

            heading = latest_robot_state.heading
            radius = latest_robot_state.radius
            height = latest_robot_state.height
            pitch = latest_robot_state.pitch

            pump = latest_robot_state.ee_command.pump
            solenoid = latest_robot_state.ee_command.solenoid

            # Pack array of floats into binary format (8 bytes per double precision float)
            num_doubles = self.DOF + 4  # DOF + heading/radius/height/pitch
            payload = struct.pack(
                f"<{num_doubles}d??",
                *latest_joint_angles,
                heading,
                radius,
                height,
                pitch,
                pump,
                solenoid,
            )  # *object unpacks said object

            try:
                self.socket.sendall(payload)
            except socket.error:
                rospy.logerr("Lost connection to MuJoCo socket. Reconnecting...")
                self.connect_socket()

            rate.sleep()

    def robot_command_callback(self, msg):
        with self.lock:
            self.latest_robot_command = msg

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
        response_format = "<4d??"
        response_size = struct.calcsize(response_format)

        while not rospy.is_shutdown():
            conn = self.socket

            if conn is None:
                rospy.sleep(0.1)
                continue

            try:
                data = self._recv_exact(conn, response_size)

                if not data:
                    rospy.logwarn_throttle(5.0, "MuJoCo socket disconnected.")
                    rospy.sleep(0.1)
                    continue

                heading, radius, height, pitch, pump, solenoid = struct.unpack(response_format, data)
                rospy.logdebug("Received from MuJoCo: %s", (heading, radius, height, pitch, pump, solenoid))

                msg = RobotStateMsg()
                msg.heading = heading
                msg.radius = radius
                msg.height = height
                msg.pitch = pitch

                ee_command = EndEffectorCommandMsg()
                ee_command.pump = pump
                ee_command.solenoid = solenoid

                msg.ee_command = ee_command

                self.pub.publish(msg)

            except socket.error as exc:
                rospy.logerr_throttle(5.0, "Error receiving from MuJoCo: %s", exc)
                rospy.sleep(0.1)


if __name__ == "__main__":
    rospy.init_node("mujoco_socket_bridge", anonymous=True)
    bridge = JointStateSocketClient(host="127.0.0.1", port=5000)
    rospy.spin()
