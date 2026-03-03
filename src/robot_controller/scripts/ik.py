#!/usr/bin/env python3

import math
import threading

import rospy
from sensor_msgs.msg import JointState

from robot_controller.msg import PadData


class InverseKinematics:
    L1 = 0.0504
    L2 = 0.0207
    L3 = 0.0182
    L4 = 0.11387
    L5 = 0.0205
    L6 = 0.11387
    L7 = 0.03171  # horizontal
    L8 = 0.03282  # vertical

    def __init__(self):
        # Publisher
        self.joint_pub = rospy.Publisher(
            "/joint_states",
            JointState,
            queue_size=10,
        )

        # Subscriber
        self.pad_sub = rospy.Subscriber(
            "/pad_data",
            PadData,
            self.pad_callback,
            queue_size=10,
        )

        self.joint_names = ["joint1", "joint2", "joint3", "joint4"]

        self.theta1 = 0.0
        self.theta2 = 0.0
        self.theta3 = 0.0
        self.theta4 = 0.0

        self.heading = 0.0
        self.length = 0.0
        self.height = 0.1
        self.ee_orientation = 0

        self.lock = threading.Lock()

        # Start input thread
        threading.Thread(target=self.input_loop, daemon=True).start()

        threading.Thread(target=self.publish_loop, daemon=True).start()

    def input_loop(self):
        while not rospy.is_shutdown():
            with self.lock:
                heading = self.heading
                length = self.length
                height = self.height - self.L1 - self.L2

            height = height + self.L8 * math.cos(self.ee_orientation)
            length = length - self.L8 * math.sin(self.ee_orientation)

            sin_theta3 = -(math.pow(length, 2) + math.pow(height, 2) - math.pow(self.L4, 2) - math.pow(self.L6, 2)) / (
                2 * self.L4 * self.L6
            )  # negative since this result is always negative and we need positive theta3

            if abs(sin_theta3) > 1:
                print("target position outside workspace")
                continue

            cos_theta3 = math.sqrt(1 - math.pow(sin_theta3, 2))  # positive here is elbow up, negative is elbow down
            theta3 = math.atan2(sin_theta3, cos_theta3)

            beta = math.atan2(height, length)

            alpha = math.atan2(
                self.L6 * math.sin(math.pi / 2 + theta3), self.L4 + self.L6 * math.cos(math.pi / 2 + theta3)
            )

            theta2 = -math.pi / 2 + alpha + beta

            ee_dist = self.L4 * math.sin(-theta2) + self.L6 * math.cos(theta2 - theta3)
            heading_offset = math.atan2(self.L2 - self.L5 + self.L7, ee_dist)

            theta1 = heading - heading_offset

            theta4 = -theta2 + theta3 + self.ee_orientation

            with self.lock:
                self.theta1 = theta1
                self.theta2 = theta2
                self.theta3 = theta3
                self.theta4 = theta4

    def pad_callback(self, msg: PadData):
        x = msg.x / 20480 - 0.8  # -0.8 -> 0.8
        y = 1 - msg.y / 32768  # 1 -> 0

        # x = x * math.pi / 2 / 0.8
        # y = y * 0.2

        with self.lock:
            self.heading = -x * math.pi / 2 / 0.8
            self.length = y * 0.2

            if msg.bottom_pressed:
                self.height -= 0.001
            elif msg.top_pressed:
                self.height += 0.001

    def publish_loop(self):
        rate = rospy.Rate(20)  # 20 Hz continuous publishing

        while not rospy.is_shutdown():
            msg = JointState()
            msg.header.stamp = rospy.Time.now()
            msg.name = self.joint_names

            with self.lock:
                msg.position = [self.theta1, self.theta2, self.theta3, self.theta4]

            self.joint_pub.publish(msg)
            rate.sleep()


def main():
    rospy.init_node("inverse_kinematics")

    InverseKinematics()

    rospy.loginfo("inverse_kinematics node started")
    rospy.spin()


if __name__ == "__main__":
    main()
