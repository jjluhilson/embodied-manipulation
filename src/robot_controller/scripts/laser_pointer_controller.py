#!/usr/bin/env python3

import math

import rospy
from sensor_msgs.msg import JointState

from robot_controller.msg import PadData


class PadToJointStates:
    wallDistance = 1.0
    wallDistance2 = wallDistance * wallDistance
    L1 = 0.0711
    L2 = 0.0179
    L3 = 0.113866
    L4 = 0.0199
    L5 = 0.113866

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

        self.joint_names = ["joint1", "joint2", "joint3"]

    def pad_callback(self, msg: PadData):
        x = msg.x / 20480 - 0.8  # -0.8 -> 0.8
        y = 1 - msg.y / 32768  # 1 -> 0

        dZ = y - self.L1
        thetaT = math.atan(dZ / self.wallDistance)

        theta1 = math.atan(x / self.wallDistance)  # between -7 and 173 deg
        theta2 = -(math.pi / 2 - thetaT) * 180 / math.pi + 83  # between -7 and 173 deg
        theta3 = (
            math.pi / 2
            - math.atan(
                (dZ - self.L3 * math.sin(thetaT)) / (math.sqrt(self.wallDistance2 + x * x) + self.L3 * math.cos(thetaT))
            )
            - theta2
        )  # -5 -> 175

        conversion = 180 / math.pi
        theta1 = theta1 * conversion + 83
        theta2 = -theta2 + 83
        theta3 = theta3 + 85

        # theta3 = theta3 - 100

        if theta1 < -7:
            theta1 = -7
        elif theta1 > 173:
            theta1 = 173

        if theta2 < -7:
            theta2 = -7
        elif theta2 > 173:
            theta2 = 173

        if theta3 < -5:
            theta3 = -5
        elif theta3 > 175:
            theta3 = 175

        theta1 = 180 - theta1

        # print(f"{theta1}\t{theta2}\t{theta3}")

        theta1 = theta1 - 90
        theta1 = math.radians(theta1)
        theta2 = theta2 - 90
        theta2 = math.radians(theta2)
        theta3 = theta3 - 90
        theta3 = math.radians(theta3)

        joint_msg = JointState()
        joint_msg.header.stamp = rospy.Time.now()
        joint_msg.name = self.joint_names
        joint_msg.position = [theta1, theta2, theta3]

        # velocity / effort are optional
        # joint_msg.velocity = []
        # joint_msg.effort = []

        self.joint_pub.publish(joint_msg)


def main():
    rospy.init_node("pad_to_joint_states")

    PadToJointStates()

    rospy.loginfo("pad_to_joint_states node started")
    rospy.spin()


if __name__ == "__main__":
    main()
