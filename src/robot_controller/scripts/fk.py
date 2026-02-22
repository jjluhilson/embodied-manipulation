#!/usr/bin/env python3

import math

import numpy as np
import rospy
from sensor_msgs.msg import JointState


class ForwardKinematics:
    L1 = 0.0504
    L2 = 0.0207
    L3 = 0.0182
    L4 = 0.11387
    L5 = 0.0205

    T_0 = np.eye(4)

    def __init__(self):
        self.sub = rospy.Subscriber(
            "/joint_states",
            JointState,
            self.joint_states_callback,
            queue_size=10,
        )

    def joint_states_callback(self, msg: JointState):
        joint_dict = dict(zip(msg.name, msg.position))

        theta1 = 0
        theta2 = 0
        theta3 = 0

        if "joint1" in joint_dict:
            theta1 = joint_dict["joint1"]
        if "joint2" in joint_dict:
            theta2 = joint_dict["joint2"]
        if "joint3" in joint_dict:
            theta3 = joint_dict["joint3"]

        T_1 = self.dh_matrix(0, 0, self.L1, math.pi + theta1)
        T_2 = self.dh_matrix(0, 0, self.L2, 0)
        T_3 = self.dh_matrix(math.pi / 2, 0, self.L3, math.pi / 2 + theta2)

        T_4 = self.dh_matrix(math.pi, self.L4, self.L5, math.pi / 2 + theta3)

        T_result = self.T_0 * T_1 * T_2 * T_3 * T_4

        # print(T_result)

        print(f"x: {T_result[0, 3]:0.6f}\ty: {T_result[1, 3]:0.6f}\tz: {T_result[2, 3]:0.6f}")

    def dh_matrix(self, alpha: float, a: float, d: float, theta: float):
        dh = np.matrix(
            [
                [math.cos(theta), -math.sin(theta), 0, a],
                [
                    math.sin(theta) * math.cos(alpha),
                    math.cos(theta) * math.cos(alpha),
                    -math.sin(alpha),
                    -math.sin(alpha) * d,
                ],
                [
                    math.sin(theta) * math.sin(alpha),
                    math.cos(theta) * math.sin(alpha),
                    math.cos(alpha),
                    math.cos(alpha) * d,
                ],
                [0, 0, 0, 1],
            ]
        )
        return dh


def main():
    rospy.init_node("forward_kinematics")

    ForwardKinematics()

    rospy.loginfo("forward_kinematics node started")
    rospy.spin()


if __name__ == "__main__":
    main()
