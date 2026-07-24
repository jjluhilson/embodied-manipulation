#!/usr/bin/env python3

import math

import numpy as np
import pigpio
import rospy
from sensor_msgs.msg import JointState


class ServoController:
    def __init__(self):
        self.sub = rospy.Subscriber(
            "/joint_states",
            JointState,
            self.joint_states_callback,
            queue_size=10,
        )

        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError("Could not connect to pigpiod")

    def joint_states_callback(self, msg: JointState):
        joint_dict = dict(zip(msg.name, msg.position))

        angle1 = None
        angle2 = None
        angle3 = None
        angle4 = None

        if "joint1" in joint_dict:
            angle1 = joint_dict["joint1"]
        if "joint2" in joint_dict:
            angle2 = joint_dict["joint2"]
        if "joint3" in joint_dict:
            angle3 = joint_dict["joint3"]
        if "joint4" in joint_dict:
            angle4 = joint_dict["joint4"]

        scale = 1000 / 90

        duty1 = np.clip(500 + (math.degrees(angle1) + 90) * scale - 50, 500, 2500)
        duty2 = np.clip(500 + (math.degrees(angle2) + 90) * scale - 50, 500, 2500)
        duty3 = np.clip(500 + (math.degrees(angle3) + 90) * scale + 350, 500, 2500)
        duty4 = np.clip(500 + (math.degrees(angle4) + 90) * scale - 100, 500, 2500)

        self.pi.set_servo_pulsewidth(2, duty1)
        self.pi.set_servo_pulsewidth(3, duty2)
        self.pi.set_servo_pulsewidth(4, duty3)
        self.pi.set_servo_pulsewidth(5, duty4)


def main():
    rospy.init_node("servo_controller")

    ServoController()

    rospy.loginfo("servo_controller node started")
    rospy.spin()


if __name__ == "__main__":
    main()
