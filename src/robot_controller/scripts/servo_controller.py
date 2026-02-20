#!/usr/bin/env python3

import math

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
        
        if "joint1" in joint_dict:
            angle1 = joint_dict["joint1"]
        if "joint2" in joint_dict:
            angle2 = joint_dict["joint2"]
        if "joint3" in joint_dict:
            angle3 = joint_dict["joint3"]

        scale = 1000/90

        duty1 = (500 + (math.degrees(angle1) + 90) * scale - 45)
        duty2 = (500 + (math.degrees(angle2) + 90) * scale - 45)
        duty3 = (500 + (math.degrees(angle3) + 90) * scale)

        print(f"{angle1} {angle2} {angle3}")
        print(f"{math.degrees(angle1)} {math.degrees(angle2)} {math.degrees(angle3)}")
        print(f"{duty1} {duty2} {duty3}\n\n")

        self.pi.set_servo_pulsewidth(2, duty1)
        self.pi.set_servo_pulsewidth(3, duty2)
        self.pi.set_servo_pulsewidth(4, duty3)


def main():
    rospy.init_node("servo_controller")

    ServoController()

    rospy.loginfo("servo_controller node started")
    rospy.spin()


if __name__ == "__main__":
    main()
