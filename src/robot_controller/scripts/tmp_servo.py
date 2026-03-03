#!/usr/bin/env python3


import pigpio
import rospy
from sensor_msgs.msg import JointState


def main():
    pi = pigpio.pi()
    if not pi.connected:
        raise RuntimeError("Could not connect to pigpiod")
    while True:
        val = float(input("value: "))
        pi.set_servo_pulsewidth(2, val)


if __name__ == "__main__":
    main()
