#!/usr/bin/env python3

import math
import threading
import time

import numpy as np
import pigpio
import rospy
from sensor_msgs.msg import JointState

from robot_controller.msg import EndEffectorCommand


class ActionExecutor:
    SERVO_PINS = [2, 3, 4, 5]
    PUMP_PIN = 18
    SOLENOID_PIN = 23

    def __init__(self):
        # TODO: fix for new topics + interfaces
        self.sub = rospy.Subscriber(
            "/joint_states",
            JointState,
            self.joint_states_callback,
            queue_size=10,
        )
        self.sub = rospy.Subscriber(
            "/end_effector_command",
            EndEffectorCommand,
            self.ee_commands_callback,
            queue_size=10,
        )

        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError("Could not connect to pigpiod")

        self.lock = threading.Lock()

        self.angle1 = None
        self.angle2 = None
        self.angle3 = None
        self.angle4 = None

        self.pump_on = False
        self.solenoid_on = False

    def joint_states_callback(self, msg: JointState):
        joint_dict = dict(zip(msg.name, msg.position))

        with self.lock:
            if "joint1" in joint_dict:
                self.angle1 = joint_dict["joint1"]
            if "joint2" in joint_dict:
                self.angle2 = joint_dict["joint2"]
            if "joint3" in joint_dict:
                self.angle3 = joint_dict["joint3"]
            if "joint4" in joint_dict:
                self.angle4 = joint_dict["joint4"]

    def ee_commands_callback(self, msg: EndEffectorCommand):
        with self.lock:
            self.pump_on = msg.pump
            self.solenoid_on = msg.solenoid

    def control_loop(self):
        control_freq = 50
        rate = rospy.Rate(control_freq)  # 50 Hz
        scale = 1000 / 90

        count = 0
        averaging_period = 10  # seconds
        start = time.perf_counter()
        last = start

        tau = 0.1  # time constant

        cmd = np.array([None, None, None, None])

        while not rospy.is_shutdown():
            count += 1

            if count == control_freq * averaging_period:
                elapsed = time.perf_counter() - start
                rospy.loginfo(f"Average controller freq: {count / elapsed:.2f} Hz")
                count = 0
                start = time.perf_counter()

            with self.lock:
                angle1 = self.angle1
                angle2 = self.angle2
                angle3 = self.angle3
                angle4 = self.angle4

                pump_on = self.pump_on
                solenoid_on = self.solenoid_on

            if None not in [angle1, angle2, angle3, angle4]:
                now = time.perf_counter()
                dt = now - last
                alpha = 1 - math.exp(-dt / tau)

                if np.any(cmd == None):  # noqa
                    cmd = np.array([angle1, angle2, angle3, angle4])
                else:
                    cmd[0] += (angle1 - cmd[0]) * alpha
                    cmd[1] += (angle2 - cmd[1]) * alpha
                    cmd[2] += (angle3 - cmd[2]) * alpha
                    cmd[3] += (angle4 - cmd[3]) * alpha

                duty1 = np.clip(500 + (math.degrees(cmd[0]) + 90) * scale - 50, 500, 2500)
                duty2 = np.clip(500 + (math.degrees(cmd[1]) + 90) * scale - 50, 500, 2500)
                duty3 = np.clip(500 + (math.degrees(cmd[2]) + 90) * scale + 350, 500, 2500)
                duty4 = np.clip(500 + (math.degrees(cmd[3]) + 90) * scale - 100, 500, 2500)

                self.pi.set_servo_pulsewidth(self.SERVO_PINS[0], duty1)
                self.pi.set_servo_pulsewidth(self.SERVO_PINS[1], duty2)
                self.pi.set_servo_pulsewidth(self.SERVO_PINS[2], duty3)
                self.pi.set_servo_pulsewidth(self.SERVO_PINS[3], duty4)

            self.pi.write(self.PUMP_PIN, pump_on)
            self.pi.write(self.SOLENOID_PIN, solenoid_on)

            last = time.perf_counter()

            rate.sleep()


def main():
    rospy.init_node("action_executor")

    controller = ActionExecutor()

    control_thread = threading.Thread(target=controller.control_loop, daemon=True)
    control_thread.start()

    rospy.loginfo(f"{rospy.get_name()} started")
    rospy.spin()


if __name__ == "__main__":
    main()
