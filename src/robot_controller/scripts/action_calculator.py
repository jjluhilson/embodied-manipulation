#!/usr/bin/env python3

import math
import threading
from collections import deque

import rospy
from sensor_msgs.msg import JointState

from robot_controller.msg import EndEffectorCommands, PadData


class ActionCalculator:
    L1 = 0.1205
    L2 = 0.14
    L3 = 0.124
    L41 = 0.02733
    L42 = 0.0195
    L4 = math.sqrt(math.pow(L41, 2) + math.pow(L42, 2))

    QUEUE_LENGTH = 3

    def __init__(self):
        # Publishers
        self.joint_pub = rospy.Publisher(
            "/joint_states",
            JointState,
            queue_size=10,
        )
        self.ee_pub = rospy.Publisher(
            "/end_effector_commands",
            EndEffectorCommands,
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

        self.theta0 = 0.0
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.theta3 = 0.0

        self.pump_on = False
        self.solenoid_on = False

        self.button_0_buffer = deque(maxlen=self.QUEUE_LENGTH)
        self.button_1_buffer = deque(maxlen=self.QUEUE_LENGTH)
        self.button_0_buffer.append(False)
        self.button_1_buffer.append(False)
        self.previous_button_0 = False

        self.x = 0.18
        self.y = 0.0
        self.z = 0.08
        self.ee_orientation = 0

        self.prev_x = self.x
        self.prev_y = self.y
        self.prev_z = self.z

        self.lock = threading.Lock()

        # Start input thread
        threading.Thread(target=self.input_loop, daemon=True).start()

        threading.Thread(target=self.publish_loop, daemon=True).start()

    def input_loop(self):
        while not rospy.is_shutdown():
            with self.lock:
                length_star = math.sqrt(math.pow(self.x, 2) + math.pow(self.y, 2))
                height_star = self.z - self.L1
                x_star = self.x
                y_star = self.y

            height = height_star + self.L42 * math.cos(self.ee_orientation) + self.L41 * math.sin(self.ee_orientation)
            length = length_star + self.L42 * math.sin(self.ee_orientation) - self.L41 * math.cos(self.ee_orientation)

            cos_theta2 = -(math.pow(length, 2) + math.pow(height, 2) - math.pow(self.L2, 2) - math.pow(self.L3, 2)) / (
                2 * self.L2 * self.L3
            )

            if abs(cos_theta2) > 1:
                rospy.logwarn("target position outside workspace")
                with self.lock:
                    self.x = self.prev_x
                    self.y = self.prev_y
                    self.z = self.prev_z
                continue
            else:
                self.prev_x = x_star
                self.prev_y = y_star
                self.prev_z = height_star + self.L1

            sin_theta2 = math.sqrt(1 - math.pow(cos_theta2, 2))  # positive here is elbow up, negative is elbow down
            theta2 = math.atan2(sin_theta2, cos_theta2) - math.pi

            beta = math.atan2(-height, length)

            alpha = math.atan2(self.L3 * sin_theta2, self.L2 + self.L3 * -cos_theta2)

            theta1 = -math.pi / 2 + alpha - beta

            theta3 = -self.ee_orientation - (theta1 + theta2 + math.pi / 2)

            theta0 = math.atan2(y_star, x_star)

            with self.lock:
                self.theta0 = theta0
                self.theta1 = theta1
                self.theta2 = theta2
                self.theta3 = theta3

    def pad_callback(self, msg: PadData):
        x = msg.x / 20480 - 0.8  # -0.8 -> 0.8
        y = 1 - msg.y / 32768  # 1 -> 0

        self.button_0_buffer.append(msg.buttons[0])
        self.button_1_buffer.append(msg.buttons[1])

        with self.lock:
            # map to cartesian space
            self.x = y * 0.2 + 0.1
            self.y = -x * 0.2

            if msg.bottom_pressed:
                self.z -= 0.001
            elif msg.top_pressed:
                self.z += 0.001

            button_0 = all(self.button_0_buffer)

            if button_0 and not self.previous_button_0:
                self.pump_on = not self.pump_on

            self.previous_button_0 = button_0

            if all(self.button_1_buffer):
                self.solenoid_on = True
            elif not any(self.button_1_buffer):
                self.solenoid_on = False

            if msg.buttons[2]:
                self.ee_orientation -= 0.005
            elif msg.buttons[3]:
                self.ee_orientation += 0.005

    def publish_loop(self):
        rate = rospy.Rate(50)  # 50 Hz continuous publishing

        while not rospy.is_shutdown():
            joint_msg = JointState()
            joint_msg.header.stamp = rospy.Time.now()
            joint_msg.name = self.joint_names

            with self.lock:
                joint_msg.position = [self.theta0, self.theta1, self.theta2, self.theta3]

            self.joint_pub.publish(joint_msg)

            ee_msg = EndEffectorCommands()
            ee_msg.header.stamp = rospy.Time.now()
            ee_msg.pump = self.pump_on
            ee_msg.solenoid = self.solenoid_on

            self.ee_pub.publish(ee_msg)
            rate.sleep()


def main():
    rospy.init_node("action_calculator")

    ActionCalculator()

    rospy.loginfo(f"{rospy.get_name()} started")
    rospy.spin()


if __name__ == "__main__":
    main()
