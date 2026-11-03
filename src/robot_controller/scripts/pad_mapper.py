#!/usr/bin/env python3

import threading
from collections import deque

import rospy

from robot_controller.msg import CartesianGoalMsg, EndEffectorCommandMsg, PadData


class PadMapper:
    QUEUE_LENGTH = 3

    def __init__(self):
        # Publishers
        self.cartesian_goal_pub = rospy.Publisher(
            "/cartesian_goal",
            CartesianGoalMsg,
            queue_size=10,
        )

        # Subscriber
        self.pad_sub = rospy.Subscriber(
            "/pad_data",
            PadData,
            self.pad_callback,
            queue_size=10,
        )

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
        self.ee_pitch = 0

        self.lock = threading.Lock()
        threading.Thread(target=self.publish_loop, daemon=True).start()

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
                self.ee_pitch -= 0.005
            elif msg.buttons[3]:
                self.ee_pitch += 0.005

    def publish_loop(self):
        rate = rospy.Rate(50)  # 50 Hz continuous publishing

        while not rospy.is_shutdown():
            cartesian_goal_msg = CartesianGoalMsg()
            cartesian_goal_msg.header.stamp = rospy.Time.now()
            cartesian_goal_msg.ee_x = self.x
            cartesian_goal_msg.ee_y = self.y
            cartesian_goal_msg.ee_z = self.z
            cartesian_goal_msg.ee_pitch = self.ee_pitch

            ee_command_msg = EndEffectorCommandMsg()
            ee_command_msg.pump = self.pump_on
            ee_command_msg.solenoid = self.solenoid_on

            cartesian_goal_msg.ee_command = ee_command_msg

            self.ee_pub.publish(cartesian_goal_msg)
            rate.sleep()


def main():
    rospy.init_node("pad_mapper")

    PadMapper()

    rospy.loginfo(f"{rospy.get_name()} started")
    rospy.spin()


if __name__ == "__main__":
    main()
