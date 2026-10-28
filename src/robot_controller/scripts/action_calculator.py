#!/usr/bin/env python3

import threading

import kinematics.kinematics as kinematics
import rospy
from kinematics.kinematics import CartesianTarget, RobotState, RobotStateDelta
from kinematics.robot_state import RobotStateTracker
from sensor_msgs.msg import JointState

from robot_controller.msg import (
    EndEffectorCommand,
    EndEffectorDelta,
    EndEffectorGoal,
    RobotStateMsg,
)  # TODO: Other msg types end in Msg


class ActionCalculator:
    def __init__(self):
        # Publishers
        # TODO: JUST ONE PUBLISHER
        self.joint_pub = rospy.Publisher(
            "/joint_states",
            JointState,
            queue_size=10,
        )
        self.ee_pub = rospy.Publisher(
            "/end_effector_command",
            EndEffectorCommand,
            queue_size=10,
        )

        # Subscriber
        self.ee_goal_sub = rospy.Subscriber(
            "/end_effector_goal",
            EndEffectorGoal,
            self.ee_goal_callback,
            queue_size=10,
        )
        self.ee_delta_sub = rospy.Subscriber(
            "/end_effector_delta",
            EndEffectorDelta,
            self.ee_delta_callback,
            queue_size=10,
        )
        self.ee_delta_sub = rospy.Subscriber(
            "/set_robot_state",
            RobotStateMsg,
            self.set_robot_state_callback,
            queue_size=10,
        )

        self.joint_names = ["joint1", "joint2", "joint3", "joint4"]

        self.robot_state_tracker = RobotStateTracker()

        self.lock = threading.Condition()

        # Start input thread
        threading.Thread(target=self.control_loop, daemon=True).start()

        threading.Thread(target=self.publish_loop, daemon=True).start()

    def control_loop(self):
        while not rospy.is_shutdown():
            with self.lock:
                notified = self.lock.wait(timeout=0.5)  # frees up CPU resource from busy-wait loop

                if not notified:
                    continue

            theta0, theta1, theta2, theta3 = kinematics.inverse_kinematics(self.robot_state_tracker.robot_state)

            with self.lock:
                self.theta0 = theta0
                self.theta1 = theta1
                self.theta2 = theta2
                self.theta3 = theta3

    def ee_goal_callback(self, msg: EndEffectorGoal):
        goal = CartesianTarget(
            x=msg.ee_x, y=msg.ee_y, z=msg.ee_z, ee_pitch=msg.ee_pitch, pump=msg.pump, solenoid=msg.solenoid
        )

        with self.lock:
            self.robot_state_tracker.update_state(goal=goal)
            self.lock.notify()

    def ee_delta_callback(self, msg: EndEffectorDelta):
        # apply x and y relative to EE yaw, and z in world frame
        delta = RobotStateDelta(
            heading=msg.delta_heading,
            radius=msg.delta_radius,
            height=msg.delta_height,
            ee_pitch=msg.delta_pitch,
            pump=msg.pump,
            solenoid=msg.solenoid,
        )

        with self.lock:
            self.robot_state_tracker.update_state(state_delta=delta)
            self.lock.notify()

    def set_robot_state_callback(self, msg):
        state = RobotState(
            heading=msg.heading,
            radius=msg.radius,
            height=msg.height,
            ee_pitch=msg.pitch,
            pump=msg.pump,
            solenoid=msg.solenoid,
        )

        with self.lock:
            self.robot_state_tracker.update_state(state=state)
            self.lock.notify()

    def publish_loop(self):
        rate = rospy.Rate(50)  # 50 Hz continuous publishing

        while not rospy.is_shutdown():
            joint_msg = JointState()
            joint_msg.header.stamp = rospy.Time.now()
            joint_msg.name = self.joint_names

            with self.lock:
                joint_msg.position = [self.theta0, self.theta1, self.theta2, self.theta3]
                pump_on = self.pump_on
                solenoid_on = self.solenoid_on

            self.joint_pub.publish(joint_msg)

            ee_msg = EndEffectorCommand()
            ee_msg.header.stamp = rospy.Time.now()
            ee_msg.pump = pump_on
            ee_msg.solenoid = solenoid_on

            self.ee_pub.publish(ee_msg)
            rate.sleep()


def main():
    rospy.init_node("action_calculator")

    ActionCalculator()

    rospy.loginfo(f"{rospy.get_name()} started")
    rospy.spin()


if __name__ == "__main__":
    main()
