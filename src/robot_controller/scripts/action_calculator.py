#!/usr/bin/env python3

import threading

import kinematics.kinematics as kinematics
import rospy
from kinematics.kinematics import CartesianTarget, RobotState, RobotStateDelta
from kinematics.robot_state_tracker import RobotStateTracker
from sensor_msgs.msg import JointState

from robot_controller.msg import (
    CartesianGoalMsg,
    EndEffectorCommandMsg,
    RobotStateDeltaMsg,
    RobotStateMsg,
    SimCommand,
)


class ActionCalculator:
    def __init__(self):
        # Publishers
        self.sim_command_pub = rospy.Publisher(
            "/sim_command",
            SimCommand,
            queue_size=10,
        )

        # Subscriber
        self.cartesian_goal_sub = rospy.Subscriber(
            "/cartesian_goal",
            CartesianGoalMsg,
            self.cartesian_goal_callback,
            queue_size=10,
        )
        self.ee_delta_sub = rospy.Subscriber(
            "/robot_state_delta",
            RobotStateDeltaMsg,
            self.robot_state_delta_callback,
            queue_size=10,
        )
        self.set_robot_state_sub = rospy.Subscriber(
            "/set_robot_state",
            RobotStateMsg,
            self.set_robot_state_callback,
            queue_size=10,
        )

        self.joint_names = ["joint1", "joint2", "joint3", "joint4"]

        self.robot_state_tracker = RobotStateTracker()

        self.theta0, self.theta1, self.theta2, self.theta3 = kinematics.inverse_kinematics(
            self.robot_state_tracker.robot_state
        )  # set appropriate default joint angles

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

    def cartesian_goal_callback(self, msg: CartesianGoalMsg):
        goal = CartesianTarget(
            x=msg.ee_x, y=msg.ee_y, z=msg.ee_z, ee_pitch=msg.ee_pitch, pump=msg.pump, solenoid=msg.solenoid
        )

        with self.lock:
            self.robot_state_tracker.update_state(goal=goal)
            self.lock.notify()

    def robot_state_delta_callback(self, msg: RobotStateDeltaMsg):
        # apply x and y relative to EE yaw, and z in world frame
        delta = RobotStateDelta(
            heading=msg.delta_heading,
            radius=msg.delta_radius,
            height=msg.delta_height,
            ee_pitch=msg.delta_pitch,
            pump=msg.ee_command.pump,
            solenoid=msg.ee_command.solenoid,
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
            pump=msg.ee_command.pump,
            solenoid=msg.ee_command.solenoid,
        )

        with self.lock:
            self.robot_state_tracker.update_state(state=state)
            self.lock.notify()

    def publish_loop(self):
        rate = rospy.Rate(50)  # 50 Hz continuous publishing

        while not rospy.is_shutdown():
            with self.lock:
                joint_states = [self.theta0, self.theta1, self.theta2, self.theta3]
                latest_robot_state_delta = self.robot_state_tracker.latest_robot_state_delta

            sim_command = SimCommand()
            sim_command.header.stamp = rospy.Time.now()

            joint_msg = JointState()
            joint_msg.name = self.joint_names
            joint_msg.position = joint_states

            sim_command.joint_states = joint_msg

            state_delta_msg = RobotStateDeltaMsg()
            state_delta_msg.delta_heading = latest_robot_state_delta.heading
            state_delta_msg.delta_radius = latest_robot_state_delta.radius
            state_delta_msg.delta_height = latest_robot_state_delta.height
            state_delta_msg.delta_pitch = latest_robot_state_delta.ee_pitch

            ee_command_msg = EndEffectorCommandMsg()
            ee_command_msg.pump = latest_robot_state_delta.pump
            ee_command_msg.solenoid = latest_robot_state_delta.solenoid

            state_delta_msg.ee_command = ee_command_msg
            sim_command.robot_state_delta = state_delta_msg

            self.sim_command_pub.publish(sim_command)
            rate.sleep()


def main():
    rospy.init_node("action_calculator")

    ActionCalculator()

    rospy.loginfo(f"{rospy.get_name()} started")
    rospy.spin()


if __name__ == "__main__":
    main()
