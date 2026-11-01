#!/usr/bin/env python3

import threading

import numpy as np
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

        # set appropriate default joint angles
        self.theta0, self.theta1, self.theta2, self.theta3 = self.robot_state_tracker.joint_angles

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

            theta0, theta1, theta2, theta3 = self.robot_state_tracker.joint_angles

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
        # convert delta_heading in arc length m to radians
        delta_heading_arc_length = msg.delta_heading
        delta_heading_rad = delta_heading_arc_length / self.robot_state_tracker.robot_state.radius
        delta_heading_rad_clamped = np.clip(
            delta_heading_rad, -RobotState.MAX_HEADING_STEP_RAD, RobotState.MAX_HEADING_STEP_RAD
        )

        delta = RobotStateDelta(
            heading=delta_heading_rad_clamped,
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
                robot_state = self.robot_state_tracker.robot_state

            sim_command = SimCommand()
            sim_command.header.stamp = rospy.Time.now()

            joint_msg = JointState()
            joint_msg.name = self.joint_names
            joint_msg.position = joint_states

            sim_command.joint_states = joint_msg

            state_msg = RobotStateMsg()
            state_msg.heading = robot_state.heading
            state_msg.radius = robot_state.radius
            state_msg.height = robot_state.height
            state_msg.pitch = robot_state.ee_pitch

            ee_command_msg = EndEffectorCommandMsg()
            ee_command_msg.pump = robot_state.pump
            ee_command_msg.solenoid = robot_state.solenoid

            state_msg.ee_command = ee_command_msg
            sim_command.robot_state = state_msg

            self.sim_command_pub.publish(sim_command)
            rate.sleep()


def main():
    rospy.init_node("action_calculator")

    ActionCalculator()

    rospy.loginfo(f"{rospy.get_name()} started")
    rospy.spin()


if __name__ == "__main__":
    main()
