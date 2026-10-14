#!/usr/bin/env python3

import math
import threading

import rospy
from sensor_msgs.msg import JointState

from robot_controller.msg import EndEffectorCommand, EndEffectorDelta, EndEffectorGoal, RobotState


class ActionCalculator:
    L1 = 0.1205
    L2 = 0.14
    L3 = 0.124
    L41 = 0.02733
    L42 = 0.02525
    L4 = math.sqrt(L41**2 + L42**2)

    MIN_REACH_RADIUS = 0.01  # minimum radius to prevent flipping behaviour
    MAX_HEADING_STEP_RAD = 0.2  # maximum heading change at small radii

    def __init__(self):
        # Publishers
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
            RobotState,
            self.set_robot_state_callback,
            queue_size=10,
        )

        self.joint_names = ["joint1", "joint2", "joint3", "joint4"]

        self.theta0 = 0.0
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.theta3 = 0.0

        self.pump_on = False
        self.solenoid_on = False

        self.x = 0.18
        self.y = 0.0
        self.z = 0.08
        self.ee_pitch = 0

        self.prev_x = None
        self.prev_y = None
        self.prev_z = None
        self.prev_ee_pitch = None

        self.lock = threading.Condition()

        # Start input thread
        threading.Thread(target=self.control_loop, daemon=True).start()

        threading.Thread(target=self.publish_loop, daemon=True).start()

    def _state_changed(self):
        return (
            self.x is not None
            and self.y is not None
            and self.z is not None
            and (
                self.x != self.prev_x
                or self.y != self.prev_y
                or self.z != self.prev_z
                or self.ee_pitch != self.prev_ee_pitch
            )
        )

    def control_loop(self):
        while not rospy.is_shutdown():
            with self.lock:
                notified = self.lock.wait_for(
                    self._state_changed, timeout=0.5
                )  # frees up CPU resource from busy-wait loop

                if not notified:
                    continue

                radius_star = math.sqrt(self.x**2 + self.y**2)
                height_star = self.z - self.L1
                x_star = self.x
                y_star = self.y
                ee_pitch = self.ee_pitch

            height = height_star + self.L42 * math.cos(ee_pitch) + self.L41 * math.sin(ee_pitch)
            radius = radius_star + self.L42 * math.sin(ee_pitch) - self.L41 * math.cos(ee_pitch)

            cos_theta2 = -(radius**2 + height**2 - self.L2**2 - self.L3**2) / (2 * self.L2 * self.L3)

            if abs(cos_theta2) > 1:
                rospy.logwarn("target position outside workspace")
                with self.lock:
                    self.x = self.prev_x
                    self.y = self.prev_y
                    self.z = self.prev_z
                    self.ee_pitch = self.prev_ee_pitch
                continue
            else:
                self.prev_x = x_star
                self.prev_y = y_star
                self.prev_z = height_star + self.L1
                self.prev_ee_pitch = ee_pitch

            sin_theta2 = math.sqrt(1 - cos_theta2**2)  # positive here is elbow up, negative is elbow down
            theta2 = math.atan2(sin_theta2, cos_theta2) - math.pi

            beta = math.atan2(-height, radius)

            alpha = math.atan2(self.L3 * sin_theta2, self.L2 + self.L3 * -cos_theta2)

            theta1 = -math.pi / 2 + alpha - beta

            theta3 = -ee_pitch - (theta1 + theta2 + math.pi / 2)

            theta0 = math.atan2(y_star, x_star)

            # print(f"{theta0=:.4f}\t{radius_star=:.4f}\t{self.z=:.4f}\t{ee_pitch=:.4f}")

            with self.lock:
                self.theta0 = theta0
                self.theta1 = theta1
                self.theta2 = theta2
                self.theta3 = theta3

    def ee_goal_callback(self, msg: EndEffectorGoal):
        with self.lock:
            # map to cartesian space
            self.x = msg.ee_x
            self.y = msg.ee_y
            self.z = msg.ee_z
            self.ee_pitch = msg.ee_pitch
            self.pump_on = msg.pump
            self.solenoid_on = msg.solenoid
            self.lock.notify()

    def ee_delta_callback(self, msg: EndEffectorDelta):
        # apply x and y relative to EE yaw, and z in world frame

        with self.lock:
            radius = math.sqrt(self.x**2 + self.y**2)
            heading = math.atan2(self.y, self.x)

            angular_step = msg.delta_heading / radius
            angular_step = max(-self.MAX_HEADING_STEP_RAD, min(angular_step, self.MAX_HEADING_STEP_RAD))

            new_heading = heading + angular_step
            new_radius = radius + msg.delta_radius

            new_radius = max(new_radius, self.MIN_REACH_RADIUS)

            self.x = new_radius * math.cos(new_heading)
            self.y = new_radius * math.sin(new_heading)
            self.z += msg.delta_height
            self.ee_pitch += msg.delta_pitch
            self.pump_on = msg.pump
            self.solenoid_on = msg.solenoid
            self.lock.notify()

    def set_robot_state_callback(self, msg):
        with self.lock:
            self.x = msg.radius * math.cos(msg.heading)
            self.y = msg.radius * math.sin(msg.heading)
            self.z = msg.height
            self.ee_pitch = msg.pitch
            # TODO:
            # self.pump_on = msg.pump
            # self.solenoid_on = msg.solenoid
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
