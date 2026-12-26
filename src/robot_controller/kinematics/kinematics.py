from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

L1 = 0.1205
L2 = 0.14
L3 = 0.124
L41 = 0.02733
L42 = 0.02525
L4 = math.sqrt(L41**2 + L42**2)


@dataclass
class RobotState:
    MIN_REACH_RADIUS = 0.01  # minimum radius to prevent flipping behaviour
    MAX_HEADING_STEP_RAD = 0.2  # maximum heading change at small radii

    # use defaults so everything initialises with the same default state
    heading: float = 0.0
    radius: float = 0.18
    height: float = 0.08
    ee_pitch: bool = 0.0
    pump: bool = False
    solenoid: bool = False

    def __add__(self, delta: RobotStateDelta) -> RobotState:
        if not isinstance(delta, RobotStateDelta):
            return NotImplemented

        return RobotState(
            heading=self.heading + delta.heading,
            radius=self.radius + delta.radius,
            height=self.height + delta.height,
            ee_pitch=self.ee_pitch + delta.ee_pitch,
            pump=delta.pump,
            solenoid=delta.solenoid,
        )

    def __sub__(self, other: RobotState) -> RobotStateDelta:
        if not isinstance(other, RobotState):
            return NotImplemented

        return RobotStateDelta(
            heading=self.heading - other.heading,
            radius=self.radius - other.radius,
            height=self.height - other.height,
            ee_pitch=self.ee_pitch - other.ee_pitch,
            pump=self.pump,
            solenoid=self.solenoid,
        )

    def __eq__(self, other: RobotState) -> bool:
        if not isinstance(other, RobotState):
            return NotImplemented
        return (
            self.heading == other.heading
            and self.radius == other.radius
            and self.height == other.height
            and self.ee_pitch == other.ee_pitch
            and self.pump == other.pump
            and self.solenoid == other.solenoid
        )


@dataclass
class RobotStateDelta:
    heading: float = 0.0  # delta in rad - ROS uses arc length in m, requires conversion
    radius: float = 0.0  # delta in m
    height: float = 0.0  # delta in m
    ee_pitch: bool = 0.0  # delta in rad
    pump: bool = False  # pump state NOT delta
    solenoid: bool = False  # solenoid state NOT delta


@dataclass
class CartesianTarget:
    x: float
    y: float
    z: float
    ee_pitch: float
    pump: bool
    solenoid: bool


def inverse_kinematics(
    state: RobotState,
) -> Optional[Tuple[float, float, float, float]]:  # 4 joint angles or None if out of work limits
    # Compute radius and height for arm linkage (not including end effector)
    radius_star = state.radius + L42 * math.sin(state.ee_pitch) - L41 * math.cos(state.ee_pitch)
    height_star = state.height - L1 + L42 * math.cos(state.ee_pitch) + L41 * math.sin(state.ee_pitch)

    cos_theta2 = -(radius_star**2 + height_star**2 - L2**2 - L3**2) / (2 * L2 * L3)

    if abs(cos_theta2) > 1:  # Target pose is unreachable
        return None

    sin_theta2 = math.sqrt(1 - cos_theta2**2)  # positive here is elbow up, negative is elbow down
    theta2 = math.atan2(sin_theta2, cos_theta2) - math.pi

    beta = math.atan2(-height_star, radius_star)

    alpha = math.atan2(L3 * sin_theta2, L2 + L3 * -cos_theta2)

    theta1 = -math.pi / 2 + alpha - beta

    theta3 = -state.ee_pitch - (theta1 + theta2 + math.pi / 2)

    theta0 = state.heading

    return theta0, theta1, theta2, theta3


def reachable(state: RobotState, joint_limits: Sequence[Tuple[float, float]]) -> bool:
    if not all(math.isfinite(value) for value in (state.heading, state.radius, state.height, state.ee_pitch)):
        return False

    joint_angles = inverse_kinematics(state)
    if not joint_angles or len(joint_limits) != len(joint_angles):
        return False
    return all(  # check joint angles are finite and within limits
        math.isfinite(angle) and lower <= angle <= upper for angle, (lower, upper) in zip(joint_angles, joint_limits)
    )


def forward_kinematics(theta0, theta1, theta2, theta3):
    """Not true forward kinematics (pose calc)
    Instead computing the robot state as expected by the model"""
    a2 = theta1 + math.pi / 2
    a3 = theta1 + theta2 + math.pi / 2
    ee_pitch = -(theta1 + theta2 + theta3 + math.pi / 2)

    # wrist point in the arm's vertical plane
    wrist_radius = L2 * math.cos(a2) + L3 * math.cos(a3)
    wrist_height = L2 * math.sin(a2) + L3 * math.sin(a3)

    # undo the wrist offsets your IK applies, to get the tool tip
    radius = wrist_radius - L42 * math.sin(ee_pitch) + L41 * math.cos(ee_pitch)
    height = wrist_height - L42 * math.cos(ee_pitch) - L41 * math.sin(ee_pitch) + L1

    return theta0, radius, height, ee_pitch
