import math
from typing import Optional, Tuple

L1 = 0.1205
L2 = 0.14
L3 = 0.124
L41 = 0.02733
L42 = 0.02525
L4 = math.sqrt(L41**2 + L42**2)


def robot_state_to_joint_angles(
    heading: float, radius: float, height: float, ee_pitch: float
) -> Optional[Tuple[float, float, float, float]]:
    x, y, z, ee_pitch = robot_state_to_ee_pose(heading, radius, height, ee_pitch)
    return inverse_kinematics(x, y, z, ee_pitch)


def robot_state_to_ee_pose(
    heading: float, radius: float, height: float, ee_pitch: float
) -> Tuple[float, float, float, float]:
    x = radius * math.cos(heading)
    y = radius * math.sin(heading)
    z = height
    return x, y, z, ee_pitch


def inverse_kinematics(
    x: float, y: float, z: float, ee_pitch: float
) -> Optional[Tuple[float, float, float, float]]:  # 4 joint angles or None if out of work limits
    # Compute radius and height for arm linkage (not including end effector)
    radius_star = math.sqrt(x**2 + y**2) + L42 * math.sin(ee_pitch) - L41 * math.cos(ee_pitch)
    height_star = z - L1 + L42 * math.cos(ee_pitch) + L41 * math.sin(ee_pitch)

    cos_theta2 = -(radius_star**2 + height_star**2 - L2**2 - L3**2) / (2 * L2 * L3)

    if abs(cos_theta2) > 1:  # Target pose is unreachable
        return None

    sin_theta2 = math.sqrt(1 - cos_theta2**2)  # positive here is elbow up, negative is elbow down
    theta2 = math.atan2(sin_theta2, cos_theta2) - math.pi

    beta = math.atan2(-height_star, radius_star)

    alpha = math.atan2(L3 * sin_theta2, L2 + L3 * -cos_theta2)

    theta1 = -math.pi / 2 + alpha - beta

    theta3 = -ee_pitch - (theta1 + theta2 + math.pi / 2)

    theta0 = math.atan2(y, x)

    return theta0, theta1, theta2, theta3
