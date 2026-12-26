import math
from dataclasses import replace
from typing import Optional, Sequence, Tuple

import kinematics.kinematics as kinematics
from kinematics.kinematics import CartesianTarget, RobotState, RobotStateDelta


class RobotStateTracker:
    def __init__(self, joint_limits: Sequence[Tuple[float, float]]):
        self.joint_limits = joint_limits
        self.robot_state = RobotState()

    @property
    def joint_angles(self):
        return kinematics.inverse_kinematics(self.robot_state)

    def update_state(
        self,
        *,
        state: Optional[RobotState] = None,
        state_delta: Optional[RobotStateDelta] = None,
        goal: Optional[CartesianTarget] = None,
    ):
        if not state_delta and not goal and state:
            new_state = state

        elif not state and not goal and state_delta:
            new_state = self.robot_state + state_delta

        elif not state and not state_delta and goal:
            heading = math.atan2(goal.y, goal.x)
            radius = math.sqrt(goal.x**2, goal.y**2)
            height = goal.z
            new_state = RobotState(
                heading=heading,
                radius=radius,
                height=height,
                ee_pitch=goal.ee_pitch,
                pump=goal.pump,
                solenoid=goal.solenoid,
            )

        else:
            raise Exception("Provide only one kwarg")

        if kinematics.reachable(new_state, self.joint_limits):
            self.robot_state = new_state
        else:
            # Reject arm motion, but always apply the requested gripper commands.
            self.robot_state = replace(self.robot_state, pump=new_state.pump, solenoid=new_state.solenoid)
