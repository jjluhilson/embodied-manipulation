import math
from typing import Optional

import kinematics.kinematics as kinematics
from kinematics.kinematics import CartesianTarget, RobotState, RobotStateDelta


class RobotStateTracker:
    def __init__(self):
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
            if kinematics.reachable(state):
                self.robot_state = state

        elif not state and not goal and state_delta:
            new_state = self.robot_state + state_delta

            if kinematics.reachable(new_state):
                self.robot_state = new_state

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

            if kinematics.reachable(new_state):
                self.robot_state = new_state

        else:
            raise Exception("Provide only one kwarg")
