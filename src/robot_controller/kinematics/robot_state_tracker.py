import math
from typing import Optional

import kinematics.kinematics as kinematics
from kinematics.kinematics import CartesianTarget, RobotState, RobotStateDelta


class RobotStateTracker:
    def __init__(self):
        self.robot_state = RobotState(heading=0.0, radius=0.18, height=0.08, ee_pitch=0.0, pump=False, solenoid=False)

        self.latest_robot_state_delta = RobotStateDelta()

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
                self.latest_robot_state_delta = (
                    RobotStateDelta()
                )  # reset robot state delta when directly setting robot state
                # TODO: if controlling by reading physical joint angles will need to compute deltas here
            else:
                self.latest_robot_state_delta = RobotStateDelta()

        elif not state and not goal and state_delta:
            new_state = self.robot_state + state_delta

            if kinematics.reachable(new_state):
                self.robot_state = new_state
                self.latest_robot_state_delta = state_delta  # TODO: make sure this uses computed angular heading value
            else:
                self.latest_robot_state_delta = RobotStateDelta()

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
                # TODO: robot state delta needed for pad teleop
                # will require handling of large jumps - move some logic from the executor
            else:
                self.latest_robot_state_delta = RobotStateDelta()
        else:
            raise Exception("Provide only one kwarg")
