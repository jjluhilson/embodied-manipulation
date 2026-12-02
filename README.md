# Henry — Learning Robot Control

Henry is a custom four-axis robot arm with a pneumatic suction gripper. This project brings together its control software, a MuJoCo simulation and a demonstration-recording pipeline to train models for robot manipulation.

The arm began as a laser-pointing robot and developed into a pick-and-place platform. The current Henry is the second iteration with a pneumatic gripper.

**Stack:** Python · ROS 1 (Noetic) · MuJoCo · Hugging Face LeRobot · Raspberry Pi · Docker

## Demos

| Stage | Media |
| --- | --- |
| Laser-pointing robot | *GIF placeholder* |
| Early pick-and-place prototype | *GIF placeholder* |
| Henry — USB drawing tablet teleoperation | *GIF placeholder* |
| MuJoCo — keyboard teleoperation, recording and replay | *GIF placeholder* |

## Implementation

- **Teleoperation:** The physical arm uses a USB drawing tablet. I reverse-engineered its USB HID data to decode pen position, pressure and buttons in [`publish_pad_data.py`](src/robot_controller/scripts/publish_pad_data.py). [`keyboard_mapper.py`](src/robot_controller/scripts/keyboard_mapper.py) provides keyboard teleoperation for the simulation.
- **Robot control:** [`src/robot_controller/`](src/robot_controller/) contains the ROS nodes, forward and inverse kinematics, URDF and arm meshes. Manual inputs become joint commands; a Raspberry Pi drives the servos, vacuum pump and solenoid valve through `pigpio`.
- **Simulation:** [`src/robot_sim/`](src/robot_sim/) models a cube-to-plate pick-and-place task, with workspace and wrist cameras and randomised starting poses. A TCP bridge connects ROS commands to MuJoCo. Suction is approximated by a contact-triggered weld constraint.
- **Demonstrations and replay:** [`mujoco_render.py`](src/robot_sim/mujoco_render.py) records both camera views, robot state and actions at 25 Hz in LeRobot format, saving successful episodes. [`mujoco_playback.py`](src/robot_sim/mujoco_playback.py) restores each starting scene and replays the actions alongside the recorded views.
- **Development:** [`docker/`](docker/) and the [`Makefile`](Makefile) define the laptop and Raspberry Pi environments; [`src/laptop_main/`](src/laptop_main/) provides RViz visualisation.

## Model training

The `main` branch contains simulation, demonstration recording and replay. Training an Action Chunking Transformer (ACT) is in progress on `train_act`. Planned experiments include a diffusion policy and fine-tuning a vision-language-action (VLA) model such as π0.5.

> ACT implementation details and results to be added once `train_act` is merged.
