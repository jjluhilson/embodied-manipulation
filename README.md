# Henry — Learning Robot Control

Henry is a custom four-axis robot arm with a pneumatic suction gripper. This project brings together its control software, a MuJoCo simulation and a demonstration-recording pipeline to train models for robot manipulation.

**Stack:** Python · ROS 1 (Noetic) · MuJoCo · Hugging Face LeRobot · Raspberry Pi · Docker

## MuJoCo demos

Recorded teleoperation (top) and replayed actions (bottom), each shown from the workspace and wrist cameras.

![Recorded teleoperation and action replay in MuJoCo](docs/media/mujoco-playback.gif)

## Hardware progression

The current arm is much more mechanically stable than the first pneumatic build. An earlier laser-pointing version mapped the drawing tablet's pen position to a virtual grid on a wall.

| Early pick-and-place arm | Henry — USB drawing tablet teleoperation |
| --- | --- |
| ![Early pneumatic arm picking up and lifting a container](docs/media/early-arm.gif) | ![Henry picking up, lifting and lowering an object](docs/media/current-arm.gif) |

<details>
<summary>Current hardware</summary>

<img src="docs/media/henry.jpg" alt="Henry's current arm and pneumatic suction gripper" width="360">

</details>

## Implementation

- **Teleoperation:** The physical arm uses a USB drawing tablet. I reverse-engineered its USB HID data to decode pen position, pressure and buttons in [`publish_pad_data.py`](src/robot_controller/scripts/publish_pad_data.py). [`keyboard_mapper.py`](src/robot_controller/scripts/keyboard_mapper.py) provides keyboard teleoperation for the simulation.
- **Robot control:** [`src/robot_controller/`](src/robot_controller/) contains the ROS nodes, forward and inverse kinematics, URDF and arm meshes. Manual inputs become joint commands; a Raspberry Pi drives the servos, vacuum pump and solenoid valve through `pigpio`.
- **Simulation:** [`src/robot_sim/`](src/robot_sim/) models a cube-to-plate pick-and-place task, with workspace and wrist cameras and randomised starting poses. A TCP bridge connects ROS commands to MuJoCo. Suction is approximated by a contact-triggered weld constraint.
- **Demonstrations and replay:** [`mujoco_render.py`](src/robot_sim/mujoco_render.py) records both camera views, robot state and actions at 25 Hz in LeRobot format, saving successful episodes. [`mujoco_playback.py`](src/robot_sim/mujoco_playback.py) restores each starting scene and replays the actions alongside the recorded views.
- **Development:** [`docker/`](docker/) contains the Dockerfiles, Compose configuration and shell scripts for the laptop and Raspberry Pi environments; [`src/laptop_main/`](src/laptop_main/) provides RViz visualisation.

## Development environments

Use the shell scripts from the repository root (requires Docker Compose 2.30 or newer):

| Action | Laptop | Raspberry Pi |
| --- | --- | --- |
| Build image | `./docker/build-laptop.sh` | `./docker/build-pi.sh` |
| Start container | `./docker/start-laptop.sh` | `./docker/start-pi.sh` |
| Stop and remove container | `./docker/kill-laptop.sh` | `./docker/kill-pi.sh` |

Run the build script before the first start. After rebuilding, run the start script again to use the updated image.

## Model training

The `main` branch contains simulation, demonstration recording and replay. Training an Action Chunking Transformer (ACT) is in progress on `train_act`. Planned experiments include a diffusion policy and fine-tuning a vision-language-action (VLA) model such as π0.5.

> ACT implementation details and results to be added once `train_act` is merged.

## Where it started

Before university, I built an arm from popsicle sticks, controlling each joint individually through a button matrix without inverse kinematics.

![The original popsicle-stick arm, with each joint controlled through a button matrix](docs/media/popsicle-arm.gif)
