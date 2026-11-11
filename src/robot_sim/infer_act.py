"""Run a trained LeRobot ACT policy in the same simulation as mujoco_render.py.

Run in the MuJoCo/LeRobot environment:
    python src/robot_sim/infer_act.py
    python src/robot_sim/infer_act.py --episode-index 0 --n-action-steps 5
    python src/robot_sim/infer_act.py --checkpoint jjluhilson/act_henry_initial

Observations/actions run at the recorded 25 FPS; control/physics runs at 50 Hz.
An action's first four values are deltas OVER ONE RECORDED FRAME, so they are
divided across the two control ticks. Pump/solenoid are absolute binary states.
The two control substeps run consecutively; wall-clock pacing uses the COMPLETE
40 ms frame budget, including rendering and inference. If computation exceeds
that budget, the simulation slows down without skipping actions or accumulating
catch-up frames. Training optimizer steps do not set the deployment frequency.

Use q to quit or r to end the current episode and reset. --episode-index restores
the recorded initial setup but the policy always observes fresh simulation images.
"""

import argparse
import math
import os
import time
from pathlib import Path

import cv2
import kinematics.kinematics as kinematics
import mujoco
import numpy as np
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from mujoco_env import MujocoEnv

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = SCRIPT_DIR / "outputs/train/act_112_episodes_settling/checkpoints/last/pretrained_model"
CAMERAS = {
    "observation.workspace_image": "workspace",
    "observation.end_effector_image": "ee_camera",
}
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4")
WINDOW_NAME = "ACT inference: workspace | end effector (q quit, r reset)"


class FrameClock:
    """Sleep only for the remainder of a complete observation/action frame."""

    def __init__(self, dt: float):
        self.dt = dt
        self.deadline = time.perf_counter() + dt
        self.overruns = 0

    def wait(self):
        now = time.perf_counter()
        sleep_seconds = 0.0
        if now < self.deadline:
            time.sleep(self.deadline - now)
            sleep_seconds = time.perf_counter() - now
        elif now > self.deadline:
            self.overruns += 1
        # Rebase after overruns instead of trying to repay missed wall-clock time.
        self.deadline = max(self.deadline, time.perf_counter()) + self.dt
        return sleep_seconds


def control_ticks_per_action(fps: float, control_dt: float) -> int:
    ticks = round(1.0 / (fps * control_dt))
    if ticks < 1 or not math.isclose(ticks * control_dt, 1.0 / fps, abs_tol=1e-9):
        raise ValueError("The recorded frame interval must be an integer multiple of the control interval")
    return ticks


def action_to_control_delta(action: np.ndarray, control_ticks: int) -> kinematics.RobotStateDelta:
    """Distribute motion deltas over a frame; threshold absolute pump/solenoid states."""
    action = np.asarray(action)
    if action.shape != (6,) or not np.isfinite(action).all():
        raise ValueError(f"Expected six finite action values, got {action}")
    return kinematics.RobotStateDelta(
        heading=float(action[0]) / control_ticks,
        radius=float(action[1]) / control_ticks,
        height=float(action[2]) / control_ticks,
        ee_pitch=float(action[3]) / control_ticks,
        pump=bool(action[4] >= 0.5),
        solenoid=bool(action[5] >= 0.5),
    )


def observe(env: MujocoEnv, renderer: mujoco.Renderer, joint_addresses: list[int]):
    """Match the recorder: measured arm pose, commanded gripper states, raw RGB."""
    joint_angles = env.data.qpos[joint_addresses]
    heading, radius, height, pitch = kinematics.forward_kinematics(*joint_angles)
    commanded = env.commanded_robot_state
    state = np.array([heading, radius, height, pitch, commanded.pump, commanded.solenoid], dtype=np.float32)
    observation = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
    images = []
    for key, camera in CAMERAS.items():
        renderer.update_scene(env.data, camera=camera)
        rgb = renderer.render().copy()
        # Batch explicitly: LeRobot's batch processor does not recognize our custom
        # camera names as observation.images.*. The saved processor normalizes them.
        observation[key] = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        images.append(rgb)
    return observation, images


def reset_scene(env: MujocoEnv, initial_frame: dict | None):
    if initial_frame is None:
        env.reset_scene()
    else:
        state = initial_frame["observation.state"].cpu().numpy()
        env.release_cube()
        env.set_arm_state(
            kinematics.RobotState(
                heading=float(state[0]),
                radius=float(state[1]),
                height=float(state[2]),
                ee_pitch=float(state[3]),
                pump=bool(state[4] >= 0.5),
                solenoid=bool(state[5] >= 0.5),
            )
        )
        env.set_cube_position(initial_frame["cube_position"].cpu().numpy())
        env.set_plate_position(initial_frame["plate_position"].cpu().numpy())


def main(*, configure_parser=None, config_class=ACTConfig, policy_class=ACTPolicy):
    # Standard execution uses the default ACT classes. infer_act_history.py passes
    # the history classes explicitly while reusing this simulation/control loop.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Local pretrained_model directory or HF repo"
    )
    parser.add_argument("--revision", default=None, help="Hugging Face model revision, if using a repo")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--n-action-steps", type=int, default=None, help="Override the checkpoint's inference horizon")
    parser.add_argument(
        "--fps", type=float, default=MujocoEnv.RENDER_HZ, help="Must match the recording FPS (default: 25)"
    )
    parser.add_argument("--episode-seconds", type=float, default=20.0, help="Timeout in simulation seconds")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes; 0 runs until q or Ctrl+C")
    parser.add_argument(
        "--episode-index", type=int, default=None, help="Start from this recorded episode's initial setup"
    )
    parser.add_argument("--dataset-root", type=Path, default=SCRIPT_DIR / "demo_data")
    parser.add_argument("--repo-id", default="jjluhilson/henry_pnp_repo", help="Dataset identifier for --episode-index")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--headless", action="store_true", help="Render camera inputs without opening an OpenCV window")
    parser.add_argument(
        "--no-real-time", action="store_true", help="Skip wall-clock pacing; keep simulation timing intact"
    )
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()
    if not args.headless:
        # Qt's X11 shared-memory transport crosses a container boundary here.
        # Set this before the first HighGUI call initializes QApplication.
        os.environ.setdefault("QT_XCB_NO_MITSHM", "1")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive and finite")
    if not math.isfinite(args.episode_seconds) or args.episode_seconds <= 0 or args.episodes < 0:
        parser.error("--episode-seconds must be positive and finite; --episodes must be non-negative")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_dir():
        if checkpoint.is_absolute() or args.checkpoint.startswith("."):
            parser.error(f"Checkpoint directory does not exist: {checkpoint}")
        from huggingface_hub import snapshot_download

        checkpoint = Path(snapshot_download(args.checkpoint, revision=args.revision))

    # The selected config class loads the saved policy settings; history settings
    # such as observation count/FPS come from the checkpoint, not a new CLI override.
    config = config_class.from_pretrained(checkpoint)
    config.device = device
    # The checkpoint supplies all backbone weights; no ImageNet download is needed.
    config.pretrained_backbone_weights = None
    if args.n_action_steps is not None:
        if not 1 <= args.n_action_steps <= config.chunk_size:
            parser.error("--n-action-steps must be between 1 and the checkpoint's chunk size")
        config.n_action_steps = args.n_action_steps
    if config.temporal_ensemble_coeff is not None and config.n_action_steps != 1:
        parser.error("Temporal ensembling requires --n-action-steps 1")
    if set(config.input_features) != {*CAMERAS, "observation.state"}:
        parser.error("Checkpoint must use the recorder's two camera keys and observation.state")
    if tuple(config.input_features["observation.state"].shape) != (6,) or tuple(
        config.output_features["action"].shape
    ) != (6,):
        parser.error("Checkpoint must have a six-value robot state and six-value action")
    image_shapes = {tuple(config.input_features[key].shape) for key in CAMERAS}
    if len(image_shapes) != 1 or next(iter(image_shapes))[0] != 3:
        parser.error("Both camera inputs must have matching RGB image shapes")
    _, height, width = next(iter(image_shapes))

    # Inference constructs the class supplied by the entry point directly. Training
    # instead asks LeRobot's factory to discover the policy from the config's registry name.
    policy = policy_class.from_pretrained(checkpoint, config=config, strict=True).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}, "normalizer_processor": {"device": device}},
        postprocessor_overrides={"unnormalizer_processor": {"device": device}, "device_processor": {"device": "cpu"}},
    )

    initial_frame = None
    if args.episode_index is not None:
        from lerobot.datasets import LeRobotDataset

        dataset = LeRobotDataset(args.repo_id, root=args.dataset_root.expanduser().resolve())
        if not 0 <= args.episode_index < dataset.meta.total_episodes:
            parser.error("--episode-index is outside the dataset")
        if not math.isclose(dataset.fps, args.fps):
            parser.error(f"Dataset was recorded at {dataset.fps} FPS; use --fps {dataset.fps}")
        start_index = int(dataset.meta.episodes[args.episode_index]["dataset_from_index"])
        initial_frame = dataset[start_index]

    MujocoEnv.MODEL_PATH = str(SCRIPT_DIR / "scene/scene.xml")
    env = MujocoEnv(listen_to_ros=False)
    ticks_per_action = control_ticks_per_action(args.fps, env.control_dt)
    if not math.isclose(env.steps_per_control * env.model.opt.timestep, env.control_dt, abs_tol=1e-9):
        parser.error("Physics timestep must divide the control interval exactly")
    joint_addresses = [int(env.model.joint(name).qposadr[0]) for name in JOINT_NAMES]
    print(
        f"ACT: {args.fps:g} observations/actions per simulation second, {env.CONTROL_HZ} control ticks/s, "
        f"{ticks_per_action} ticks/action; predict {config.chunk_size}, execute {config.n_action_steps} actions/chunk."
    )

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    window_created = False
    try:
        with torch.inference_mode():
            episode = 0
            while args.episodes == 0 or episode < args.episodes:
                reset_scene(env, initial_frame)
                # History policy overrides reset() to clear its observation buffer too.
                policy.reset()
                preprocessor.reset()
                postprocessor.reset()
                if episode == 0:
                    # Warm up rendering/GPU kernels before starting the episode clock.
                    observation, _ = observe(env, renderer, joint_addresses)
                    postprocessor(policy.select_action(preprocessor(observation)))
                    policy.reset()
                    preprocessor.reset()
                    postprocessor.reset()

                start_sim = env.data.time
                start_wall = time.perf_counter()
                clock = FrameClock(1.0 / args.fps)
                window_start_wall = start_wall
                window_start_sim = start_sim
                window_frames = 0
                window_overruns = 0
                window_seconds = dict.fromkeys(("observation", "action", "physics", "display", "sleep"), 0.0)
                outcome = "timeout"
                while env.data.time - start_sim < args.episode_seconds - 1e-9:
                    observation_start = time.perf_counter()
                    observation, images = observe(env, renderer, joint_addresses)
                    window_seconds["observation"] += time.perf_counter() - observation_start
                    inference_start = time.perf_counter()
                    # Both policies receive one normalized current observation here.
                    # ACTHistoryPolicy.select_action() buffers/stacks previous frames
                    # before delegating to ACT's action queue; standard ACT uses this frame.
                    action = postprocessor(policy.select_action(preprocessor(observation)))
                    action = action.squeeze(0).detach().cpu().numpy()
                    delta = action_to_control_delta(action, ticks_per_action)
                    window_seconds["action"] += time.perf_counter() - inference_start

                    if not args.headless:
                        display_start = time.perf_counter()
                        display = cv2.hconcat([cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in images])
                        if not window_created:
                            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
                            cv2.resizeWindow(WINDOW_NAME, display.shape[1], display.shape[0])
                        cv2.imshow(WINDOW_NAME, display)
                        if not window_created:
                            # Let Qt/WSLg map the window before requesting its
                            # position. This startup wait runs only once.
                            cv2.waitKey(50)
                            cv2.moveWindow(WINDOW_NAME, 900, 450)
                            cv2.waitKey(1)
                            window_created = True
                        window_seconds["display"] += time.perf_counter() - display_start
                    reset_requested = False
                    for _ in range(ticks_per_action):
                        physics_start = time.perf_counter()
                        env.robot_state_tracker.update_state(state_delta=delta)
                        env.step_env()
                        window_seconds["physics"] += time.perf_counter() - physics_start
                        if not args.headless:
                            display_start = time.perf_counter()
                            key = cv2.waitKey(1) & 0xFF
                            window_seconds["display"] += time.perf_counter() - display_start
                            if key == ord("q"):
                                return
                            if key == ord("r"):
                                reset_requested = True
                                break
                    window_frames += 1
                    if reset_requested:
                        outcome = "manual reset"
                        break
                    physics_start = time.perf_counter()
                    success = env.cube_rested_on_plate
                    window_seconds["physics"] += time.perf_counter() - physics_start
                    if success:
                        outcome = "cube rested on plate"
                        break
                    if not args.no_real_time:
                        window_seconds["sleep"] += clock.wait()
                    if window_frames >= max(1, round(args.fps)):
                        now = time.perf_counter()
                        wall_elapsed = now - start_wall
                        sim_elapsed = env.data.time - start_sim
                        recent_speed = (env.data.time - window_start_sim) / (now - window_start_wall)
                        timings = ", ".join(
                            f"{name} {1000 * seconds / window_frames:.1f}" for name, seconds in window_seconds.items()
                        )
                        overrun_text = (
                            "pacing disabled"
                            if args.no_real_time
                            else f"over-budget frames {clock.overruns - window_overruns}/{window_frames}"
                        )
                        print(
                            f"Episode {episode}: sim {sim_elapsed:.2f}s, wall {wall_elapsed:.2f}s, "
                            f"recent speed {recent_speed:.2f}x (overall {sim_elapsed / wall_elapsed:.2f}x); "
                            f"recent mean ms/frame: {timings}; {overrun_text}",
                            flush=True,
                        )
                        window_start_wall = now
                        window_start_sim = env.data.time
                        window_frames = 0
                        window_overruns = clock.overruns
                        window_seconds = dict.fromkeys(window_seconds, 0.0)

                print(f"Episode {episode}: {outcome} after {env.data.time - start_sim:.2f}s simulated")
                if outcome != "manual reset":
                    episode += 1
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if not args.headless:
                cv2.destroyAllWindows()
                # Process Qt/X11 window destruction before releasing MuJoCo's
                # graphics context, including on timeout or early return.
                cv2.waitKey(1)
        finally:
            renderer.close()


if __name__ == "__main__":
    main()
