"""Load a LeRobot Pi0.5 checkpoint for the existing Flash-Aloha rollout scheduler."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import numpy as np

from contracts.action_rate_contract import resolve_rate
from contracts.standard_image_processing import lerobot_pi05_native_chw
from hardware.arm_factory import hardware_robot_contract
from inference.policy_chunks import validate_overlap_budget
from inference.policy_transport import TimingStats


def discover_local_raw_episodes(directory, fps):
    """Find retained PiperX raw streams; Episode validates their exact frame references."""
    root = Path(directory).expanduser()
    paths = [root] if (root / "control.zarr").is_dir() else sorted(
        control.parent for control in root.rglob("control.zarr") if control.is_dir()
    )
    accepted = []
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("complete") is not True or manifest.get("retained") is False or manifest.get("alignable") is not True:
            continue
        if manifest.get("robot_type") != "piperx" and not any(
            arm.get("model") == "PiperX"
            for arm in manifest.get("metadata", {}).get("robot_contract", {}).get("arms", {}).values()
        ):
            continue
        resolve_rate(manifest, fps, context=str(path))
        accepted.append(str(path))
    if not accepted:
        raise FileNotFoundError(f"No complete PiperX raw recordings found in {root}")
    return accepted


class LocalPi05Runtime:
    def __init__(self, args, *, policy=None, preprocessor=None, postprocessor=None):
        import torch

        self.args = args
        self.client = self  # AsyncOpenPIQueryWorker passes this through to query().
        checkpoint = Path(args.local_checkpoint).expanduser().resolve()
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"LeRobot checkpoint directory not found: {checkpoint}")
        saved = json.loads((checkpoint / "config.json").read_text())
        if saved.get("type") != "pi05" or saved.get("rtc_training_max_delay") != 0:
            raise ValueError("Local rollout needs a Pi0.5 checkpoint without trained RTC")
        if args.rtc:
            raise ValueError("This checkpoint has no trained RTC; run with --no-rtc")
        if saved.get("use_relative_actions") or saved.get("use_visual_memory") or saved.get("use_proprioceptive_memory"):
            raise ValueError("Local PiperX rollout supports absolute, single-observation Pi0.5 only")
        if args.masking_strategy != "end_effector" or not args.masking_config:
            raise ValueError("The masked PiperX checkpoint requires --masking-strategy end_effector and its tuned --masking-config")
        if args.checkpoint_fps is None or float(args.checkpoint_fps) != float(args.fps):
            raise ValueError(
                f"Declare the checkpoint's training action rate with --checkpoint-fps {args.fps}; "
                "this flag does not change the rollout rate"
            )
        robot = args._yaml_task.as_dict()["robot"]
        if (robot.get("type") != "piperx" or set(robot.get("arms", {})) != {"left"}
                or robot["arms"]["left"].get("model") != "PiperX"):
            raise ValueError("Local PiperX Pi0.5 rollout requires one left PiperX arm")
        expected_inputs = {
            "observation.state": [7],
            "observation.velocity": [7],
            **{f"observation.images.{name}": [3, 480, 640] for name in args._yaml_task.as_dict()["cameras"]["names"]},
        }
        inputs = {key: value.get("shape") for key, value in saved.get("input_features", {}).items()}
        if inputs != expected_inputs or saved.get("output_features", {}).get("action", {}).get("shape") != [7]:
            raise ValueError("Checkpoint state, velocity, cameras, or action shape differs from the PiperX task")
        if tuple(saved.get("image_resolution", ())) != (224, 224):
            raise ValueError("Checkpoint's model-owned image resolution is not 224x224")
        self.horizon = saved["chunk_size"]
        if saved.get("n_action_steps") != self.horizon:
            raise ValueError("Checkpoint action steps differ from its prediction horizon")
        args._yaml_task = args._yaml_task.with_chunk_size(self.horizon)
        self.task = args._yaml_task.legacy()
        self.cameras = list(self.task["camera_names"])
        self.action_dim = 7
        # LeRobot does not store this checkpoint's robot contract or action rate.
        # The selected task and explicit --checkpoint-fps assertion provide them.
        self.hardware_metadata = {
            "robot_contract": hardware_robot_contract(robot),
            "control_freq": float(args.checkpoint_fps),
            "action_command_style": "absolute",
            "action_dim": self.action_dim,
        }
        if args.first_chunk_size != args.query_frequency or args.query_frequency + args.async_prefetch_steps > self.horizon:
            raise ValueError("Execution chunk plus overlap must fit the checkpoint horizon")
        if args.async_inference:
            validate_overlap_budget(args.fps, args.async_prefetch_steps, args.max_inference_delay_ms)
        self.timing = TimingStats(enabled=args.timing, interval=args.timing_interval)

        if policy is None:
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy

            config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
            if config.type != "pi05":
                raise ValueError("Checkpoint did not load as Pi0.5")
            config.device = args.device
            if str(config.device).startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable in this Python environment")
            policy = PI05Policy.from_pretrained(checkpoint, config=config, local_files_only=True)
            preprocessor, postprocessor = make_pre_post_processors(
                config, pretrained_path=str(checkpoint),
                preprocessor_overrides={"device_processor": {"device": args.device}},
            )
        self.policy = policy.eval()
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self._model_lock = threading.Lock()

    def reset(self):
        with self._model_lock:
            for item in (self.policy, self.preprocessor, self.postprocessor):
                if hasattr(item, "reset"):
                    item.reset()

    def policy_inputs(self, observation, images):
        velocity = np.asarray(observation.qvel, dtype=np.float32)
        if velocity.shape != (7,) or not np.isfinite(velocity).all():
            raise ValueError("Captured PiperX velocity must be a finite 7D vector")
        return {**images, "observation.velocity": velocity}

    def rtc_metadata(self, prefix=None):
        return {}

    def query(self, _client, images, qpos, prompt, *, query_index, rtc_metadata):
        import torch

        started = time.perf_counter()
        position = np.asarray(qpos, dtype=np.float32)
        velocity = np.asarray(images["observation.velocity"], dtype=np.float32)
        if position.shape != (7,) or velocity.shape != (7,) or not np.isfinite(position).all() or not np.isfinite(velocity).all():
            raise ValueError("Captured PiperX state/velocity must be finite 7D vectors")
        if rtc_metadata:
            raise ValueError("Trained RTC metadata is unsupported by this checkpoint")
        batch = {
            "observation.state": torch.from_numpy(position.copy()).unsqueeze(0),
            "observation.velocity": torch.from_numpy(velocity.copy()).unsqueeze(0),
            "task": [prompt],
            "robot_type": "piperx",
        }
        for name in self.cameras:
            frame = np.asarray(images[name])
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError(f"{name} must be a native 480x640 BGR uint8 frame")
            batch[f"observation.images.{name}"] = torch.from_numpy(lerobot_pi05_native_chw(frame)).unsqueeze(0)
        with self._model_lock, torch.inference_mode():
            prepared = self.preprocessor(batch)
            predicted = self.policy.predict_action_chunk(prepared)
            actions = self.postprocessor(predicted)
        if not isinstance(actions, torch.Tensor) or tuple(actions.shape) != (1, self.horizon, 7) or not torch.isfinite(actions).all():
            raise ValueError("Pi0.5 postprocessor did not return a finite 50x7 action chunk")
        result = actions.detach().to(device="cpu", dtype=torch.float32).numpy()
        timing = {"query_total": time.perf_counter() - started}
        return result, timing, tuple(result.shape)
