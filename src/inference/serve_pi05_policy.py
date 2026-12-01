"""Serve a LeRobot Pi0.5 checkpoint on the Flash Aloha OpenPI websocket.

The robot client letterboxes native frames with ``openpi_letterbox_224`` and
sends RGB uint8. This process checks that shape and does not resize. Chunk
blending, RTC crossfades, and temporal smoothing stay on the client. The
checkpoint was trained on LeRobot public joint degrees (Damiao directions are
+1, so degrees are ``np.degrees`` of motor radians). The wire state and actions
stay in the arm's radians unless ``--state-unit deg`` is set.

Checkpoint image features are ``d415`` then ``d405``. This rig publishes those
streams as ``video_overhead`` and ``video_left``. The advertised contract uses
the published names; the model batch still uses the checkpoint feature names.

This checkpoint has ``rtc_training_max_delay`` 0, so a client action prefix is
not fed into the model. The client still blends the returned chunk.
"""
from __future__ import annotations

if __package__ in (None, ""):
    import sys as _path_sys
    from pathlib import Path as _Path
    _path_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import asyncio
import logging
import socket
import time
import traceback
from typing import Any

import numpy as np
import torch

from contracts import standard_image_processing
from hardware.backends.rebot import REBOT_MODEL
from inference.serve_policy import _health_check, msgpack_unpackb, pack_array

import msgpack
import websockets
import websockets.asyncio.server as websocket_server
import websockets.frames


PI05_PROFILE = "openpi_letterbox_224"
DEFAULT_POLICY = "/home/thor/strenth/Policy2"
DEFAULT_PROMPT = "Pick up the blue box, then return the arm to the home position."
ACTION_DIM = 7
# Checkpoint feature name -> camera name published by the Flash Aloha camera servers.
PUBLISHED_CAMERAS = {"d415": "video_overhead", "d405": "video_left"}
REBOT_ROBOT_CONTRACT = {
    "robot_contract_version": 1,
    "arms": {"left": {"model": REBOT_MODEL}},
}


def pi05_image_contract(image_features: dict[str, Any]) -> dict[str, Any]:
    """Build the client letterbox contract from the checkpoint's visual features.

    ``image_features`` maps ``observation.images.<camera>`` to a CHW shape.
    """
    cameras = {}
    for key, feature in image_features.items():
        name = key.removeprefix("observation.images.")
        if name == key or not name:
            raise ValueError(f"Pi0.5 image feature {key!r} is not observation.images.<camera>")
        shape = [int(n) for n in feature["shape"]]
        if len(shape) != 3 or shape[0] != 3:
            raise ValueError(f"{key} must be CHW with 3 channels, got {shape}")
        cameras[name] = {
            "request_key": f"observation/images/{name}",
            "source_shape": [shape[1], shape[2], 3],
        }
    if not cameras:
        raise ValueError("Pi0.5 checkpoint has no image features")
    return standard_image_processing.openpi_image_contract(cameras, profile=PI05_PROFILE)


def publish_pi05_contract(image_features: dict[str, Any], aliases: dict[str, str] | None = None):
    """Advertised client contract, plus checkpoint feature names in that same order.

    ``aliases`` renames checkpoint cameras to the names the camera servers publish.
    Shapes and order are unchanged, so the letterbox fingerprint still matches.
    """
    aliases = PUBLISHED_CAMERAS if aliases is None else aliases
    model = pi05_image_contract(image_features)
    cameras = {}
    features = []
    for feature_name, camera in model["cameras"].items():
        if feature_name not in aliases:
            raise KeyError(f"No published camera for Pi0.5 feature {feature_name!r}")
        published = aliases[feature_name]
        if published in cameras:
            raise ValueError(f"Published camera {published!r} is used more than once")
        cameras[published] = {
            "request_key": f"observation/images/{published}",
            "source_shape": list(camera["source_shape"]),
        }
        features.append(feature_name)
    contract = standard_image_processing.openpi_image_contract(cameras, profile=PI05_PROFILE)
    return contract, features


def wire_state_to_degrees(qpos, unit: str) -> np.ndarray:
    value = np.asarray(qpos, dtype=np.float32).reshape(-1)
    if value.shape != (ACTION_DIM,) or not np.isfinite(value).all():
        raise ValueError(f"observation/state must be {ACTION_DIM} finite numbers, got {value.shape}")
    if unit == "rad":
        return np.degrees(value).astype(np.float32)
    if unit == "deg":
        return value
    raise ValueError(f"state unit must be rad or deg, got {unit!r}")


def degrees_to_wire(actions, unit: str) -> np.ndarray:
    value = np.asarray(actions, dtype=np.float32)
    if unit == "rad":
        return np.radians(value).astype(np.float32)
    if unit == "deg":
        return value
    raise ValueError(f"state unit must be rad or deg, got {unit!r}")


def require_letterboxed_images(obs: dict[str, Any], contract: dict[str, Any]) -> list[np.ndarray]:
    """Return contract-order RGB uint8 frames. Reject any other shape instead of resizing."""
    fingerprint = obs.get("client/image_preprocessing_sha256")
    if isinstance(fingerprint, bytes):
        fingerprint = fingerprint.decode("utf-8")
    expected = contract["fingerprint"]["sha256"]
    if fingerprint != expected:
        raise ValueError("Request image fingerprint does not match the Pi0.5 letterbox contract")
    shape = tuple(contract["model_image_shape"])
    frames = []
    for name, camera in contract["cameras"].items():
        key = camera["request_key"]
        if key not in obs:
            raise KeyError(f"Pi0.5 request missing letterboxed image {key!r} for {name}")
        frame = np.asarray(obs[key])
        if frame.dtype != np.uint8 or tuple(frame.shape) != shape:
            raise ValueError(
                f"{name}: expected uint8 {list(shape)} RGB, got {frame.dtype} {list(frame.shape)}. "
                "The server does not resize."
            )
        frames.append(frame)
    return frames


def _prompt(obs: dict[str, Any], default: str) -> str:
    prompt = obs.get("prompt", default)
    if isinstance(prompt, bytes):
        prompt = prompt.decode("utf-8")
    prompt = str(prompt).strip()
    if not prompt:
        raise ValueError("Pi0.5 request needs a prompt")
    return prompt


class Pi05PolicyServer:
    def __init__(self, *, policy, preprocessor, postprocessor, contract, model_features,
                 host, port, device, state_unit, control_freq, prompt):
        if len(list(model_features)) != len(contract["cameras"]):
            raise ValueError("Pi0.5 model features must match the advertised cameras")
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.contract = contract
        self.model_features = list(model_features)
        self.host = host
        self.port = port
        self.device = device
        self.state_unit = state_unit
        self.prompt = prompt
        self.chunk_size = int(policy.config.chunk_size)
        self.packer = msgpack.Packer(default=pack_array)
        self.metadata = self._metadata(control_freq)

    def _metadata(self, control_freq: float) -> dict[str, Any]:
        cameras = list(self.contract["cameras"])
        return {
            "model_family": "openpi",
            "request_schema": "openpi",
            "policy_class": "pi05",
            "action_command_style": "absolute",
            "image_preprocessing": self.contract,
            "prediction_horizon": self.chunk_size,
            "action_horizon": self.chunk_size,
            "chunk_size": self.chunk_size,
            "control_freq": float(control_freq),
            "state_dim": ACTION_DIM,
            "action_dim": ACTION_DIM,
            "robot_action_dim": ACTION_DIM,
            "model_action_dim": ACTION_DIM,
            "camera_names": cameras,
            "base_camera_names": cameras,
            "state_unit": self.state_unit,
            "rtc_modes": [],
            "task_name": "rebot_b601",
            "robot_contract": REBOT_ROBOT_CONTRACT,
        }

    def serve_forever(self) -> None:
        logging.info("Serving Pi0.5 on %s:%s (%s)", self.host, self.port, socket.gethostname())
        asyncio.run(self._run())

    async def _run(self) -> None:
        async with websocket_server.serve(
            self._handler, self.host, self.port, compression=None, max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: websocket_server.ServerConnection) -> None:
        logging.info("Connection from %s opened", websocket.remote_address)
        await websocket.send(self.packer.pack(self.metadata))
        while True:
            try:
                started = time.monotonic()
                obs = msgpack_unpackb(await websocket.recv())
                response = self.infer(obs)
                response["server_timing"] = {"infer_ms": (time.monotonic() - started) * 1000.0}
                await websocket.send(self.packer.pack(response))
            except websockets.ConnectionClosed:
                logging.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    @torch.inference_mode()
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        frames = require_letterboxed_images(obs, self.contract)
        degrees = wire_state_to_degrees(obs.get("observation/state"), self.state_unit)
        batch = self._batch(frames, degrees, _prompt(obs, self.prompt))
        prepared = self.preprocessor(batch)
        predicted = self.policy.predict_action_chunk(prepared)
        actions = self.postprocessor(predicted)
        actions = actions.detach().to(device="cpu", dtype=torch.float32).numpy()
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        if actions.shape != (self.chunk_size, ACTION_DIM) or not np.isfinite(actions).all():
            raise RuntimeError(f"Pi0.5 returned {actions.shape}, expected {(self.chunk_size, ACTION_DIM)}")
        wire = degrees_to_wire(actions, self.state_unit)
        model_grip = actions[:, 6]
        wire_grip = wire[:, 6]
        model_unit = "deg" if self.state_unit == "rad" else self.state_unit
        logging.info(
            "gripper model(%s) min=%+.3f max=%+.3f | wire %s min=%+.3f max=%+.3f | model %s",
            model_unit,
            float(model_grip.min()),
            float(model_grip.max()),
            self.state_unit,
            float(wire_grip.min()),
            float(wire_grip.max()),
            " ".join(f"{value:+.2f}" for value in model_grip),
        )
        return {"actions": wire}

    def _batch(self, frames: list[np.ndarray], degrees: np.ndarray, prompt: str) -> dict[str, Any]:
        batch: dict[str, Any] = {}
        for frame, feature in zip(frames, self.model_features, strict=True):
            tensor = torch.from_numpy(np.ascontiguousarray(frame))
            tensor = tensor.permute(2, 0, 1).contiguous().to(torch.float32).div_(255)
            batch[f"observation.images.{feature}"] = tensor.unsqueeze(0)
        batch["observation.state"] = torch.from_numpy(degrees).unsqueeze(0)
        batch["task"] = [prompt]
        return batch


def load_pi05(path: str, device: str, num_inference_steps: int | None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    if config.type != "pi05":
        raise ValueError(f"{path} is {config.type!r}, not a pi05 checkpoint")
    config.device = device
    config.gradient_checkpointing = False
    if num_inference_steps is not None:
        if num_inference_steps <= 0:
            raise ValueError("--num-inference-steps must be positive")
        config.num_inference_steps = int(num_inference_steps)
    policy = get_policy_class(config.type).from_pretrained(
        path, config=config, local_files_only=True)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=path)
    return policy, preprocessor, postprocessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", default=DEFAULT_POLICY,
                        help="LeRobot pretrained_model directory (default: Policy2)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, help="Defaults to cuda when available, else cpu")
    parser.add_argument("--state-unit", choices=("rad", "deg"), default="rad",
                        help="Units of observation/state and returned actions (default: rad)")
    parser.add_argument("--control-freq", type=float, default=15.0,
                        help="Action rate advertised to the Flash Aloha client")
    parser.add_argument("--num-inference-steps", type=int, default=None,
                        help="Denoising steps. Defaults to the checkpoint value (10)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT,
                        help="Used when a request omits prompt")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_parser().parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    policy, preprocessor, postprocessor = load_pi05(
        args.policy_path, device, args.num_inference_steps)
    features = {
        key: {"shape": list(feature.shape)}
        for key, feature in policy.config.input_features.items()
        if key.startswith("observation.images.")
    }
    contract, model_features = publish_pi05_contract(features)
    standard_image_processing.require_openpi_image_contract(contract, list(contract["cameras"]))
    server = Pi05PolicyServer(
        policy=policy, preprocessor=preprocessor, postprocessor=postprocessor,
        contract=contract, model_features=model_features, host=args.host, port=args.port,
        device=device, state_unit=args.state_unit, control_freq=args.control_freq,
        prompt=args.prompt,
    )
    logging.info("Image contract %s cameras %s", contract["profile"], list(contract["cameras"]))
    logging.info("Wire state unit %s, chunk %s, device %s", args.state_unit, server.chunk_size, device)
    server.serve_forever()


if __name__ == "__main__":
    main()
