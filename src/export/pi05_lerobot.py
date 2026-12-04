"""Paint the shared flash-aloha mask onto a live reBot observation.

The Pi0.5 training images already have this mask baked in. ``lerobot-rollout``
imports ``mask_lerobot_observation`` and applies the same Masker to each new
frame. Joint values stay in public degrees; only the camera images change.
"""
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from utils.masking import Masker

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)
# LeRobot camera keys from the rollout config, and the names in masking.yaml.
LEROBOT_TO_FLASH = {"d415": "video_overhead", "d405": "video_left"}

_MASKERS: dict[str, Masker] = {}


def public_degrees_to_radians(observation):
    """The radian qpos Masker uses, from a LeRobot observation in public degrees."""
    try:
        degrees = [float(observation[f"{name}.pos"]) for name in JOINT_NAMES]
    except KeyError as exc:
        raise ValueError("Observation is missing a reBot joint position") from exc
    values = np.asarray(degrees, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Observation joint positions are not finite")
    return np.radians(values)


def _masker(strategy, masker):
    if masker is not None:
        return masker
    cached = _MASKERS.get(strategy)
    if cached is None:
        cached = Masker(strategy)
        _MASKERS[strategy] = cached
    return cached


def mask_lerobot_observation(observation, strategy, masker=None):
    """Apply ``strategy`` to a live reBot observation and return the masked copy.

    Images are RGB, matching the LeRobot RealSense default. Masker paints BGR
    frames from the radian joint state. Joint values are left in public degrees.
    """
    masker = _masker(strategy, masker)
    qpos = public_degrees_to_radians(observation)
    present = {}
    for camera, flash_name in LEROBOT_TO_FLASH.items():
        image = observation.get(camera)
        if image is None:
            continue
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"{camera} image is not HWC RGB")
        present[flash_name] = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if not present:
        raise ValueError("Observation has neither d415 nor d405")
    masked, _ = masker.mask(present, qpos)
    updated = dict(observation)
    for camera, flash_name in LEROBOT_TO_FLASH.items():
        if flash_name in masked:
            updated[camera] = cv2.cvtColor(masked[flash_name], cv2.COLOR_BGR2RGB)
    return updated
