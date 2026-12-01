"""reBot B601 adapter: one Damiao arm plus gripper through RebotArmSDK.

The policy loop submits a 7-vector of radians (six joints, then the gripper
motor). The SDK keeps its own 500 Hz loop and applies the latest direct target.
This module does not read cameras.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np

from hardware.arm_interface import ArmDescription, ArmState, ManagedArm

REBOT_MODEL = "RebotB601"
REBOT_MOTOR_HZ = 500.0
# Radians per control step while ramping to the saved start pose.
START_GRIPPER_STEP_RAD = 0.05

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SDK_ROOT = _REPO_ROOT / "vendor" / "rebot_arm_sdk" / "src"
# Session caps. The SDK still takes the minimum of these, the URDF, and the
# hardware YAML PosVel vlim, so a policy step cannot exceed the motor profile.
_JOINT_VEL_RAD_S = 5.0
_GRIPPER_VEL_RAD_S = 3.0
_GRIPPER_STREAM_BOUND_RAD = 100.0


def _load_sdk():
    if str(_SDK_ROOT) not in sys.path:
        sys.path.insert(0, str(_SDK_ROOT))
    controller = _REPO_ROOT / "vendor" / "reBotArm_control_py"
    if str(controller) not in sys.path:
        sys.path.insert(0, str(controller))
    from rebot_arm_sdk import RebotArmSDK
    return RebotArmSDK


class RebotAdapter(ManagedArm):
    """ManagedArm for one reBot B601 on the Damiao serial bridge."""

    def __init__(self, role, model, serial_port, hardware_yaml, *, sdk_cls=None, **options):
        if model != REBOT_MODEL:
            raise ValueError(f"Unsupported reBot model {model!r}")
        if not isinstance(serial_port, str) or not serial_port.strip():
            raise ValueError("reBot serial_port is required")
        if not isinstance(hardware_yaml, str) or not hardware_yaml.strip():
            raise ValueError("reBot hardware_yaml is required")
        self._serial = serial_port
        self._hardware_yaml = hardware_yaml
        self._sdk_cls = sdk_cls
        self._sdk = None
        self._streaming = False
        self._last_stamp = 0
        super().__init__(
            ArmDescription(role, model, "rebot", 7, REBOT_MOTOR_HZ), **options)

    def _connect(self):
        sdk_cls = self._sdk_cls or _load_sdk()
        self._sdk = sdk_cls(
            hardware_yaml=self._hardware_yaml,
            joint_vel=_JOINT_VEL_RAD_S,
            gripper_vel=_GRIPPER_VEL_RAD_S,
        )
        channel = self._sdk.hardware.channel
        if channel != self._serial:
            raise ValueError(
                f"reBot serial_port {self._serial!r} differs from hardware YAML channel {channel!r}")
        self._sdk.connect(enable_motors=True)
        self._streaming = False
        self._last_stamp = 0

    def _read_state(self):
        snap = self._sdk.get_recording_snapshot()
        qpos = np.asarray(snap["qpos"], dtype=float).reshape(-1)
        qvel = np.asarray(snap["qvel"], dtype=float).reshape(-1)
        if qpos.shape != (7,) or qvel.shape != (7,) or not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise RuntimeError("reBot feedback must be 7 finite joint and gripper values")
        stamp_ns = int(snap["feedback_timestamp_ns"])
        if stamp_ns <= 0:
            raise TimeoutError("reBot feedback timestamp is missing")
        age = max(0.0, (time.monotonic_ns() - stamp_ns) / 1e9)
        host_time = self._clock() - age
        return ArmState(qpos, qvel, np.full(7, age), np.full(7, host_time))

    def _command_stamp(self) -> int:
        now = time.monotonic_ns()
        stamp = now - 1_000_000
        if stamp <= self._last_stamp:
            stamp = self._last_stamp + 1
        if stamp >= now:
            raise RuntimeError("reBot command timestamp is not in the past")
        self._last_stamp = stamp
        return stamp

    def _submit_target(self, target, *, interval_s):
        if not self._streaming:
            timeout = self._timeout
            self._sdk.start_joint_jog(timeout=timeout, enforce_position_limits=True)
            self._sdk.start_gripper_jog(
                lower_rad=-_GRIPPER_STREAM_BOUND_RAD,
                upper_rad=_GRIPPER_STREAM_BOUND_RAD,
                timeout=timeout,
                enforce_position_limits=False,
            )
            self._streaming = True
        self._sdk.jog_joints(tuple(float(value) for value in target), timestamp_ns=self._command_stamp())

    def _submit_safe_stop(self, *, interval_s):
        # Enabled hold. The reBot SDK has no separate zero-Kp damping mode.
        if self._sdk is not None:
            self._sdk.abort()
        self._streaming = False
        self._last_stamp = 0

    def _home(self):
        # No taught rest pose. Hold, then process exit disables torque.
        self._submit_safe_stop(interval_s=0.01)

    def _close(self):
        if self._sdk is not None:
            sdk, self._sdk = self._sdk, None
            self._streaming = False
            self._last_stamp = 0
            sdk.close()
