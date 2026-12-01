"""Opt-in strict runtime hooks for session-oriented applications.

The legacy RebotArm/JointGroup APIs retain their behaviour. These subclasses
propagate transport errors and never replace missing feedback with zeros.
No operation here stores parameters in flash or changes motor zero positions.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np
from motorbridge import Mode

from .rebotarm import JointGroup, NoOpGroup, RebotArm


class MissingFeedbackError(RuntimeError):
    """At least one configured motor has not returned any state."""


class RuntimeJointGroup(JointGroup):
    _DM = {"vel_kp": 25, "vel_ki": 26, "pos_kp": 27, "pos_ki": 28}
    _RS = {"vlim": 0x7017, "vel_kp": 0x701F, "vel_ki": 0x7020, "pos_kp": 0x701E}

    def _registers(self, joint):
        if joint.vendor == "damiao":
            return self._DM
        if joint.vendor == "robstride":
            return self._RS
        raise ValueError(f"Runtime PID is unsupported for {joint.vendor}")

    def read_pid(self, *, hardware=False):
        result = {}
        for i, joint in enumerate(self._jcfgs):
            mit = {"kp": float(self._mit_kp[i]), "kd": float(self._mit_kd[i])}
            pv = {key: float(getattr(joint, key)) for key in self._registers(joint)}
            pv["vlim"] = float(self._pv_vlim[i])
            if hardware:
                motor = self._mm[joint.name]
                for key, register in self._registers(joint).items():
                    value = (motor.get_register_f32(register) if joint.vendor == "damiao"
                             else motor.robstride_get_param_f32(register))
                    if not math.isfinite(value) or value < 0 or (key == "vlim" and value <= 0):
                        raise RuntimeError(f"Invalid PID readback: {joint.name}.{key}")
                    pv[key] = float(value)
            result[joint.name] = {"MIT": mit, "POS_VEL": pv}
        return result

    def _write_pid(self, update):
        for joint in self._jcfgs:
            values = update.get(joint.name, {}).get("POS_VEL", {})
            motor = self._mm[joint.name]
            for key, register in self._registers(joint).items():
                if key in values:
                    if joint.vendor == "damiao":
                        motor.write_register_f32(register, values[key])
                    else:
                        motor.robstride_write_param_f32(register, values[key])

    def apply_pid(self, updates):
        """Validate, apply runtime gains, and attempt rollback on write failure.

        Partial writes and rollback failures propagate as RuntimeError. Callers
        must serialize this operation with their command loop.
        """
        updates = deepcopy(updates)
        if not isinstance(updates, dict) or set(updates)-set(self.joint_names):
            raise ValueError("PID update has unknown joints")
        for joint in self._jcfgs:
            modes = updates.get(joint.name, {})
            if not isinstance(modes, dict) or set(modes)-{"MIT", "POS_VEL"}:
                raise ValueError("Unknown PID mode")
            for mode, values in modes.items():
                allowed = {"kp", "kd"} if mode == "MIT" else set(self._registers(joint)) | {"vlim"}
                if not isinstance(values, dict) or set(values)-allowed:
                    raise ValueError(f"Unsupported PID fields for {joint.name}")
                for key, value in values.items():
                    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
                        raise ValueError("Gains must be finite and nonnegative")
                    if key == "vlim" and value <= 0:
                        raise ValueError("vlim must be positive")
                    values[key] = float(value)
        writes_hardware = any(v.get("POS_VEL") for v in updates.values())
        previous = self.read_pid(hardware=writes_hardware)
        rollback = {name: {mode: {key: previous[name][mode][key] for key in values}
                          for mode, values in modes.items()} for name, modes in updates.items()}
        try:
            self._write_pid(updates)
        except Exception as exc:
            try:
                self._write_pid(rollback)
            except Exception as rollback_exc:
                raise RuntimeError(f"PID write failed; rollback also failed: {rollback_exc}") from exc
            raise RuntimeError("PID write failed; previous hardware values restored") from exc
        for i, joint in enumerate(self._jcfgs):
            modes = updates.get(joint.name, {})
            for key, value in modes.get("MIT", {}).items():
                getattr(self, f"_mit_{key}")[i] = value
                setattr(joint, key, value)
            for key, value in modes.get("POS_VEL", {}).items():
                setattr(joint, key, value)
                if key == "vlim":
                    self._pv_vlim[i] = value

    def configure(self, mode):
        if mode not in ("mit", "posvel"):
            raise ValueError("mode must be mit or posvel")
        if mode == "posvel":
            self.apply_pid({n: {"POS_VEL": v["POS_VEL"]} for n, v in self.read_pid().items()})
        for joint in self._jcfgs:
            self._mm[joint.name].ensure_mode(Mode.MIT if mode == "mit" else Mode.POS_VEL, 1000)
        self._mode = "mit" if mode == "mit" else "pos_vel"

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None):
        n = self.num_joints
        values = [pos, np.zeros(n) if vel is None else vel,
                  self._mit_kp if kp is None else kp, self._mit_kd if kd is None else kd,
                  np.zeros(n) if tau is None else tau]
        arrays = [np.asarray(v, dtype=float) for v in values]
        if any(v.shape != (n,) or not np.isfinite(v).all() for v in arrays):
            raise ValueError("MIT command must contain finite vectors matching the group")
        for i, name in enumerate(self.joint_names):
            self._mm[name].send_mit(*(float(a[i]) for a in arrays))

    def send_pos_vel(self, pos, vlim=None):
        q = np.asarray(pos, dtype=float)
        v = self._pv_vlim if vlim is None else np.asarray(vlim, dtype=float)
        if q.shape != (self.num_joints,) or v.shape != q.shape or not np.isfinite(q).all() or not np.isfinite(v).all() or np.any(v <= 0):
            raise ValueError("Position/velocity commands need finite positions and positive limits")
        for name, target, speed in zip(self.joint_names, q, v):
            self._mm[name].send_pos_vel(float(target), float(speed))


class RuntimeRebotArm(RebotArm):
    """RebotArm with strict feedback, runtime gains, and best-effort cleanup."""

    def _build_groups(self):
        for name, definition in self._groups_def.items():
            self._groups[name] = RuntimeJointGroup(name, definition.get("joints", []),
                self._all_joints, self._motor_map, self._ctrl_map)
        if "gripper" not in self._groups:
            self._groups["gripper"] = NoOpGroup()

    def enable_all(self):
        for controller in self._ctrl_map.values():
            controller.enable_all()

    def disable_all(self):
        errors = []
        for controller in self._ctrl_map.values():
            try:
                controller.disable_all()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError(f"Motor disable failed: {errors}") from errors[0]

    def get_state(self, request_feedback=True):
        motors = list(self._motor_map.values())
        if request_feedback:
            for motor in motors:
                motor.request_feedback()
        # poll_feedback_once consumes a single pending reply. One call per tick
        # leaves the other motors, including the gripper, on their last cache.
        rounds = max(1, len(motors) * 3)
        for _ in range(rounds):
            for controller in self._ctrl_map.values():
                controller.poll_feedback_once()
        states = [self._motor_map[name].get_state() for name in self.joint_names]
        missing = [name for name, state in zip(self.joint_names, states) if state is None]
        if missing:
            raise MissingFeedbackError(f"Missing motor feedback: {', '.join(missing)}")
        out = tuple(np.array([getattr(state, key) for state in states], dtype=float)
                    for key in ("pos", "vel", "torq"))
        if any(not np.isfinite(values).all() for values in out):
            raise RuntimeError("Non-finite motor feedback")
        return out

    def wait_for_state(self, timeout=1.0):
        """Allow initial feedback to arrive before any motor is enabled."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.get_state()
            except MissingFeedbackError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.01)

    def disconnect(self):
        errors = []
        self.stop_control_loop()
        try:
            self.disable_all()
        except Exception as exc:
            errors.append(exc)
        for controller in self._ctrl_map.values():
            try:
                controller.shutdown()
            except Exception as exc:
                errors.append(exc)
        # MotorBridge motor handles retain a reference to the serial bus.
        # Free them before their controllers or the port stays locked.
        for motor in self._motor_map.values():
            try:
                motor.close()
            except Exception as exc:
                errors.append(exc)
        for controller in self._ctrl_map.values():
            try:
                controller.close()
            except Exception as exc:
                errors.append(exc)
        self._ctrl_map.clear()
        self._motor_map.clear()
        self._connected = False
        if errors:
            raise RuntimeError(f"Disconnect cleanup failed: {errors}") from errors[0]
