"""Adapter to the local controller. No SDK method bypasses this adapter."""
from __future__ import annotations

import numpy as np

from .config import JOINT_NAMES
from .errors import ConnectionError


class ControllerBackend:
    def __init__(self, hardware):
        from reBotArm_control_py.actuator.runtime import RuntimeRebotArm

        self.hardware = hardware
        self.arm = RuntimeRebotArm(str(hardware.path))
        self._original = {}
        self._arm_mode = hardware.mode
        self.last_efforts = np.zeros(len(JOINT_NAMES) + 1)

    def connect(self):
        try:
            self.arm.connect()
            self._configure_groups()
            self._arm_mode = self.hardware.mode
            self.arm.wait_for_state(timeout=1.0)
        except Exception as exc:
            try:
                self.close()
            except Exception as cleanup:
                raise ConnectionError(f"Connection failed; cleanup also failed: {cleanup}") from exc
            raise ConnectionError(f"Connection/configuration failed: {exc}") from exc

    def _configure_groups(self):
        for name, group in self.arm.groups.items():
            if not group.num_joints:
                continue
            mode = self.hardware.mode if name == "arm" else "mit"
            # Capture the prior gains before configure() writes YAML defaults.
            self._original[name] = (group.read_pid(hardware=mode == "posvel"), mode)
            group.configure(mode)

    def configure_passive_for_control(self):
        """Configure the already-open, disabled controller without reconnecting."""
        if self.hardware.mode != "posvel" or not self.arm._connected or self.arm.control_loop_active:
            raise ConnectionError("Passive activation requires an idle, connected PosVel controller")
        try:
            self._configure_groups()
            # Some mode-change implementations may alter enable state. Keep
            # every motor disabled until the SDK seeds the measured hold.
            self.arm.disable_all()
            self.arm.wait_for_state(timeout=1.0)
        except Exception as exc:
            raise ConnectionError(f"Passive PosVel configuration failed: {exc}") from exc

    def read(self):
        try:
            positions, _, efforts = self.arm.get_state()
            ordered = dict(zip(self.arm.joint_names, positions))
            effort_by_name = dict(zip(self.arm.joint_names, efforts))
            q = np.array([ordered[name] for name in JOINT_NAMES])
            grip = None if self.hardware.gripper_name is None else float(ordered[self.hardware.gripper_name])
            arm_efforts = [effort_by_name[name] for name in JOINT_NAMES]
            gripper_effort = (
                0.0
                if self.hardware.gripper_name is None
                else effort_by_name[self.hardware.gripper_name]
            )
            self.last_efforts = np.asarray(
                arm_efforts + [gripper_effort], dtype=float
            )
            return q, grip
        except Exception as exc:
            raise ConnectionError(f"Feedback failed: {exc}") from exc

    def connect_passive(self):
        """Open feedback with every motor disabled, without configuring gains/modes."""
        try:
            self.arm.connect()
            self.arm.disable_all()
            self.arm.wait_for_state(timeout=1.0)
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup:
                raise ConnectionError(f"Passive connection failed; cleanup also failed: {cleanup}") from exc
            if not isinstance(exc, Exception):
                raise
            raise ConnectionError(f"Passive connection failed: {exc}") from exc

    def enable(self):
        try:
            self.arm.enable_all()
        except Exception as exc:
            raise ConnectionError(f"Motor enable failed: {exc}") from exc

    def send(
        self,
        q,
        dq,
        vlim,
        gripper,
        gripper_velocity,
        tau,
        arm_kp=None,
        arm_kd=None,
    ):
        try:
            if self._arm_mode == "mit":
                self.arm.arm.send_mit(
                    q, vel=dq, kp=arm_kp, kd=arm_kd, tau=tau
                )
            else:
                self.arm.arm.send_pos_vel(q, vlim=vlim)
            if gripper is not None:
                self.arm.gripper.send_mit(np.array([gripper]), vel=np.array([gripper_velocity]))
        except Exception as exc:
            raise ConnectionError(f"Command failed: {exc}") from exc

    def start_hand_drag(self, q, gripper, tau, kp, kd):
        """Switch the arm from its normal mode to a seeded MIT hold."""
        try:
            self.arm.disable_all()
            if not self.arm.arm.mode_mit(kp=kp, kd=kd):
                raise RuntimeError("One or more arm motors rejected MIT mode")
            self._arm_mode = "mit"
            self.arm.arm.send_mit(
                q,
                vel=np.zeros(len(JOINT_NAMES)),
                kp=kp,
                kd=kd,
                tau=tau,
            )
            if gripper is not None:
                self.arm.gripper.send_mit(np.array([gripper]))
            self.arm.enable_all()
        except Exception as exc:
            raise ConnectionError(
                "Hand-drag activation failed; close the SDK before retrying"
            ) from exc

    def stop_hand_drag(self, q, gripper, tau, kp, kd, vlim):
        """Seed a stiff hold and restore the configured arm control mode."""
        try:
            self.arm.arm.send_mit(
                q,
                vel=np.zeros(len(JOINT_NAMES)),
                kp=kp,
                kd=kd,
                tau=tau,
            )
            if self.hardware.mode == "posvel":
                self.arm.disable_all()
                if not self.arm.arm.mode_pos_vel(vlim=vlim):
                    raise RuntimeError(
                        "One or more arm motors rejected PosVel mode"
                    )
                self._arm_mode = "posvel"
                self.arm.arm.send_pos_vel(q, vlim=vlim)
                if gripper is not None:
                    self.arm.gripper.send_mit(np.array([gripper]))
                self.arm.enable_all()
        except Exception as exc:
            raise ConnectionError(
                "Hand-drag shutdown failed; close the SDK before retrying"
            ) from exc

    def apply_pid(self, updates):
        snapshots, applied = {}, []
        try:
            for name, group in self.arm.groups.items():
                selected = {n: v for n, v in updates.items() if n in group.joint_names}
                if not selected:
                    continue
                hardware = any(v.get("POS_VEL") for v in selected.values())
                before = group.read_pid(hardware=hardware)
                snapshots[name] = {n: {mode: {key: before[n][mode][key] for key in values}
                    for mode, values in modes.items()} for n, modes in selected.items()}
                applied.append(name)
                group.apply_pid(selected)
        except Exception as exc:
            errors = []
            for name in reversed(applied):
                try:
                    self.arm.groups[name].apply_pid(snapshots[name])
                except Exception as rollback:
                    errors.append(str(rollback))
            detail = f"rollback failed: {errors}" if errors else "previous gains restored"
            raise ConnectionError(f"PID update failed; {detail}") from exc

    def close(self):
        errors = []
        try:
            self.arm.disable_all()
        except Exception as exc:
            errors.append(exc)
        for name, (values, mode) in self._original.items():
            selected_mode = "MIT" if mode == "mit" else "POS_VEL"
            try:
                self.arm.groups[name].apply_pid({n: {selected_mode: v[selected_mode]} for n, v in values.items()})
            except Exception as exc:
                errors.append(exc)
        self._original.clear()
        try:
            self.arm.disconnect()
        except Exception as exc:
            errors.append(exc)
        if errors:
            raise ConnectionError(f"Close/gain restoration failed: {errors}") from errors[0]
