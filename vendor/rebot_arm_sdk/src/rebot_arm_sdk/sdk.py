from __future__ import annotations

from copy import copy, deepcopy
from collections import deque
from dataclasses import dataclass, field
import threading
import time

import numpy as np
import pinocchio as pin

from .backend import ControllerBackend
from .config import (HardwareConfig, JOINT_NAMES, TeleopConfig, limits, percentage_rates,
                     pid_update, positive, vector)
from .errors import (BusyError, ConfigurationError, ConnectionError, MotionAbortedError,
                     MotionError, MotionTimeoutError, SDKError, StopLimitError)
from .kinematics import Kinematics, as_pose, transform
from .trajectory import (
    braking_path,
    minimum_jerk,
    timed_waypoint_path,
    waypoint_path,
)
from .types import MotionHandle, MotionStatus, Pose


@dataclass
class _Operation:
    handle: MotionHandle
    vel: np.ndarray
    acc: np.ndarray
    contact_close: bool = False
    path: object = None
    started: float = 0.0
    deadline: float = float("inf")
    settled: float | None = None
    stop_error: Exception | None = None
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    stop_samples: deque = field(default_factory=deque)
    enforce_position_limits: bool = True


@dataclass
class _JointStream:
    positions: np.ndarray
    command: np.ndarray
    last_step_time: float
    timeout_ns: int
    deadline_ns: int
    timestamp_ns: int = 0
    accepted_ns: int = 0
    direct: bool = False


class RebotArmSDK:
    """
    Six-axis B601 session. Only connect()/context entry opens hardware.

    Constructor velocities/accelerations initialize session maxima in SI units.
    load_teleop_config() explicitly replaces arm position/velocity limits.
    Motion methods accept percentages in (0, 100], defaulting to 100 percent.
    Motion limits are command/reference bounds, not a hard real-time guarantee.
    ``close`` disables torque; ``abort`` maintains an enabled position hold in
    normal control. Feedback-only sessions remain torque-disabled.
    """

    _owners_lock = threading.Lock()
    _owned_channels: set[str] = set()

    def __init__(self, hardware_yaml=None, *, joint_vel=0.5, joint_acc=1.0,
                 tcp_vel=0.05, tcp_acc=0.1, angular_vel=0.5, angular_acc=1.0,
                 gripper_vel=0.5, gripper_acc=1.0, control_rate=None,
                 position_tolerance=0.01, velocity_tolerance=0.01, settle_time=0.1,
                 gripper_position_tolerance=None,
                 use_gravity_ff=True, _backend=None):
        
        self.hardware = HardwareConfig.load(hardware_yaml)
        self._kin = Kinematics(self.hardware)
        self._calibration = deepcopy(self._kin.default_calibration)
        self._kin.apply(self._calibration)
        self._joint_vel = limits(joint_vel, 6, "joint_vel")
        self._joint_acc = limits(joint_acc, 6, "joint_acc")
        self._tcp_vel = positive(tcp_vel, "tcp_vel")
        self._tcp_acc = positive(tcp_acc, "tcp_acc")
        self._angular_vel = positive(angular_vel, "angular_vel")
        self._angular_acc = positive(angular_acc, "angular_acc")
        self._gripper_vel = limits(gripper_vel, 1, "gripper_vel")
        self._gripper_acc = limits(gripper_acc, 1, "gripper_acc")
        self._teleop_gripper_limits = None
        self._period = 1 / positive(self.hardware.rate if control_rate is None else control_rate, "control_rate")
        self._position_tolerance = positive(position_tolerance, "position_tolerance")
        self._gripper_position_tolerance = (
            self._position_tolerance if gripper_position_tolerance is None else
            positive(gripper_position_tolerance, "gripper_position_tolerance"))
        self._velocity_tolerance = positive(velocity_tolerance, "velocity_tolerance")
        self._settle_time = positive(settle_time, "settle_time")
        self._gravity_ff = bool(use_gravity_ff)
        self._normal_mit_kp = limits(
            [
                self.hardware.joints[name]["MIT"]["kp"]
                for name in JOINT_NAMES
            ],
            6,
            "normal MIT kp",
        )
        self._normal_mit_kd = limits(
            [
                self.hardware.joints[name]["MIT"]["kd"]
                for name in JOINT_NAMES
            ],
            6,
            "normal MIT kd",
        )
        self._backend = _backend if _backend is not None else ControllerBackend(self.hardware)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._connected = False
        self._passive = False
        self._closing = False
        self._fault: Exception | None = None
        self._ops: dict[str, _Operation] = {}
        self._joint_stream: _JointStream | None = None
        self._stream_handle: MotionHandle | None = None
        self._gripper_stream: _JointStream | None = None
        self._gripper_stream_handle: MotionHandle | None = None
        self._hold: dict[str, np.ndarray] = {}
        self._measured = np.zeros(6)
        self._velocity = np.zeros(6)
        self._gripper = None
        self._gripper_velocity = 0.0
        self._feedback_time = None
        self._feedback_timestamp_ns = 0
        self._last_command = None
        self._recording_history = None
        self._pid = {}
        self._hand_drag = False
        self._hand_drag_started = 0.0
        self._hand_drag_start = np.zeros(6)

    @property
    def connected(self):
        with self._lock:
            return self._connected and not self._closing and self._fault is None

    @property
    def hand_drag_mode(self):
        """Whether compliant gravity-compensated hand dragging is active."""
        with self._lock:
            return self._hand_drag

    def _require_connection(self):
        if self._fault is not None:
            raise self._fault
        if not self._connected or self._closing:
            raise ConnectionError("SDK is not connected")

    def _require_idle(self):
        if self._closing:
            raise BusyError("Session is closing")
        if self._ops:
            raise BusyError("Configuration cannot change during motion or planning")
        if self._hand_drag:
            raise BusyError("Configuration cannot change during hand-drag mode")
        if self._fault is not None:
            raise self._fault

    def _require_motion(self):
        self._require_connection()
        if self._passive:
            raise ConfigurationError("Motors are disabled in feedback-only mode; activate PosVel or reconnect to move")
        if self._hand_drag:
            raise BusyError("Motion is disabled while hand-drag mode is active")

    def _snapshot_kinematics(self):
        kin = copy(self._kin)
        kin.model = pin.Model(self._kin.model)
        kin.apply(deepcopy(self._calibration))
        return kin

    def connect(self, *, enable_motors=True):
        """Connect with position hold, or torque-disabled feedback for teaching limits.

        With enable_motors=False, no motion commands, PID writes or motor enables
        are issued. Measured positions may exceed old software bounds. Support
        the arm and gripper; this is not gravity compensation. A PosVel session
        can be activated at its measured pose with arm_from_passive().
        """
        if type(enable_motors) is not bool:
            raise ConfigurationError("enable_motors must be a boolean")
        with self._lock:
            if self._connected:
                self._require_connection()
                if self._passive != (not enable_motors):
                    raise BusyError("Close before changing feedback-only/control mode")
                return self
            with self._owners_lock:
                if self.hardware.channel in self._owned_channels:
                    raise BusyError(f"Another SDK session owns {self.hardware.channel}")
                self._owned_channels.add(self.hardware.channel)
            self._passive = not enable_motors
            self._last_command = None
            if self._recording_history is not None:
                for records in self._recording_history.values():
                    records.clear()  # Never interpolate across connections.
            try:
                if self._passive:
                    self._backend.connect_passive()
                else:
                    self._backend.connect()
                if self._pid and not self._passive:
                    self._backend.apply_pid(self._pid)
                q, grip = self._backend.read()
                self._feedback_timestamp_ns = time.monotonic_ns()
                self._measured = self._validate_arm_feedback(q)
                if not self._passive:
                    self._kin.check(self._measured+self._calibration.offsets)
                self._gripper = self._validate_gripper_feedback(grip)
                self._velocity.fill(0)
                self._gripper_velocity = 0.0
                self._feedback_time = time.monotonic()
                self._hold = {"arm": self._measured+self._calibration.offsets}
                if grip is not None:
                    self._hold["gripper"] = np.array([grip])
                if not self._passive:
                    self._send(self._hold["arm"], np.zeros(6), self._joint_vel,
                               grip, 0.0)
                    self._backend.enable()
            except BaseException as exc:
                cleanup = None
                try:
                    self._backend.close()
                except Exception as close_exc:
                    cleanup = close_exc
                with self._owners_lock:
                    self._owned_channels.discard(self.hardware.channel)
                if cleanup:
                    raise ConnectionError(f"Connect failed; cleanup also failed: {cleanup}") from exc
                if isinstance(exc, SDKError) or not isinstance(exc, Exception):
                    raise
                raise ConnectionError(f"Connect failed: {exc}") from exc
            self._fault = None
            self._connected = True
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="rebot-sdk-control", daemon=True)
            self._thread.start()
        return self

    def arm_from_passive(self) -> tuple[float, ...]:
        """Enable a PosVel hold at fresh feedback on the same open connection.

        Configuration and any mode changes happen while torque is disabled.
        A failed activation latches a fault and stops the feedback worker.
        """
        with self._lock:
            self._require_connection()
            if not self._passive or self.hardware.mode != "posvel" or self._ops:
                raise ConfigurationError("Activation requires a passive PosVel session")
            try:
                self._backend.configure_passive_for_control()
                if self._pid:
                    self._backend.apply_pid(self._pid)
                q, grip = self._backend.read()
                self._feedback_timestamp_ns = time.monotonic_ns()
                self._measured = self._validate_arm_feedback(q)
                self._kin.check(self._measured + self._calibration.offsets)
                self._gripper = self._validate_gripper_feedback(grip)
                self._velocity.fill(0)
                self._gripper_velocity = 0.0
                self._feedback_time = time.monotonic()
                self._hold = {"arm": self._measured + self._calibration.offsets}
                if grip is not None:
                    self._hold["gripper"] = np.array([grip])
                self._passive = False
                self._send(self._hold["arm"], np.zeros(6), self._joint_vel, grip, 0.0)
                self._backend.enable()
                return tuple(float(v) for v in self._hold["arm"]) + (
                    (float(grip),) if grip is not None else ())
            except BaseException as exc:
                self._fault = ConnectionError(f"Passive PosVel activation failed: {exc}")
                self._stop.set()
                if not isinstance(exc, Exception):
                    raise
                raise self._fault from exc

    def set_hand_drag_mode(self, enabled: bool) -> bool:
        """Enable compliant gravity compensation or return to a stiff hold.

        Enabling follows the measured arm pose while fading from configured
        MIT hold gains to the hardware YAML's gravity-compensation gains.
        Disabling captures the measured pose and restores the configured arm
        control mode. The gripper remains position-held in both states.
        """
        if type(enabled) is not bool:
            raise ConfigurationError("enabled must be a boolean")
        with self._lock:
            self._require_connection()
            if self._passive:
                raise ConfigurationError(
                    "Hand-drag mode requires a motor-enabled session"
                )
            if self._hand_drag == enabled:
                return self._hand_drag
            if self._ops or self._joint_stream or self._gripper_stream:
                raise BusyError(
                    "Hand-drag mode cannot change during active motion"
                )
            if time.monotonic_ns() - self._feedback_timestamp_ns > 250_000_000:
                raise ConnectionError(
                    "Robot feedback is stale; hand-drag mode was not changed"
                )
            if enabled and not self._gravity_ff:
                raise ConfigurationError(
                    "Hand-drag mode requires gravity feed-forward"
                )

            raw_joints = self._measured.copy()
            calibrated_joints = raw_joints + self._calibration.offsets
            tau = self._kin.gravity(calibrated_joints)
            tau *= self.hardware.gravity_scale
            try:
                if enabled:
                    self._backend.start_hand_drag(
                        raw_joints,
                        self._gripper,
                        tau,
                        self._normal_mit_kp,
                        self._normal_mit_kd,
                    )
                    self._hand_drag_start = calibrated_joints.copy()
                    self._hand_drag_started = time.monotonic()
                    self._hand_drag = True
                else:
                    self._backend.stop_hand_drag(
                        raw_joints,
                        self._gripper,
                        tau,
                        self._normal_mit_kp,
                        self._normal_mit_kd,
                        self._joint_vel,
                    )
                    self._hold["arm"] = calibrated_joints.copy()
                    self._hand_drag = False
            except Exception as exc:
                self._fail(exc)
                raise self._fault from exc
            return self._hand_drag

    def close(self):
        with self._lock:
            if not self._connected:
                return
            self._closing = True
            self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join()  # Backend transactions have bounded driver timeouts.
        error = None
        with self._lock:
            try:
                self._backend.close()
            except Exception as exc:
                error = exc if isinstance(exc, SDKError) else ConnectionError(str(exc))
            finally:
                for op in self._ops.values():
                    op.handle._finish(MotionStatus.FAILED if error else MotionStatus.ABORTED,
                                      error or MotionAbortedError("Session closed; motors disabled"))
                self._ops.clear()
                self._joint_stream = None
                self._stream_handle = None
                self._gripper_stream = None
                self._gripper_stream_handle = None
                self._connected = self._closing = False
                self._passive = False
                self._hand_drag = False
                self._thread = None
                self._fault = None
                self._feedback_time = None
                self._feedback_timestamp_ns = 0
                self._last_command = None
                with self._owners_lock:
                    self._owned_channels.discard(self.hardware.channel)
        if error is not None:
            raise error

    def __enter__(self):
        return self.connect(enable_motors=not self._passive)

    def __exit__(self, *_):
        self.close()

    def get_joints(self) -> tuple[float, ...]:
        with self._lock:
            self._require_connection()
            return tuple(float(v) for v in self._measured+self._calibration.offsets)

    def get_gripper_position(self) -> float | None:
        """Measured gripper motor angle in radians, or None when none is configured.

        Available in both normal and torque-disabled feedback sessions.
        """
        with self._lock:
            self._require_connection()
            return self._gripper

    def get_tcp_pose(self) -> Pose:
        with self._lock:
            self._require_connection()
            kin = self._snapshot_kinematics()
            joints = self._measured+self._calibration.offsets
        return as_pose(kin.fk(joints))

    def calculate_forward_kinematics(self, joints) -> Pose:
        """Base-frame calibrated TCP pose for six joint radians; no hardware I/O.

        Feedback slightly outside a command limit is still a valid FK input.
        The model copy lets the calculation run outside the control lock.
        """
        joints = vector(joints, 6, "joints")
        with self._lock:
            kin = self._snapshot_kinematics()
        return as_pose(kin.fk(joints))

    def get_recording_snapshot(self) -> dict:
        """Copy cached feedback and commands atomically, without hardware I/O.

        Angles use calibrated joint radians and gripper motor radians. Velocity
        is estimated by the control loop, not measured motor velocity. Times
        are host monotonic nanoseconds, not sensor exposure/acquisition times.
        ``action`` is the accepted streaming target, while ``applied`` is the
        last successfully sent setpoint. Neither is feedback.
        """
        with self._lock:
            self._require_connection()
            arm, grip = self._joint_stream, self._gripper_stream
            streams = {
                name: self._ops[name].handle.status.value if name in self._ops else "idle"
                for name in ("arm", "gripper")
            }
            ready = (arm is not None and grip is not None
                     and arm.timestamp_ns > 0 and grip.timestamp_ns > 0
                     and all(value == "running" for value in streams.values()))
            command = self._last_command
            return {
                "snapshot_timestamp_ns": time.monotonic_ns(),
                "feedback_timestamp_ns": self._feedback_timestamp_ns,
                "qpos": tuple(float(v) for v in self._measured + self._calibration.offsets)
                        + (self._gripper,),
                "qvel": tuple(float(v) for v in self._velocity) + (self._gripper_velocity,),
                "effort": tuple(float(value) for value in getattr(
                    self._backend, "last_efforts", np.zeros(7)
                )),
                "action": (tuple(float(v) for v in arm.positions) + (float(grip.positions[0]),)
                           if ready else None),
                "action_source_timestamp_ns": tuple(s.timestamp_ns if s else 0 for s in (arm, grip)),
                "action_accepted_timestamp_ns": tuple(s.accepted_ns if s else 0 for s in (arm, grip)),
                "applied": command[0] if command else None,
                "command_send_started_ns": command[1] if command else 0,
                "command_send_finished_ns": command[2] if command else 0,
                "streams": streams,
            }

    def get_recording_description(self):
        """Describe the active model/calibration for an offline telemetry reader."""
        with self._lock:
            gripper_calibration = None
            if self._calibration.gripper_open is not None:
                gripper_calibration = {
                    "open_position_rad": self._calibration.gripper_open,
                    "closed_position_rad": self._calibration.gripper_closed,
                }
            return {
                "urdf": str(self.hardware.urdf), "frame": self.hardware.frame,
                "gripper_name": self.hardware.gripper_name,
                "tcp_xyz": self._calibration.tcp_xyz.tolist(),
                "tcp_rpy": self._calibration.tcp_rpy.tolist(),
                "joint_offsets": self._calibration.offsets.tolist(),
                "joint_limits": self.get_joint_limits(),
                "gripper_limits": self.get_gripper_limits(),
                "gripper_calibration": gripper_calibration,
            }

    def set_recording_history(self, capacity=0):
        """Enable bounded, in-memory telemetry; zero disables it. No device I/O.

        A telemetry publisher can expose this history to independent collectors.
        Records contain immutable tuples;
        the control loop never waits for a consumer or performs file/image work.
        Calling this resets the history, so allow fresh samples before recording.
        """
        if type(capacity) is not int or capacity < 0:
            raise ValueError("Recording history capacity must be a nonnegative integer")
        with self._lock:
            self._recording_history = ({name: deque(maxlen=capacity)
                                       for name in ("feedback", "arm", "gripper", "applied")}
                                      if capacity else None)

    def get_recording_history(self):
        """Copy timestamped feedback, accepted targets and successful sends.

        feedback: (read_ns, positions, estimated_velocities)
        arm/gripper: (accepted_ns, positions, leader_source_ns)
        applied: (send_finished_ns, positions, send_started_ns)
        All timestamps use the host monotonic clock. Old records are bounded;
        consumers must reject uncovered times instead of extrapolating.
        """
        with self._lock:
            self._require_connection()
            if self._recording_history is None:
                raise ValueError("Recording history is disabled")
            return {name: list(records) for name, records in self._recording_history.items()}

    def calculate_inverse_kinematics(self, pose, seed=None):
        target = transform(pose)
        with self._lock:
            kin = self._snapshot_kinematics()
            if seed is None:
                if self._connected:
                    self._require_connection()
                    seed = self._measured+self._calibration.offsets
                else:
                    seed = np.clip(np.zeros(6), self._calibration.lower, self._calibration.upper)
        return tuple(float(v) for v in kin.ik(target, kin.check(seed)))

    def load_calibration(self, yaml_path):
        with self._lock:
            self._require_idle()
            candidate = self._calibration.updated(yaml_path)
            if candidate.gripper_open is not None and self.hardware.gripper_name is None:
                raise ConfigurationError("Hardware has no gripper")
            kin = self._snapshot_kinematics()
            kin.apply(candidate)
            if self._connected:
                kin.check(self._measured+candidate.offsets)
                if candidate.gripper_open is not None:
                    low, high = sorted((candidate.gripper_open, candidate.gripper_closed))
                    if not low-1e-9 <= self._gripper <= high+1e-9:
                        raise ConfigurationError("Current gripper position is outside the new endpoints")
                # Keep the same physical hold when the coordinate zero changes.
                self._hold["arm"] += candidate.offsets-self._calibration.offsets
            self._calibration = candidate
            self._kin = kin

    def load_pid(self, yaml_path):
        update = pid_update(yaml_path, self.hardware)
        with self._lock:
            self._require_idle()
            if self._connected and self._passive:
                raise ConfigurationError("PID writes are disabled in feedback-only mode")
            merged = deepcopy(self._pid)
            for name, groups in update.items():
                for mode, values in groups.items():
                    merged.setdefault(name, {}).setdefault(mode, {}).update(values)
            if self._connected:
                try:
                    self._backend.apply_pid(update)
                except Exception as exc:
                    # A partial register transaction may have failed to roll back.
                    # Latch a fault; the user must close/reconnect before moving.
                    self._fail(exc)
                    raise self._fault
            self._pid = merged

    def load_teleop_config(self, yaml_path, *, joint_vel=None):
        """Replace session joint position/velocity limits from a teleop YAML.

        Position bounds replace the URDF/current calibrated bounds. Offsets,
        TCP/gripper calibration, hardware gains and files are unchanged.
        ``joint_vel`` optionally adds a scalar or six-value speed ceiling to
        the file's maxima. URDF and PosVel velocity caps still apply. Loading
        requires an idle session; a connected reload must include its pose.
        An optional gripper block supplies its streaming bounds and replaces
        the gripper speed maximum; semantic open/closed calibration is preserved.
        """
        config = TeleopConfig.load(yaml_path)
        velocity = config.velocity
        if joint_vel is not None:
            velocity = np.minimum(velocity, limits(joint_vel, 6, "joint_vel"))
        with self._lock:
            self._require_idle()
            candidate = deepcopy(self._calibration)
            candidate.lower, candidate.upper = config.lower, config.upper
            kin = self._snapshot_kinematics()
            kin.apply(candidate)
            if self._connected:
                kin.check(self._measured + candidate.offsets)
                if (config.gripper is not None and self._gripper is not None
                        and not config.gripper["lower_rad"] <= self._gripper <= config.gripper["upper_rad"]):
                    raise ConfigurationError("Current gripper position is outside teleoperation limits")
            self._calibration, self._kin = candidate, kin
            self._joint_vel = velocity.copy()
            self._teleop_gripper_limits = None if config.gripper is None else config.gripper.copy()
            if config.gripper is not None:
                self._gripper_vel = np.array([config.gripper["max_velocity_rad_s"]])

    def disable_arm_position_limits(self):
        """Remove the six software arm position bounds before connecting.

        This makes the session's kinematics, trajectory, and braking bounds
        unbounded. It does not change motor firmware limits, velocity or
        acceleration caps, gripper endpoints, or finite-value validation.
        Load calibration and teleop settings first, since those replace bounds.
        """
        with self._lock:
            self._require_idle()
            if self._connected:
                raise BusyError("Disable arm position limits before connecting")
            candidate = deepcopy(self._calibration)
            candidate.lower = np.full(6, -np.inf)
            candidate.upper = np.full(6, np.inf)
            kin = self._snapshot_kinematics()
            kin.apply(candidate)
            self._calibration, self._kin = candidate, kin

    def get_gripper_limits(self) -> dict | None:
        """Snapshot the gripper bounds/speed loaded from teleop YAML, or None."""
        with self._lock:
            return None if self._teleop_gripper_limits is None else self._teleop_gripper_limits.copy()

    def get_joint_limits(self) -> dict:
        """Snapshot calibrated bounds and configured/effective speed maxima."""
        with self._lock:
            effective = self._cap_joint_velocity(self._joint_vel)
            return {name: {
                "lower_rad": float(self._calibration.lower[i]),
                "upper_rad": float(self._calibration.upper[i]),
                "max_velocity_rad_s": float(self._joint_vel[i]),
                "effective_max_velocity_rad_s": float(effective[i]),
            } for i, name in enumerate(JOINT_NAMES)}

    def _cap_joint_velocity(self, velocity):
        """Apply absolute session/hardware caps without scaling percentages again."""
        with self._lock:
            velocity = np.minimum(velocity, self._joint_vel)
            velocity = np.minimum(velocity, self._kin.model.velocityLimit[:6])
            if self.hardware.mode == "posvel":
                caps = [self._pid.get(name, {}).get("POS_VEL", {}).get("vlim",
                    self.hardware.joints[name].get("POS_VEL", {}).get("vlim", 2.)) for name in JOINT_NAMES]
                velocity = np.minimum(velocity, limits(caps, 6, "controller vlim"))
        return velocity

    def _rates(self, velocity_percent=100, acceleration_percent=100):
        velocity = percentage_rates(self._joint_vel, velocity_percent, "velocity_percent")
        acceleration = percentage_rates(self._joint_acc, acceleration_percent, "acceleration_percent")
        return self._cap_joint_velocity(velocity), acceleration

    def start_joint_stream(
            self, timeout=0.05, *, enforce_position_limits=True,
            direct=False) -> MotionHandle:
        """Reserve an idle arm for latest-target streaming.

        ``enforce_position_limits=False`` skips calibrated position checks for
        a caller that owns its own policy envelope. Finite-value validation,
        timestamps, watchdogs, and controlled stopping remain.
        The returned handle finishes on stop, watchdog expiry, or failure.
        Commands start at the measured position. With ``direct=True``, each
        accepted target is sent on the next control tick without SDK position
        interpolation. PosVel motor speed caps still apply; direct mode also
        supports MIT arm control. Until the first
        update, the arm holds its measured position. The
        watchdog also covers this initial interval. Explicitly start again
        after a stop; an update alone never resumes an expired stream.
        """
        if type(enforce_position_limits) is not bool:
            raise ConfigurationError("enforce_position_limits must be a boolean")
        if type(direct) is not bool:
            raise ConfigurationError("direct must be a boolean")
        timeout_ns = round(positive(timeout, "stream timeout") * 1_000_000_000)
        if timeout_ns < 1:
            raise ConfigurationError("Stream timeout must be at least one nanosecond")
        with self._lock:
            self._require_motion()
            if "arm" in self._ops:
                raise BusyError("arm is already moving or planning")
            if self.hardware.mode != "posvel" and not direct:
                raise ConfigurationError("Interpolated joint streaming requires PosVel mode")
            op = _Operation(
                MotionHandle(),
                self._cap_joint_velocity(self._joint_vel),
                self._joint_acc.copy(),
                enforce_position_limits=enforce_position_limits,
            )
            position = self._measured + self._calibration.offsets
            self._joint_stream = _JointStream(
                positions=position.copy(), command=position.copy(),
                last_step_time=time.monotonic(), timeout_ns=timeout_ns,
                deadline_ns=time.monotonic_ns() + timeout_ns,
                direct=direct,
            )
            self._ops["arm"] = op
            self._stream_handle = op.handle
            return op.handle

    def start_joint_jog(self, timeout=0.5, *, enforce_position_limits=False) -> MotionHandle:
        """Reserve the arm for direct latest-target policy commands."""
        return self.start_joint_stream(
            timeout, enforce_position_limits=enforce_position_limits, direct=True
        )

    def update_joint_stream(self, positions, speed_limits, *, timestamp_ns) -> tuple[str, ...]:
        """Replace six arm targets (rad) and positive speed caps (rad/s).

        ``timestamp_ns`` is the source sample's time.monotonic_ns() timestamp
        on this host, strictly increasing within the stream. Return the joint
        names whose requested caps were limited. Invalid updates initiate a
        controlled stop before raising. Accepted updates only replace in-memory
        targets; the control worker interpolates positions with step sizes
        bounded by effective speed cap times elapsed control time unless the
        stream is direct. This limits commanded velocity, not acceleration or
        jerk. In direct MIT mode, the speed caps do not limit motor motion.
        """
        with self._lock:
            self._require_connection()
            stream = self._joint_stream
            if stream is None:
                if self._stream_handle is not None and self._stream_handle.done:
                    self._stream_handle.result()
                raise BusyError("No active joint stream; call start_joint_stream()")
            now_ns = time.monotonic_ns()
            try:
                if now_ns > stream.deadline_ns:
                    raise MotionTimeoutError("Joint stream watchdog expired")
                target = vector(positions, 6, "stream positions")
                if self._ops["arm"].enforce_position_limits:
                    target = self._kin.check(target)
                requested = vector(speed_limits, 6, "stream speed limits", positive=True)
                if type(timestamp_ns) is not int or timestamp_ns <= 0 or timestamp_ns > now_ns:
                    raise ConfigurationError("Stream timestamp must be a past monotonic_ns integer")
                if timestamp_ns <= stream.timestamp_ns:
                    raise ConfigurationError("Stream timestamps must strictly increase")
                if now_ns - timestamp_ns > stream.timeout_ns:
                    raise MotionTimeoutError("Joint stream sample is stale")
            except (ConfigurationError, MotionTimeoutError) as exc:
                reason = (exc if isinstance(exc, MotionTimeoutError)
                          else MotionAbortedError(f"Invalid joint stream update: {exc}"))
                try:
                    self._begin_stream_stop(reason, time.monotonic())
                except Exception as stop_exc:
                    self._fail(stop_exc)
                    raise self._fault from exc
                raise
            capped = self._cap_joint_velocity(requested)
            stream.positions = target.copy()
            stream.timestamp_ns = timestamp_ns
            stream.accepted_ns = time.monotonic_ns()
            stream.deadline_ns = timestamp_ns + stream.timeout_ns
            self._ops["arm"].vel = capped
            if self._recording_history is not None:
                self._recording_history["arm"].append(
                    (stream.accepted_ns, tuple(float(v) for v in stream.positions), timestamp_ns))
            if stream.direct and self.hardware.mode == "mit":
                return ()  # MIT position commands do not use PosVel speed caps.
            return tuple(name for name, limit, wanted in zip(JOINT_NAMES, capped, requested)
                         if limit < wanted)

    def start_gripper_stream(
            self, *, lower_rad, upper_rad, timeout=0.05,
            enforce_position_limits=True, direct=False) -> MotionHandle:
        """Reserve the gripper independently of arm motion for streaming.

        Bounds are motor angles, not semantic open/closed endpoints. Commands
        start at measured position. Updates clamp to this range by default; with
        ``enforce_position_limits=False``, the braking envelope expands to each
        finite target instead. The worker interpolates MIT position targets at
        the gripper velocity maximum with zero velocity feedforward unless
        ``direct=True``, which sends each accepted MIT position target on the
        next control tick without SDK interpolation.
        """
        if type(enforce_position_limits) is not bool:
            raise ConfigurationError("enforce_position_limits must be a boolean")
        if type(direct) is not bool:
            raise ConfigurationError("direct must be a boolean")
        lower, upper = vector([lower_rad, upper_rad], 2, "gripper stream bounds")
        if lower >= upper:
            raise ConfigurationError("Gripper stream lower_rad must be below upper_rad")
        timeout_ns = round(positive(timeout, "stream timeout") * 1_000_000_000)
        if timeout_ns < 1:
            raise ConfigurationError("Stream timeout must be at least one nanosecond")
        with self._lock:
            self._require_motion()
            if "gripper" in self._ops:
                raise BusyError("gripper is already moving or planning")
            if self._gripper is None:
                raise ConfigurationError("Hardware has no gripper")
            if enforce_position_limits and not lower <= self._gripper <= upper:
                raise ConfigurationError("Gripper feedback is outside stream bounds")
            if not enforce_position_limits:
                lower = min(lower, self._gripper)
                upper = max(upper, self._gripper)
            position = np.array([self._gripper])
            op = _Operation(
                MotionHandle(),
                self._gripper_vel.copy(),
                self._gripper_acc.copy(),
                bounds=(np.array([lower]), np.array([upper])),
                enforce_position_limits=enforce_position_limits,
            )
            self._gripper_stream = _JointStream(
                positions=position.copy(), command=position.copy(),
                last_step_time=time.monotonic(), timeout_ns=timeout_ns,
                deadline_ns=time.monotonic_ns() + timeout_ns,
                direct=direct,
            )
            self._ops["gripper"] = op
            self._gripper_stream_handle = op.handle
            return op.handle

    def start_gripper_jog(
            self, *, lower_rad, upper_rad, timeout=0.5,
            enforce_position_limits=False) -> MotionHandle:
        """Reserve the gripper for direct latest-target MIT commands."""
        return self.start_gripper_stream(
            lower_rad=lower_rad, upper_rad=upper_rad, timeout=timeout,
            enforce_position_limits=enforce_position_limits, direct=True,
        )

    def jog_joints(self, positions, *, timestamp_ns) -> tuple[str, ...]:
        """Atomically replace direct arm and gripper targets in motor radians.

        The first six positions are calibrated arm radians; the seventh is the
        gripper motor angle. Both jog reservations must already be active.
        The control worker sends the latest accepted target on its next tick.
        """
        target = vector(positions, 7, "jog positions")
        with self._lock:
            if (self._joint_stream is None or not self._joint_stream.direct
                    or self._gripper_stream is None or not self._gripper_stream.direct):
                raise BusyError("Start both joint and gripper jogs before commanding")
            constrained = self.update_joint_stream(
                target[:6], self._joint_vel, timestamp_ns=timestamp_ns
            )
            self.update_gripper_stream(target[6], timestamp_ns=timestamp_ns)
            return constrained

    def update_gripper_stream(self, position, *, timestamp_ns) -> None:
        """Replace the latest gripper angle under the stream's selected limit mode.

        Timestamps have the same monotonic freshness contract as joint streaming.
        Invalid updates brake only the gripper. An update never resumes a stopped
        stream; explicitly start a new stream after its hold is confirmed.
        """
        with self._lock:
            self._require_connection()
            stream = self._gripper_stream
            if stream is None:
                if self._gripper_stream_handle is not None and self._gripper_stream_handle.done:
                    self._gripper_stream_handle.result()
                raise BusyError("No active gripper stream; call start_gripper_stream()")
            now_ns = time.monotonic_ns()
            try:
                if now_ns > stream.deadline_ns:
                    raise MotionTimeoutError("Gripper stream watchdog expired")
                target = vector([position], 1, "gripper stream position")
                if type(timestamp_ns) is not int or timestamp_ns <= 0 or timestamp_ns > now_ns:
                    raise ConfigurationError("Stream timestamp must be a past monotonic_ns integer")
                if timestamp_ns <= stream.timestamp_ns:
                    raise ConfigurationError("Stream timestamps must strictly increase")
                if now_ns - timestamp_ns > stream.timeout_ns:
                    raise MotionTimeoutError("Gripper stream sample is stale")
            except (ConfigurationError, MotionTimeoutError) as exc:
                reason = (exc if isinstance(exc, MotionTimeoutError)
                          else MotionAbortedError(f"Invalid gripper stream update: {exc}"))
                try:
                    self._begin_stream_stop(reason, time.monotonic(), "gripper")
                except Exception as stop_exc:
                    self._fail(stop_exc)
                    raise self._fault from exc
                raise
            op = self._ops["gripper"]
            lower, upper = op.bounds
            if op.enforce_position_limits:
                stream.positions = np.clip(target, lower, upper)
            else:
                op.bounds = (np.minimum(lower, target), np.maximum(upper, target))
                stream.positions = target.copy()
            stream.timestamp_ns = timestamp_ns
            stream.accepted_ns = time.monotonic_ns()
            stream.deadline_ns = timestamp_ns + stream.timeout_ns
            if self._recording_history is not None:
                self._recording_history["gripper"].append(
                    (stream.accepted_ns, tuple(float(v) for v in stream.positions), timestamp_ns))

    def _begin_stream_stop(self, reason, now, subsystem="arm"):
        attribute = "_joint_stream" if subsystem == "arm" else "_gripper_stream"
        if getattr(self, attribute) is not None:
            self._start_stop(subsystem, self._ops[subsystem], reason, now)
            setattr(self, attribute, None)

    def stop_joint_stream(self, *, wait=True):
        """Brake the arm stream; wait=False initiates stopping without waiting for hold."""
        self._stop_stream("arm", wait)

    def stop_gripper_stream(self, *, wait=True):
        """Brake only the gripper stream, optionally waiting for enabled hold."""
        self._stop_stream("gripper", wait)

    def _stop_stream(self, subsystem, wait):
        if type(wait) is not bool:
            raise ConfigurationError("wait must be a boolean")
        with self._lock:
            self._require_connection()
            try:
                self._begin_stream_stop(MotionAbortedError(f"{subsystem} stream stopped"),
                                        time.monotonic(), subsystem)
            except Exception as exc:
                self._fail(exc)
                raise self._fault
            handle = self._stream_handle if subsystem == "arm" else self._gripper_stream_handle
        if wait and handle is not None:
            try:
                handle.result()
            except (MotionAbortedError, MotionTimeoutError):
                pass  # Expected stop/expiry; a braking failure is latched below.
        with self._lock:
            self._require_connection()

    def _submit(self, subsystem, planner, vel, acc, wait, timeout, *,
                gripper_bounds="calibration", cancel_event=None,
                contact_close=False):
        if type(wait) is not bool:
            raise ConfigurationError("wait must be a boolean")
        if cancel_event is not None and not isinstance(
                cancel_event, threading.Event):
            raise ConfigurationError("cancel_event must be a threading.Event")
        if timeout is not None:
            timeout = positive(timeout, "timeout")
        with self._lock:
            self._require_motion()
            if cancel_event is not None and cancel_event.is_set():
                raise MotionAbortedError("Motion was cancelled before planning")
            if subsystem in self._ops:
                raise BusyError(f"{subsystem} is already moving or planning")
            if subsystem == "arm":
                # Recheck under the reservation lock in case another thread
                # lowered a PID velocity cap after the caller read defaults.
                vel[:] = self._cap_joint_velocity(vel)
            if subsystem == "gripper" and self._gripper is None:
                raise ConfigurationError("Hardware has no gripper")
            start = (self._measured+self._calibration.offsets if subsystem == "arm"
                     else np.array([self._gripper]))
            kin = self._snapshot_kinematics()
            bounds = None
            if subsystem == "gripper":
                # Snapshot this motion's travel bounds for timeout/abort braking.
                # Absolute moves use teleop limits; percentage moves use their
                # semantic calibration endpoints.
                if gripper_bounds == "teleop" and self._teleop_gripper_limits is not None:
                    limits = self._teleop_gripper_limits
                    bounds = (np.array([limits["lower_rad"]]), np.array([limits["upper_rad"]]))
                elif gripper_bounds == "recovery" and self._teleop_gripper_limits is not None:
                    # Recovery is the sole operation allowed to begin outside
                    # the taught range. Its stop envelope includes the measured
                    # starting pose and the whole valid range, so an abort never
                    # asks braking_path() to brake against an already-crossed
                    # software boundary.
                    limits = self._teleop_gripper_limits
                    bounds = (np.array([min(limits["lower_rad"], start[0])]),
                              np.array([max(limits["upper_rad"], start[0])]))
                elif gripper_bounds == "calibration" and self._calibration.gripper_open is not None:
                    lower, upper = sorted((self._calibration.gripper_open,
                                           self._calibration.gripper_closed))
                    bounds = (np.array([lower]), np.array([upper]))
            op = _Operation(
                MotionHandle(), vel, acc, bounds=bounds,
                contact_close=contact_close,
            )
            self._ops[subsystem] = op
            if cancel_event is not None and cancel_event.is_set():
                del self._ops[subsystem]
                error = MotionAbortedError(
                    "Motion was cancelled before planning"
                )
                op.handle._finish(MotionStatus.ABORTED, error)
                raise error
            kin.cancelled = lambda: (
                op.handle.done
                or (cancel_event is not None and cancel_event.is_set())
            )
        try:
            path = planner(start.copy(), kin)
            with self._lock:
                if cancel_event is not None and cancel_event.is_set():
                    if self._ops.get(subsystem) is op:
                        del self._ops[subsystem]
                        op.handle._finish(
                            MotionStatus.ABORTED,
                            MotionAbortedError("Motion planning was cancelled"),
                        )
                    op.handle.result()
                if self._ops.get(subsystem) is not op:
                    op.handle.result()  # Propagate abort/close/fault during planning.
                    raise MotionAbortedError("Planning was cancelled")
                self._require_connection()
                current = (self._measured+self._calibration.offsets if subsystem == "arm"
                           else np.array([self._gripper]))
                if np.max(abs(current-start)) > self._position_tolerance:
                    raise MotionError("Arm moved during planning; resubmit from the new position")
                op.path = path
                op.started = time.monotonic()
                op.deadline = op.started + (timeout if timeout is not None else max(5., 2*path.duration+5))
        except Exception as exc:
            with self._lock:
                if self._ops.get(subsystem) is op:
                    del self._ops[subsystem]
                    op.handle._finish(MotionStatus.FAILED, exc)
                elif op.handle.done:
                    op.handle.result()
            raise
        if wait:
            op.handle.result()
        return op.handle

    def move_to_joint(self, joints, *, velocity_percent=100,
                      acceleration_percent=100, wait=True, timeout=None,
                      cancel_event=None):
        """Move to absolute joints at percentages of the constructor joint maxima."""
        target = vector(joints, 6, "joints")
        vel, acc = self._rates(velocity_percent, acceleration_percent)

        def plan(start, kin):
            kin.check(start)
            kin.check(target)
            return minimum_jerk(start, target, vel, acc)

        return self._submit(
            "arm", plan, vel, acc, wait, timeout,
            cancel_event=cancel_event,
        )

    def move_joint(self, joint_name, angle_deg, *, velocity_percent=100,
                   acceleration_percent=100, wait=True, timeout=None):
        """Rotate one joint by degrees; rate arguments are percentages, not radians."""
        if joint_name not in JOINT_NAMES:
            raise ConfigurationError("joint_name must be joint1 through joint6")
        angle = float(vector([angle_deg], 1, "angle_deg")[0]) * np.pi/180
        vel, acc = self._rates(velocity_percent, acceleration_percent)

        def plan(start, kin):
            target = start.copy()
            target[JOINT_NAMES.index(joint_name)] += angle
            kin.check(start)
            kin.check(target)
            return minimum_jerk(start, target, vel, acc)

        return self._submit("arm", plan, vel, acc, wait, timeout)

    def move_trajectory(self, waypoints, *, velocity_percent=100,
                        acceleration_percent=100, wait=True, timeout=None,
                        cancel_event=None):
        """Blend joint waypoints at percentages of the constructor joint maxima."""
        try:
            points = [vector(point, 6, "waypoint") for point in waypoints]
        except TypeError as exc:
            raise ConfigurationError("waypoints must be a sequence of six-joint positions") from exc
        if not points:
            raise ConfigurationError("At least one waypoint is required")
        vel, acc = self._rates(velocity_percent, acceleration_percent)

        def plan(start, kin):
            kin.check(start)
            for p in points:
                kin.check(p)
            return waypoint_path(start, points, vel, acc, kin.calibration.lower, kin.calibration.upper)

        return self._submit(
            "arm", plan, vel, acc, wait, timeout,
            cancel_event=cancel_event,
        )

    def move_timed_trajectory(self, waypoints, times, velocities=None,
                              accelerations=None, *, wait=True, timeout=None,
                              cancel_event=None, enforce_rate_limits=True):
        """Execute an already timed joint path without re-blending waypoints."""
        if type(enforce_rate_limits) is not bool:
            raise ConfigurationError("enforce_rate_limits must be a boolean")
        vel, acc = self._rates()

        def plan(start, kin):
            kin.check(start)
            return timed_waypoint_path(
                start,
                waypoints,
                times,
                velocities,
                accelerations,
                vel,
                acc,
                kin.calibration.lower,
                kin.calibration.upper,
                enforce_rate_limits=enforce_rate_limits,
            )

        return self._submit(
            "arm", plan, vel, acc, wait, timeout,
            cancel_event=cancel_event,
        )

    def sample_timed_trajectory(self, waypoints, times, velocities=None,
                                accelerations=None, period=0.02):
        """Validate and sample the exact path used by timed execution."""
        period = positive(period, "sample period")
        with self._lock:
            self._require_connection()
            start = self._measured + self._calibration.offsets
            kin = self._snapshot_kinematics()
            vel, acc = self._rates()
            vel = self._cap_joint_velocity(vel)
        path = timed_waypoint_path(
            start,
            waypoints,
            times,
            velocities,
            accelerations,
            vel,
            acc,
            kin.calibration.lower,
            kin.calibration.upper,
        )
        sample_times = np.r_[np.arange(0, path.duration, period), path.duration]
        return tuple(tuple(float(value) for value in path.sample(t)[0])
                     for t in sample_times)

    def _cartesian(self, target_fn, velocity_percent, acceleration_percent,
                   angular_velocity_percent, angular_acceleration_percent, wait, timeout):
        tv = float(percentage_rates(self._tcp_vel, velocity_percent, "velocity_percent")[0])
        ta = float(percentage_rates(self._tcp_acc, acceleration_percent, "acceleration_percent")[0])
        av = float(percentage_rates(self._angular_vel,
            velocity_percent if angular_velocity_percent is None else angular_velocity_percent,
            "angular_velocity_percent")[0])
        aa = float(percentage_rates(self._angular_acc,
            acceleration_percent if angular_acceleration_percent is None else angular_acceleration_percent,
            "angular_acceleration_percent")[0])
        vel, acc = self._rates()

        def plan(start, kin):
            kin.check(start)
            return kin.cartesian_path(start, target_fn(kin.fk(start)), tv, ta, av, aa, vel, acc)

        return self._submit("arm", plan, vel, acc, wait, timeout)

    def move_to_pose(self, x, y, z, roll, pitch, yaw, *, velocity_percent=100,
                     acceleration_percent=100, angular_velocity_percent=None,
                     angular_acceleration_percent=None, wait=True, timeout=None):
        """Scale linear/angular TCP maxima; angular percentages default to linear ones."""
        target = transform(Pose(x, y, z, roll, pitch, yaw))
        return self._cartesian(lambda _: target, velocity_percent, acceleration_percent,
                               angular_velocity_percent, angular_acceleration_percent, wait, timeout)

    def move_translate(self, x, y, z, *, velocity_percent=100, acceleration_percent=100,
                       frame="base", wait=True, timeout=None):
        """Translate in metres, using percentages of tcp_vel and tcp_acc."""
        delta = vector([x, y, z], 3, "translation")
        self._check_frame(frame)

        def target(current):
            offset = delta if frame == "base" else current.rotation @ delta
            return pin.SE3(current.rotation, current.translation+offset)

        return self._cartesian(target, velocity_percent, acceleration_percent, None, None, wait, timeout)

    def move_rotate(self, roll, pitch, yaw, *, velocity_percent=100, acceleration_percent=100,
                    frame="base", wait=True, timeout=None):
        """Rotate in radians, using percentages of angular_vel and angular_acc."""
        angles = vector([roll, pitch, yaw], 3, "rotation")
        self._check_frame(frame)
        delta = pin.rpy.rpyToMatrix(*angles)

        def target(current):
            rotation = delta @ current.rotation if frame == "base" else current.rotation @ delta
            return pin.SE3(rotation, current.translation)

        return self._cartesian(target, velocity_percent, acceleration_percent, None, None, wait, timeout)

    @staticmethod
    def _check_frame(frame):
        if frame not in ("base", "tool"):
            raise ConfigurationError("frame must be base or tool")

    def control_gripper(self, open, percentage=100, *, velocity_percent=100,
                        acceleration_percent=100, wait=True, timeout=None):
        """Move by travel percentage; stable contact can complete a close early."""
        if type(open) is not bool:
            raise ConfigurationError("open must be True or False")
        percentage = float(vector([percentage], 1, "percentage")[0])
        if not 0 <= percentage <= 100:
            raise ConfigurationError("percentage must be between 0 and 100")
        vel = percentage_rates(self._gripper_vel, velocity_percent, "velocity_percent")
        acc = percentage_rates(self._gripper_acc, acceleration_percent, "acceleration_percent")

        def plan(start, kin):
            c = kin.calibration
            if c.gripper_open is None:
                raise ConfigurationError("Load calibrated gripper endpoints before percentage control")
            lower, upper = sorted((c.gripper_open, c.gripper_closed))
            if not lower-1e-9 <= start[0] <= upper+1e-9:
                raise ConfigurationError("Gripper feedback is outside calibrated endpoints")
            endpoint = c.gripper_open if open else c.gripper_closed
            target = start+(endpoint-start)*percentage/100
            return minimum_jerk(start, target, vel, acc)

        return self._submit(
            "gripper", plan, vel, acc, wait, timeout,
            contact_close=not open,
        )

    def move_gripper_to_position(self, position_rad, *, velocity_percent=100,
                                 acceleration_percent=100, wait=True, timeout=None):
        """Move the gripper to an absolute motor angle within loaded travel bounds."""
        target = vector([position_rad], 1, "gripper position")
        vel = percentage_rates(self._gripper_vel, velocity_percent, "velocity_percent")
        acc = percentage_rates(self._gripper_acc, acceleration_percent, "acceleration_percent")

        def plan(start, kin):
            bounds = self.get_gripper_limits()
            if bounds is None:
                raise ConfigurationError("Load gripper travel bounds before absolute control")
            lower, upper = bounds["lower_rad"], bounds["upper_rad"]
            if not lower <= target[0] <= upper:
                raise ConfigurationError("Gripper target is outside loaded travel bounds")
            if not lower <= start[0] <= upper:
                raise ConfigurationError("Gripper feedback is outside loaded travel bounds")
            return minimum_jerk(start, target, vel, acc)

        return self._submit("gripper", plan, vel, acc, wait, timeout,
                            gripper_bounds="teleop")

    def recover_gripper_to_position(self, position_rad, *, velocity_percent=100,
                                    acceleration_percent=100, wait=True, timeout=None):
        """Move inward to a valid loaded angle when feedback starts out of bounds.

        Unlike normal absolute control, the measured starting angle may be
        outside the loaded travel range. The target must still be inside that
        range. This is intended for an explicit operator-requested recovery,
        not normal gripper control.
        """
        target = vector([position_rad], 1, "gripper recovery position")
        vel = percentage_rates(self._gripper_vel, velocity_percent, "velocity_percent")
        acc = percentage_rates(self._gripper_acc, acceleration_percent, "acceleration_percent")

        def plan(start, kin):
            bounds = self.get_gripper_limits()
            if bounds is None:
                raise ConfigurationError("Load gripper travel bounds before recovery")
            if not bounds["lower_rad"] <= target[0] <= bounds["upper_rad"]:
                raise ConfigurationError("Gripper recovery target is outside loaded travel bounds")
            return minimum_jerk(start, target, vel, acc)

        return self._submit("gripper", plan, vel, acc, wait, timeout,
                            gripper_bounds="recovery")

    def stop_gripper_motion(self, *, wait=True):
        """Brake any gripper stream or planned move without stopping the arm."""
        if type(wait) is not bool:
            raise ConfigurationError("wait must be a boolean")
        handle = None
        with self._lock:
            self._require_connection()
            op = self._ops.get("gripper")
            if op is None:
                return
            try:
                if self._gripper_stream is not None:
                    self._begin_stream_stop(
                        MotionAbortedError("Gripper motion stopped"), time.monotonic(), "gripper")
                elif op.path is None:
                    del self._ops["gripper"]
                    op.handle._finish(MotionStatus.ABORTED,
                                      MotionAbortedError("Gripper planning stopped"))
                else:
                    self._start_stop("gripper", op,
                                     MotionAbortedError("Gripper motion stopped; position held"),
                                     time.monotonic())
                handle = op.handle
            except Exception as exc:
                self._fail(exc)
                raise self._fault
        if wait and handle is not None:
            try:
                handle.result()
            except (MotionAbortedError, MotionTimeoutError, StopLimitError):
                pass
        with self._lock:
            self._require_connection()

    def _start_stop(self, name, op, reason, now):
        if op.stop_error is not None:
            return
        if name == "arm":
            q, velocity = self._measured+self._calibration.offsets, self._velocity
            lower, upper = self._calibration.lower, self._calibration.upper
        else:
            q, velocity = np.array([self._gripper]), np.array([self._gripper_velocity])
            if op.bounds is None:
                raise ConfigurationError("Gripper motion has no stop bounds")
            lower, upper = op.bounds
        try:
            op.path = braking_path(q, velocity, op.acc, lower, upper)
        except StopLimitError as exc:
            # The planned deceleration cannot fit. Cancel further travel and
            # command the measured position with torque enabled. This fallback
            # does not promise the configured acceleration; settling is still
            # checked by the worker before the handle reports the limit error.
            op.path = minimum_jerk(q, q, op.vel, op.acc)
            reason = exc
        # Braking starts from measured velocity, which can exceed the active
        # percentage. It must never raise the controller cap above session maxima.
        op.vel = (self._cap_joint_velocity(np.maximum(op.vel, abs(velocity))) if name == "arm"
                  else np.minimum(self._gripper_vel, np.maximum(op.vel, abs(velocity))))
        op.started = now
        op.deadline = now+op.path.duration+5
        op.settled = None
        op.stop_samples.clear()
        op.stop_error = reason
        op.handle._stopping()

    def _completion_position_tolerance(self, name):
        return self._gripper_position_tolerance if name == "gripper" else self._position_tolerance

    def _stop_settling(self, name, op, current, target, now):
        """Check position and excursion over a full window after braking ends.

        Differencing adjacent quantized positions magnifies encoder noise at
        high loop rates. Use peak-to-peak excursion for stop confirmation;
        unlike endpoint averaging this cannot cancel out oscillations. The
        instantaneous velocity estimate still drives the braking trajectory.
        """
        samples = op.stop_samples
        if samples and now - samples[-1][0] > self._settle_time:
            samples.clear()  # A polling gap cannot establish a continuous hold.
        samples.append((now, current.copy()))
        cutoff = now - self._settle_time
        # Retain one sample at/before the boundary to cover the whole window.
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        positions = np.array([position for _, position in samples])
        errors = np.max(abs(positions - target), axis=0)
        # Use the configured window, not a larger interval between sparse reads,
        # so low loop rates never increase the allowed displacement.
        motion = np.ptp(positions, axis=0) / self._settle_time
        observed = now - samples[0][0]
        settled = (observed >= self._settle_time and
                   np.max(errors) <= self._completion_position_tolerance(name) and
                   np.max(motion) <= self._velocity_tolerance)
        return settled, errors, motion, observed

    def _stop_timeout(self, name, op, errors, motion, observed, speed, current, target):
        names = JOINT_NAMES if name == "arm" else ("gripper",)
        position_index = int(np.argmax(errors))
        motion_index = int(np.argmax(motion))
        speed_index = int(np.argmax(abs(speed)))
        return MotionTimeoutError(
            f"{name} stopping did not settle; hold could not be confirmed: "
            f"position error {names[position_index]}={errors[position_index]:.6f} rad "
            f"(limit {self._completion_position_tolerance(name):.6f}; "
            f"measured {current[position_index]:.6f}, target {target[position_index]:.6f}); "
            f"window motion {names[motion_index]}={motion[motion_index]:.6f} rad/s "
            f"(limit {self._velocity_tolerance:.6f}); "
            f"observed {observed:.3f}/{self._settle_time:.3f} s; "
            f"raw speed {names[speed_index]}={abs(speed[speed_index]):.6f} rad/s; "
            f"stop cause: {op.stop_error}. Close/reconnect before retrying"
        )

    def abort(self):
        """Stop all motion and wait for enabled hold, including a stop-limit fallback."""
        handles = []
        with self._lock:
            self._require_connection()
            if self._hand_drag:
                self.set_hand_drag_mode(False)
                return
            try:
                self._begin_stream_stop(MotionAbortedError("Joint stream aborted"), time.monotonic())
                self._begin_stream_stop(MotionAbortedError("Gripper stream aborted"),
                                        time.monotonic(), "gripper")
                for name, op in list(self._ops.items()):
                    if op.path is None:
                        del self._ops[name]
                        op.handle._finish(MotionStatus.ABORTED, MotionAbortedError("Planning aborted"))
                    else:
                        self._start_stop(name, op, MotionAbortedError("Motion aborted; position held"), time.monotonic())
                        handles.append(op.handle)
            except Exception as exc:
                self._fail(exc)
                raise self._fault
        for handle in handles:
            try:
                handle.result()
            except (MotionAbortedError, StopLimitError):
                # StopLimitError is delivered only after the fallback hold has
                # settled. The original handle retains that diagnostic.
                pass
            except MotionTimeoutError:
                if handle not in (self._stream_handle, self._gripper_stream_handle):
                    raise
        with self._lock:
            self._require_connection()

    def _validate_gripper_feedback(self, value):
        if self.hardware.gripper_name is None:
            return None
        if value is None:
            raise ConnectionError("Missing gripper feedback")
        try:
            return float(vector([value], 1, "gripper feedback")[0])
        except ConfigurationError as exc:
            raise ConnectionError("Invalid gripper feedback") from exc

    @staticmethod
    def _validate_arm_feedback(value):
        try:
            return vector(value, 6, "motor feedback")
        except ConfigurationError as exc:
            raise ConnectionError("Missing or invalid arm feedback") from exc

    def _send(
        self,
        q,
        velocity,
        vlim,
        gripper,
        gripper_velocity,
        *,
        arm_kp=None,
        arm_kd=None,
    ):
        if self._passive:
            raise ConfigurationError("Motion commands are disabled in feedback-only mode")
        # Enforce caps at the I/O boundary as well as in planning, including
        # startup, idle hold, fault hold, and abort after noisy feedback.
        vlim = self._cap_joint_velocity(vlim)
        velocity = np.clip(velocity, -vlim, vlim)
        gripper_velocity = float(np.clip(gripper_velocity, -self._gripper_vel[0], self._gripper_vel[0]))
        gravity_active = self.hardware.mode == "mit" or self._hand_drag
        tau = (
            self._kin.gravity(self._measured + self._calibration.offsets)
            * self.hardware.gravity_scale
            if self._gravity_ff and gravity_active
            else np.zeros(6)
        )
        started_ns = time.monotonic_ns()
        arguments = (
            q - self._calibration.offsets,
            velocity,
            vlim,
            gripper,
            gripper_velocity,
            tau,
        )
        if arm_kp is None and arm_kd is None:
            self._backend.send(*arguments)
        else:
            self._backend.send(*arguments, arm_kp, arm_kd)
        self._last_command = (tuple(float(v) for v in q) + (gripper,),
                              started_ns, time.monotonic_ns())
        if self._recording_history is not None:
            positions, started, finished = self._last_command
            self._recording_history["applied"].append((finished, positions, started))

    def _tick(self):
        q, gripper = self._backend.read()
        self._feedback_timestamp_ns = time.monotonic_ns()
        now = time.monotonic()
        q = self._validate_arm_feedback(q)
        gripper = self._validate_gripper_feedback(gripper)
        dt = now-self._feedback_time
        if dt > 0:
            self._velocity = (q-self._measured)/dt
            if gripper is not None:
                self._gripper_velocity = (gripper-self._gripper)/dt
        self._measured, self._gripper, self._feedback_time = q, gripper, now
        if self._recording_history is not None:
            self._recording_history["feedback"].append((
                self._feedback_timestamp_ns,
                tuple(float(v) for v in q + self._calibration.offsets) + (gripper,),
                tuple(float(v) for v in self._velocity) + (self._gripper_velocity,),
            ))
        if self._passive:
            return
        if self._hand_drag:
            elapsed = time.monotonic() - self._hand_drag_started
            duration = self.hardware.gravity_transition_duration
            ratio = float(np.clip(elapsed / duration, 0.0, 1.0))
            blend = ratio * ratio * (3.0 - 2.0 * ratio)
            current = q + self._calibration.offsets
            self._kin.check(current)
            target = self._hand_drag_start + blend * (
                current - self._hand_drag_start
            )
            kp = self._normal_mit_kp + blend * (
                self.hardware.gravity_kp - self._normal_mit_kp
            )
            kd = self._normal_mit_kd + blend * (
                self.hardware.gravity_kd - self._normal_mit_kd
            )
            gripper_target = self._hold.get("gripper")
            self._send(
                target,
                np.zeros(6),
                self._joint_vel,
                None if gripper_target is None else float(gripper_target[0]),
                0.0,
                arm_kp=kp,
                arm_kd=kd,
            )
            return
        if self._joint_stream is not None and time.monotonic_ns() > self._joint_stream.deadline_ns:
            self._begin_stream_stop(MotionTimeoutError("Joint stream watchdog expired"), now)
        if self._gripper_stream is not None and time.monotonic_ns() > self._gripper_stream.deadline_ns:
            self._begin_stream_stop(MotionTimeoutError("Gripper stream watchdog expired"), now, "gripper")
        current = {"arm": q+self._calibration.offsets}
        speeds = {"arm": self._velocity}
        if gripper is not None:
            current["gripper"] = np.array([gripper])
            speeds["gripper"] = np.array([self._gripper_velocity])
        targets = {name: value.copy() for name, value in self._hold.items()}
        velocities = {name: np.zeros_like(value) for name, value in targets.items()}
        vlim = self._joint_vel
        completions = []
        for name, op in list(self._ops.items()):
            stream = self._joint_stream if name == "arm" else self._gripper_stream
            if stream is not None:
                if name == "arm":
                    vlim = self._cap_joint_velocity(op.vel)
                if stream.direct:
                    stream.command = stream.positions.copy()
                else:
                    max_step = (vlim if name == "arm" else op.vel) * max(0.0, now - stream.last_step_time)
                    stream.command += np.clip(stream.positions - stream.command, -max_step, max_step)
                stream.last_step_time = now
                targets[name] = stream.command.copy()
                continue
            if op.path is None:
                continue
            if now >= op.deadline and op.stop_error is None:
                self._start_stop(name, op, MotionTimeoutError("Motion timed out; stopped and held"), now)
            elapsed = now-op.started
            targets[name], velocities[name], _ = op.path.sample(elapsed)
            if name == "arm":
                vlim = op.vel
            if elapsed >= op.path.duration:
                velocities[name] = np.zeros_like(velocities[name])
                if op.stop_error is not None:
                    settled, errors, motion, observed = self._stop_settling(
                        name, op, current[name], targets[name], now)
                    contact = (
                        name == "gripper"
                        and op.contact_close
                        and isinstance(op.stop_error, MotionTimeoutError)
                        and observed >= self._settle_time
                        and np.max(motion) <= self._velocity_tolerance
                    )
                    if settled or contact:
                        # Hold a stable partial close when an object blocks
                        # the jaws; only closing commands may use this path.
                        targets[name] = current[name].copy()
                        if contact:
                            op.stop_error = None
                        completions.append((name, op))
                    elif now >= op.deadline:
                        raise self._stop_timeout(name, op, errors, motion, observed, speeds[name],
                                                 current[name], targets[name])
                    continue
                settled = (np.max(abs(current[name]-targets[name])) <= self._completion_position_tolerance(name) and
                           np.max(abs(speeds[name])) <= self._velocity_tolerance)
                if not settled:
                    op.settled = None
                elif op.settled is None:
                    op.settled = now
                elif now-op.settled >= self._settle_time:
                    completions.append((name, op))
        self._send(targets["arm"], velocities["arm"], vlim,
                   None if gripper is None else float(targets["gripper"][0]),
                   0.0 if gripper is None else float(velocities["gripper"][0]))
        # A failed final send must fail the handle, never complete it successfully.
        for name, op in completions:
            self._hold[name] = targets[name].copy()
            del self._ops[name]
            status = (MotionStatus.ABORTED if isinstance(op.stop_error, MotionAbortedError)
                      else MotionStatus.FAILED if op.stop_error else MotionStatus.SUCCEEDED)
            op.handle._finish(status, op.stop_error)

    def _fail(self, error):
        self._fault = error if isinstance(error, SDKError) else ConnectionError(f"Control loop failed: {error}")
        self._joint_stream = None
        self._gripper_stream = None
        self._stop.set()
        # Best effort only: an error remains latched even if this write succeeds.
        if not self._passive:
            try:
                self._send(self._measured+self._calibration.offsets, np.zeros(6), self._joint_vel,
                           self._gripper, 0.)
            except Exception:
                pass
        for op in self._ops.values():
            op.handle._finish(MotionStatus.FAILED, self._fault)
        self._ops.clear()

    def _run(self):
        while not self._stop.is_set():
            started = time.monotonic()
            with self._lock:
                if self._stop.is_set():
                    break
                try:
                    self._tick()
                except Exception as exc:
                    self._fail(exc)
            # Event.wait(0) does not yield. After an I/O overrun, immediately
            # reacquiring _lock can starve get_joints(), stream updates and
            # abort() for many cycles. Give waiting callers a scheduling turn
            # even when the requested control period cannot be met.
            remaining = self._period - (time.monotonic() - started)
            self._stop.wait(remaining if remaining > 0 else .001)

    move_trajactory = move_trajectory
    laod_calibtation = load_calibration
    calcilate_inverse_kinematics = calculate_inverse_kinematics
