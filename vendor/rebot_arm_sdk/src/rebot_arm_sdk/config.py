from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .errors import ConfigurationError

JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))


def vector(value, size: int, label: str, *, positive=False) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
        if raw.dtype.kind == "b" or any(isinstance(v, (bool, np.bool_)) for v in raw.flat):
            raise ValueError("boolean is not a number here")
        out = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ConfigurationError(f"{label} must contain numbers") from exc
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ConfigurationError(f"{label} must contain exactly {size} finite numbers")
    if positive and np.any(out <= 0):
        raise ConfigurationError(f"{label} must be positive")
    return out.copy()


def limits(value, size: int, label: str) -> np.ndarray:
    if np.isscalar(value):
        value = [value] * size
    return vector(value, size, label, positive=True)


def positive(value, label: str) -> float:
    return float(limits(value, 1, label)[0])


def percentage_rates(maximum, percentage, label: str) -> np.ndarray:
    """Scale a constructor maximum; moving rates require 0 < percent <= 100."""
    maximum = np.atleast_1d(maximum)
    percent = limits(percentage, len(maximum), label)
    if np.any(percent > 100):
        raise ConfigurationError(f"{label} must be greater than 0 and at most 100")
    return maximum * (percent / 100.)


def read_yaml(path, *, versioned=False) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, TypeError) as exc:
        raise ConfigurationError(f"Cannot load YAML {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError("YAML must contain a mapping")
    if versioned and (type(data.get("version")) is not int or data["version"] != 1):
        raise ConfigurationError("Expected YAML version: 1")
    return data


def fields(data, allowed, label):
    if not isinstance(data, dict) or set(data) - set(allowed):
        raise ConfigurationError(f"Invalid fields in {label}; allowed: {sorted(allowed)}")


@dataclass
class TeleopConfig:
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    gripper: dict[str, float] | None = None

    @classmethod
    def load(cls, path):
        data = read_yaml(path, versioned=True)
        fields(data, {"version", "joints", "gripper"}, "teleoperation config")
        joints = data.get("joints")
        fields(joints, JOINT_NAMES, "teleoperation joints")
        if set(joints) != set(JOINT_NAMES):
            raise ConfigurationError("Teleoperation config must contain joint1 through joint6")
        keys = {"lower_rad", "upper_rad", "max_velocity_rad_s"}
        rows = []
        for name in JOINT_NAMES:
            values = joints[name]
            fields(values, keys, name)
            if set(values) != keys:
                raise ConfigurationError(f"{name} requires {', '.join(sorted(keys))}")
            rows.append(vector([values["lower_rad"], values["upper_rad"],
                                values["max_velocity_rad_s"]], 3, name))
        lower, upper, velocity = np.array(rows).T
        if np.any(lower >= upper):
            raise ConfigurationError("Each joint lower bound must be below its upper bound")
        if np.any(velocity <= 0):
            raise ConfigurationError("Each max_velocity_rad_s must be positive")
        gripper = None
        if "gripper" in data:
            values = data["gripper"]
            digital_keys = {"open_position_rad", "closed_position_rad", "leader_switch_rad"}
            fields(values, keys | digital_keys, "gripper")
            if set(values) not in (keys, keys | digital_keys):
                raise ConfigurationError(
                    "gripper requires lower_rad, upper_rad, max_velocity_rad_s and either "
                    "all or none of open_position_rad, closed_position_rad, leader_switch_rad"
                )
            lo, hi, speed = vector([values["lower_rad"], values["upper_rad"],
                                    values["max_velocity_rad_s"]], 3, "gripper")
            if lo >= hi:
                raise ConfigurationError("Gripper lower_rad must be below upper_rad")
            if speed <= 0:
                raise ConfigurationError("Gripper max_velocity_rad_s must be positive")
            gripper = dict(lower_rad=float(lo), upper_rad=float(hi), max_velocity_rad_s=float(speed))
            if digital_keys <= set(values):
                opened, closed, switch = vector(
                    [values["open_position_rad"], values["closed_position_rad"],
                     values["leader_switch_rad"]], 3, "digital gripper")
                if abs(opened-closed) < .01:
                    raise ConfigurationError(
                        "Digital gripper open and closed positions must differ by at least 0.01 rad")
                expected_lo, expected_hi = sorted((float(opened), float(closed)))
                if abs(float(lo)-expected_lo) > 1e-9 or abs(float(hi)-expected_hi) > 1e-9:
                    raise ConfigurationError(
                        "Digital gripper lower_rad/upper_rad must match its closed/open endpoints")
                gripper.update(open_position_rad=float(opened),
                               closed_position_rad=float(closed),
                               leader_switch_rad=float(switch))
        return cls(lower.copy(), upper.copy(), velocity.copy(), gripper)


@dataclass
class HardwareConfig:
    path: Path
    urdf: Path
    frame: str
    mode: str
    channel: str
    rate: float
    joints: dict
    gripper_name: str | None
    gravity_scale: np.ndarray
    gravity_kp: np.ndarray
    gravity_kd: np.ndarray
    gravity_transition_duration: float

    @classmethod
    def load(cls, path=None):
        import reBotArm_control_py

        root = Path(reBotArm_control_py.__file__).resolve().parent.parent
        cfg_dir = root / "config"
        if path is None:
            name = read_yaml(cfg_dir / "rebotarm.yaml").get("hardware_yaml")
            if not isinstance(name, str) or not name:
                raise ConfigurationError("Global config needs hardware_yaml")
            path = cfg_dir / name
        else:
            path = Path(path).expanduser()
            if not path.exists() and not path.is_absolute():
                path = cfg_dir / path
        path = Path(path).resolve()
        data = read_yaml(path)
        try:
            fields(data["groups"], {"arm", "gripper"}, "hardware groups")
            if data["groups"]["arm"]["joints"] != list(JOINT_NAMES):
                raise ConfigurationError("arm must contain joint1 through joint6 in order")
            grip = data["groups"].get("gripper", {}).get("joints", [])
            if len(grip) > 1:
                raise ConfigurationError("B601 supports one gripper actuator")
            if set(grip) & set(JOINT_NAMES):
                raise ConfigurationError("Gripper and arm groups must not share an actuator")
            joint_list = data["joints"]
            joints = {j["name"]: deepcopy(j) for j in joint_list}
            expected = set(JOINT_NAMES) | set(grip)
            if set(joints) != expected or len(joints) != len(joint_list):
                raise ConfigurationError("Hardware joints must match arm and gripper groups")
            if any(j["vendor"] not in ("damiao", "robstride") for j in joints.values()):
                raise ConfigurationError("Only B601 DM and RS motors are supported")
            mode = data.get("arm_control_mode", "posvel")
            if mode not in ("mit", "posvel"):
                raise ConfigurationError("arm_control_mode must be mit or posvel")
            urdf = Path(data["urdf_path"])
            if not urdf.is_absolute():
                local = path.parent / urdf
                urdf = local if local.exists() else root / urdf
            if not urdf.is_file():
                raise ConfigurationError(f"URDF does not exist: {urdf}")
            gravity = data.get("gravity_compensation", {})
            if not isinstance(gravity, dict):
                raise ConfigurationError(
                    "gravity_compensation must be a mapping"
                )
            scale = vector(
                gravity.get("tau_scale", [1] * 6), 6, "tau_scale"
            )
            gravity_kp = limits(gravity.get("kp", 2.0), 6, "gravity kp")
            gravity_kd = limits(gravity.get("kd", 1.0), 6, "gravity kd")
            transition = positive(
                gravity.get("transition_duration", 0.5),
                "gravity transition_duration",
            )
            return cls(path, urdf.resolve(), str(data["end_effector_frame"]), mode,
                       str(data["channel"]), positive(data.get("rate", 500), "rate"),
                       joints, grip[0] if grip else None, scale, gravity_kp,
                       gravity_kd, transition)
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ConfigurationError):
                raise
            raise ConfigurationError(f"Invalid hardware YAML: {exc}") from exc


@dataclass
class Calibration:
    offsets: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    tcp_xyz: np.ndarray
    tcp_rpy: np.ndarray
    gripper_open: float | None = None
    gripper_closed: float | None = None

    def updated(self, path) -> Calibration:
        data = read_yaml(path, versioned=True)
        fields(data, {"version", "joints", "tcp_offset", "gripper"}, "calibration")
        result = deepcopy(self)
        joint_data = data.get("joints", {})
        fields(joint_data, JOINT_NAMES, "joints")
        for name, values in joint_data.items():
            fields(values, {"zero_offset_rad", "lower_rad", "upper_rad"}, name)
            i = JOINT_NAMES.index(name)
            for key, dest in (("zero_offset_rad", result.offsets),
                              ("lower_rad", result.lower), ("upper_rad", result.upper)):
                if key in values:
                    dest[i] = vector([values[key]], 1, key)[0]
        if np.any(result.lower >= result.upper):
            raise ConfigurationError("Each joint lower bound must be below its upper bound")
        tcp = data.get("tcp_offset", {})
        fields(tcp, {"xyz_m", "rpy_rad"}, "tcp_offset")
        if "xyz_m" in tcp:
            result.tcp_xyz = vector(tcp["xyz_m"], 3, "xyz_m")
        if "rpy_rad" in tcp:
            result.tcp_rpy = vector(tcp["rpy_rad"], 3, "rpy_rad")
        grip = data.get("gripper", {})
        fields(grip, {"open_position_rad", "closed_position_rad"}, "gripper")
        for key, attr in (("open_position_rad", "gripper_open"), ("closed_position_rad", "gripper_closed")):
            if key in grip:
                setattr(result, attr, float(vector([grip[key]], 1, key)[0]))
        if (result.gripper_open is None) != (result.gripper_closed is None):
            raise ConfigurationError("Both gripper endpoints must be supplied initially")
        if result.gripper_open is not None and result.gripper_open == result.gripper_closed:
            raise ConfigurationError("Gripper endpoints must differ")
        return result


def pid_update(path, hardware: HardwareConfig) -> dict:
    data = read_yaml(path, versioned=True)
    fields(data, {"version", "joints"}, "PID")
    joints = data.get("joints")
    fields(joints, hardware.joints, "PID joints")
    result = deepcopy(joints)
    for name, groups in result.items():
        mode = "MIT" if name == hardware.gripper_name or hardware.mode == "mit" else "POS_VEL"
        fields(groups, {mode}, f"{name} (active mode {mode})")
        allowed = {"kp", "kd"} if mode == "MIT" else {"vel_kp", "vel_ki", "pos_kp", "vlim"}
        if mode == "POS_VEL" and hardware.joints[name]["vendor"] == "damiao":
            allowed.add("pos_ki")
        for values in groups.values():
            fields(values, allowed, f"{name}.{mode}")
            for key, value in values.items():
                number = float(vector([value], 1, key)[0])
                if number < 0 or (key == "vlim" and number == 0):
                    raise ConfigurationError(f"{name}.{key} has an invalid gain/limit")
                values[key] = number
    return result
