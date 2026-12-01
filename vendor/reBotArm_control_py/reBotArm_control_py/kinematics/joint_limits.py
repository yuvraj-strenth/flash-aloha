"""Validated runtime joint-limit calibrations for Pinocchio models."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin

JOINT_LIMIT_SCHEMA_VERSION = 1


def _finite_vector(values: Sequence[float], label: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} must contain finite values")
    return result


@dataclass(frozen=True)
class JointLimitCalibration:
    """One named-joint calibration loaded from ``joint_limits.json``."""

    hardware_yaml: str
    joint_names: tuple[str, ...]
    zero_set_at: str
    captured_at: str
    safety_margin_rad: float
    observed_lower_rad: tuple[float, ...]
    observed_upper_rad: tuple[float, ...]
    effective_lower_rad: tuple[float, ...]
    effective_upper_rad: tuple[float, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JointLimitCalibration:
        if int(data.get("version", -1)) != JOINT_LIMIT_SCHEMA_VERSION:
            raise ValueError("Unsupported joint-limit calibration schema version")
        joint_names = tuple(str(name).strip() for name in data["joint_names"])
        if not joint_names or any(not name for name in joint_names):
            raise ValueError("joint_names must contain non-empty names")
        if len(set(joint_names)) != len(joint_names):
            raise ValueError("joint_names must be unique")

        margin = float(data["safety_margin_rad"])
        if not math.isfinite(margin) or margin <= 0.0:
            raise ValueError("safety_margin_rad must be finite and positive")
        observed = data["observed"]
        effective = data["effective"]
        calibration = cls(
            hardware_yaml=str(data["hardware_yaml"]).strip(),
            joint_names=joint_names,
            zero_set_at=str(data["zero_set_at"]).strip(),
            captured_at=str(data["captured_at"]).strip(),
            safety_margin_rad=margin,
            observed_lower_rad=_finite_vector(
                observed["lower_rad"], "observed.lower_rad"
            ),
            observed_upper_rad=_finite_vector(
                observed["upper_rad"], "observed.upper_rad"
            ),
            effective_lower_rad=_finite_vector(
                effective["lower_rad"], "effective.lower_rad"
            ),
            effective_upper_rad=_finite_vector(
                effective["upper_rad"], "effective.upper_rad"
            ),
        )
        calibration.validate()
        return calibration

    def validate(self) -> None:
        count = len(self.joint_names)
        vectors = (
            self.observed_lower_rad,
            self.observed_upper_rad,
            self.effective_lower_rad,
            self.effective_upper_rad,
        )
        if any(len(values) != count for values in vectors):
            raise ValueError("All joint-limit vectors must match joint_names")
        if not self.hardware_yaml or not self.zero_set_at or not self.captured_at:
            raise ValueError("Hardware and calibration timestamps are required")

        tolerance = 1e-9
        for index, (
            observed_low,
            observed_high,
            effective_low,
            effective_high,
        ) in enumerate(zip(*vectors)):
            if observed_low > observed_high:
                raise ValueError(f"Joint {index + 1} observed limits are reversed")
            if observed_low > 0.0 or observed_high < 0.0:
                raise ValueError(f"Joint {index + 1} observed limits must contain zero")
            expected_low = min(observed_low + self.safety_margin_rad, 0.0)
            expected_high = max(observed_high - self.safety_margin_rad, 0.0)
            if not math.isclose(effective_low, expected_low, abs_tol=tolerance):
                raise ValueError(f"Joint {index + 1} lower safety margin is invalid")
            if not math.isclose(effective_high, expected_high, abs_tol=tolerance):
                raise ValueError(f"Joint {index + 1} upper safety margin is invalid")
            if not effective_low <= 0.0 <= effective_high:
                raise ValueError(
                    f"Joint {index + 1} effective limits must contain zero"
                )
            if not effective_low < effective_high:
                raise ValueError(
                    f"Joint {index + 1} needs more than the safety margin of "
                    "travel on at least one side of zero"
                )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "version": JOINT_LIMIT_SCHEMA_VERSION,
            "hardware_yaml": self.hardware_yaml,
            "joint_names": list(self.joint_names),
            "zero_set_at": self.zero_set_at,
            "captured_at": self.captured_at,
            "safety_margin_rad": self.safety_margin_rad,
            "observed": {
                "lower_rad": list(self.observed_lower_rad),
                "upper_rad": list(self.observed_upper_rad),
            },
            "effective": {
                "lower_rad": list(self.effective_lower_rad),
                "upper_rad": list(self.effective_upper_rad),
            },
        }

    def effective_pairs(self) -> list[tuple[float, float]]:
        return list(zip(self.effective_lower_rad, self.effective_upper_rad))


def load_joint_limit_calibration(
    path: str | Path,
    *,
    expected_hardware_yaml: str | None = None,
    expected_joint_names: Sequence[str] | None = None,
) -> JointLimitCalibration:
    """Load and validate a joint calibration, including hardware identity."""
    calibration = JointLimitCalibration.from_dict(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )
    if (
        expected_hardware_yaml is not None
        and calibration.hardware_yaml != expected_hardware_yaml
    ):
        raise ValueError(
            "Joint-limit calibration belongs to a different hardware configuration"
        )
    if expected_joint_names is not None and calibration.joint_names != tuple(
        expected_joint_names
    ):
        raise ValueError("Joint-limit calibration joint names or order do not match")
    return calibration


def model_position_limits(model: pin.Model) -> np.ndarray:
    """Return full Pinocchio configuration limits as an ``(nq, 2)`` array."""
    return np.column_stack(
        (
            np.asarray(model.lowerPositionLimit, dtype=np.float64),
            np.asarray(model.upperPositionLimit, dtype=np.float64),
        )
    )


def validate_position_limits(
    model: pin.Model,
    position_limits: Sequence[Sequence[float]] | np.ndarray | None,
) -> np.ndarray:
    """Normalize explicit or model limits and reject malformed bounds."""
    limits = (
        model_position_limits(model)
        if position_limits is None
        else np.asarray(position_limits, dtype=np.float64)
    )
    if limits.shape != (model.nq, 2):
        raise ValueError(f"position_limits must have shape ({model.nq}, 2)")
    if np.isnan(limits).any() or np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("position_limits contain invalid or reversed bounds")
    return limits.copy()


def apply_joint_limit_calibration(
    model: pin.Model,
    calibration: JointLimitCalibration,
) -> np.ndarray:
    """Overlay named calibrated bounds onto ``model`` using joint ``idx_q``."""
    calibration.validate()
    for name, lower, upper in zip(
        calibration.joint_names,
        calibration.effective_lower_rad,
        calibration.effective_upper_rad,
    ):
        joint_id = model.getJointId(name)
        if joint_id == 0:
            raise ValueError(f"Calibrated joint is missing from model: {name}")
        joint = model.joints[joint_id]
        if joint.nq != 1:
            raise ValueError(f"Calibrated joint must have one DoF: {name}")
        model.lowerPositionLimit[joint.idx_q] = lower
        model.upperPositionLimit[joint.idx_q] = upper
    return model_position_limits(model)
