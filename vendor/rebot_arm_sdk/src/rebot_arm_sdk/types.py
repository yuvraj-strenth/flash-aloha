from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading

from .errors import ConfigurationError, MotionTimeoutError


@dataclass(frozen=True)
class Pose:
    """Base-frame TCP pose: metres and ZYX roll/pitch/yaw in radians."""

    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ConfigurationError("Pose components must be finite numbers")
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError("Pose components must be finite numbers") from exc
            if not math.isfinite(value):
                raise ConfigurationError("Pose components must be finite numbers")
            object.__setattr__(self, name, value)

    def as_tuple(self) -> tuple[float, ...]:
        return (self.x, self.y, self.z, self.roll, self.pitch, self.yaw)


class MotionStatus(str, Enum):
    RUNNING = "running"
    STOPPING = "stopping"
    SUCCEEDED = "succeeded"
    ABORTED = "aborted"
    FAILED = "failed"


class MotionHandle:
    """Thread-safe motion result. A wait timeout alone does not cancel motion."""

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._status = MotionStatus.RUNNING
        self._error: Exception | None = None

    @property
    def status(self) -> MotionStatus:
        with self._lock:
            return self._status

    @property
    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ConfigurationError("wait timeout must be finite and nonnegative")
        return self._event.wait(timeout)

    def result(self, timeout: float | None = None) -> MotionHandle:
        if not self.wait(timeout):
            raise MotionTimeoutError("Waiting timed out; motion is still active")
        if self._error is not None:
            raise self._error
        return self

    def _stopping(self):
        with self._lock:
            if not self.done:
                self._status = MotionStatus.STOPPING

    def _finish(self, status: MotionStatus, error: Exception | None = None):
        with self._lock:
            if not self.done:
                self._status, self._error = status, error
                self._event.set()
