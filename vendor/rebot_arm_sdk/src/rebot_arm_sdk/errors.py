"""Errors exposed by the SDK; original controller errors are chained."""


class SDKError(Exception):
    """Base SDK error."""


class ConfigurationError(SDKError, ValueError):
    """Invalid input, hardware configuration, or session update."""


class ConnectionError(SDKError):
    """Disconnected hardware, missing feedback, or a failed transport operation."""


class BusyError(SDKError):
    """The requested subsystem is already moving or planning."""


class IKError(SDKError):
    """A pose or intermediate Cartesian sample has no valid IK solution."""


class MotionError(SDKError):
    """Motion could not be executed or safely stopped as requested."""


class StopLimitError(MotionError):
    """An acceleration-limited stop would exceed the configured joint bounds."""


class MotionTimeoutError(MotionError, TimeoutError):
    """Execution or waiting exceeded its deadline."""


class MotionAbortedError(MotionError):
    """Motion was cancelled by abort or close."""
