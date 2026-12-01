"""reBot backend and task config checks. These tests do not open the serial port."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from config.task_config import CONFIG_ROOT, default_start_position_path, load_task_config
from hardware.arm_factory import build_arms, normalize_hardware_config
from hardware.backends.rebot import REBOT_MODEL, RebotAdapter
from inference.serve_pi05_policy import PUBLISHED_CAMERAS


def _fake_sdk():
    instance = Mock()
    instance.hardware = SimpleNamespace(channel="/dev/ttyACM0")
    instance.get_recording_snapshot.return_value = {
        "qpos": (0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.2),
        "qvel": (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.0),
        "feedback_timestamp_ns": 1,
    }
    cls = Mock(return_value=instance)
    return cls, instance


def test_rebot_task_matches_the_pi05_camera_order():
    task = load_task_config(CONFIG_ROOT / "tasks" / "rebot_b601.yaml")
    doc = task.as_dict()
    assert doc["robot"]["type"] == "rebot"
    assert doc["control_freq"] == 15
    assert doc["cameras"]["names"] == [PUBLISHED_CAMERAS["d415"], PUBLISHED_CAMERAS["d405"]]
    normalized = normalize_hardware_config(doc["robot"])
    assert normalized["arms"]["left"]["model"] == REBOT_MODEL
    arms = build_arms(doc["robot"])
    assert isinstance(arms["left"], RebotAdapter)
    assert arms["left"].describe().action_dim == 7
    assert arms["left"].describe().motor_hz == 500.0
    assert default_start_position_path(task.name, "rebot") == "calibration/start_positions/rebot_b601.npz"


def test_rebot_read_state_and_submit_do_not_connect_on_a_channel_mismatch(monkeypatch):
    monkeypatch.setattr("hardware.backends.rebot.time.monotonic_ns", lambda: 1_000_000_000)
    cls, instance = _fake_sdk()
    instance.hardware.channel = "/dev/ttyACM1"
    arm = RebotAdapter(
        "left", REBOT_MODEL, "/dev/ttyACM0", "/tmp/rebotarm_dm.yaml", sdk_cls=cls)
    with pytest.raises(ValueError, match="serial_port"):
        arm.connect()
    instance.connect.assert_not_called()
    instance.close.assert_called_once_with()


def test_runtime_feedback_drains_every_motor_before_returning_joints():
    """One poll used to leave the gripper on its previous cache."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    vendor = Path(__file__).resolve().parents[2] / "vendor" / "reBotArm_control_py"
    sys.path.insert(0, str(vendor))
    from reBotArm_control_py.actuator.runtime import RuntimeRebotArm

    class Motor:
        def __init__(self, updated):
            self.cached = SimpleNamespace(pos=0.0, vel=0.0, torq=0.0)
            self.updated = updated

        def request_feedback(self):
            return None

        def get_state(self):
            return self.cached

    class Controller:
        def __init__(self, motors):
            self.motors = motors
            self.polls = 0

        def poll_feedback_once(self):
            motor = self.motors[self.polls % len(self.motors)]
            self.polls += 1
            if motor.updated is not None and motor.cached.pos == 0.0:
                motor.cached = motor.updated
                motor.updated = None

    names = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
    motors = {
        name: Motor(SimpleNamespace(pos=0.2 * index + 0.3, vel=0.01, torq=0.02))
        for index, name in enumerate(names)
    }
    controller = Controller(list(motors.values()))
    arm = object.__new__(RuntimeRebotArm)
    arm._motor_map = motors
    arm._ctrl_map = {"damiao": controller}
    arm._all_joints = [SimpleNamespace(name=name) for name in names]

    positions, velocities, efforts = arm.get_state()

    assert controller.polls >= len(names)
    assert positions[-1] == pytest.approx(0.2 * 6 + 0.3)
    assert velocities[-1] == pytest.approx(0.01)
    assert efforts[-1] == pytest.approx(0.02)
    assert positions[0] != pytest.approx(0.0)


def test_rebot_read_state_and_direct_jog(monkeypatch):
    now = {"ns": 2_000_000_000}

    def clock():
        now["ns"] += 2_000_000
        return now["ns"]

    monkeypatch.setattr("hardware.backends.rebot.time.monotonic_ns", clock)
    cls, instance = _fake_sdk()
    instance.get_recording_snapshot.return_value["feedback_timestamp_ns"] = 1_000_000_000
    arm = RebotAdapter(
        "left", REBOT_MODEL, "/dev/ttyACM0", "/tmp/rebotarm_dm.yaml", sdk_cls=cls,
        command_timeout_s=1.0, max_feedback_age_s=5.0)
    arm.connect()
    try:
        state = arm.read_state()
        assert state.qpos == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.2])
        assert state.qvel == pytest.approx([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.0])
        target = np.array([0.0, 0.1, -0.1, 0.2, -0.2, 0.3, 1.0])
        arm.submit_target(target, interval_s=1 / 15)
        instance.start_joint_jog.assert_called_once()
        instance.start_gripper_jog.assert_called_once()
        instance.jog_joints.assert_called_once()
        sent = instance.jog_joints.call_args.args[0]
        assert sent == pytest.approx(target)
        arm.submit_safe_stop(interval_s=0.01)
        instance.abort.assert_called_once()
    finally:
        arm.close()
    instance.close.assert_called_once_with()
