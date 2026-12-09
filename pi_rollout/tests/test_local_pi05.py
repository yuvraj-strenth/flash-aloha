"""Local Pi0.5 adapter checks; no model weights, cameras, or robot access."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from config.task_config import select_task_config
from hardware.arm_factory import build_arms
from hardware.runtime import HardwareRuntime
from inference.policy_transport import TimingStats
from pi_rollout.local_pi05 import LocalPi05Runtime, discover_local_raw_episodes
from pi_rollout.pi05_rollout import load_pi05_args, run_live


class FakePolicy:
    def eval(self):
        return self

    def predict_action_chunk(self, batch):
        assert tuple(batch["observation.state"].shape) == (1, 7)
        assert tuple(batch["observation.velocity"].shape) == (1, 7)
        assert tuple(batch["observation.images.video_left"].shape) == (1, 3, 480, 640)
        return torch.ones(1, 50, 7)


def _args(tmp_path):
    saved = {
        "type": "pi05", "chunk_size": 50, "n_action_steps": 50,
        "rtc_training_max_delay": 0, "use_relative_actions": False,
        "use_visual_memory": False, "use_proprioceptive_memory": False,
        "image_resolution": [224, 224],
        "input_features": {
            "observation.state": {"shape": [7]},
            "observation.velocity": {"shape": [7]},
            "observation.images.video_overhead": {"shape": [3, 480, 640]},
            "observation.images.video_left": {"shape": [3, 480, 640]},
        },
        "output_features": {"action": {"shape": [7]}},
    }
    (tmp_path / "config.json").write_text(json.dumps(saved))
    return Namespace(
        local_checkpoint=str(tmp_path), rtc=False, masking_strategy="end_effector",
        masking_config="tuned.yaml", checkpoint_fps=60, fps=60,
        _yaml_task=select_task_config("piperx_single"), query_frequency=25,
        first_chunk_size=25, async_prefetch_steps=25, async_inference=True,
        max_inference_delay_ms=None, timing=False, timing_interval=10, device="cpu",
    )


@pytest.mark.parametrize('local, explicit_remote, chunk, overlap, rtc', [
    (True, False, 10, 40, False),
    (False, False, 25, 20, True),
    (True, True, 25, 20, False),
])
def test_main_selects_backend_profile_and_respects_explicit_config(
    monkeypatch, local, explicit_remote, chunk, overlap, rtc,
):
    import sys
    from pi_rollout import pi05_rollout

    argv = ['pi05_rollout.py', '--dry-run']
    if local:
        argv += ['--local-checkpoint', '/unused', '--checkpoint-fps', '60']
    if explicit_remote:
        config = Path(__file__).resolve().parents[1] / 'configs/piperx_pi05_remote.yaml'
        argv += ['--config', str(config), '--no-rtc']
    captured = []
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(pi05_rollout, 'run_dry_run', captured.append)
    assert pi05_rollout.main() == 0
    args, = captured
    assert args.async_prefetch_steps == overlap
    assert args.rtc is rtc
    assert args.fps == 60
    assert args.first_chunk_size == args.query_frequency == chunk
    assert args.query_frequency + args.async_prefetch_steps <= 50


def test_local_pi05_uses_captured_velocity_native_rgb_and_saved_processors(tmp_path):
    args = _args(tmp_path)
    seen = {}

    def preprocess(batch):
        seen.update(batch)
        return batch

    runtime = LocalPi05Runtime(args, policy=FakePolicy(), preprocessor=preprocess, postprocessor=lambda x: x + 2)
    assert runtime.hardware_metadata == {
        "robot_contract": {"robot_contract_version": 1, "arms": {"left": {"model": "PiperX"}}},
        "control_freq": 60.0, "action_command_style": "absolute", "action_dim": 7,
    }
    hardware = HardwareRuntime(build_arms(args._yaml_task.as_dict()["robot"]))
    hardware.require_policy(runtime.hardware_metadata)  # Inert adapters; no CAN connection.
    assert hardware.interval_s == pytest.approx(1 / 60)
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    bgr[0, 0] = [10, 20, 30]
    images = {name: bgr for name in runtime.cameras}
    observed = SimpleNamespace(qvel=np.arange(7, dtype=np.float32))
    policy_images = runtime.policy_inputs(observed, images)
    actions, _, shape = runtime.query(runtime.client, policy_images, np.zeros(7), "pick cube", query_index=0, rtc_metadata={})

    assert shape == (1, 50, 7)
    np.testing.assert_array_equal(actions, np.full((1, 50, 7), 3, dtype=np.float32))
    np.testing.assert_array_equal(seen["observation.velocity"].numpy()[0], observed.qvel)
    np.testing.assert_allclose(seen["observation.images.video_left"].numpy()[0, :, 0, 0], [30 / 255, 20 / 255, 10 / 255], rtol=1e-6)
    np.testing.assert_array_equal(bgr[0, 0], [10, 20, 30])


def test_local_pi05_rejects_untrained_rtc(tmp_path):
    args = _args(tmp_path)
    args.rtc = True
    with pytest.raises(ValueError, match="no trained RTC"):
        LocalPi05Runtime(args, policy=FakePolicy(), preprocessor=lambda x: x, postprocessor=lambda x: x)


def test_local_pi05_reset_waits_for_active_prediction(tmp_path):
    entered, release, reset_started = Event(), Event(), Event()
    resets = []

    class BlockingPolicy(FakePolicy):
        def predict_action_chunk(self, batch):
            entered.set()
            assert release.wait(2)
            return super().predict_action_chunk(batch)

        def reset(self):
            resets.append(True)

    runtime = LocalPi05Runtime(
        _args(tmp_path), policy=BlockingPolicy(), preprocessor=lambda x: x,
        postprocessor=lambda x: x,
    )
    images = {name: np.zeros((480, 640, 3), dtype=np.uint8) for name in runtime.cameras}
    inputs = runtime.policy_inputs(SimpleNamespace(qvel=np.zeros(7)), images)

    def reset():
        reset_started.set()
        runtime.reset()

    with ThreadPoolExecutor(max_workers=2) as pool:
        prediction = pool.submit(
            runtime.query, runtime.client, inputs, np.zeros(7), "pick cube",
            query_index=0, rtc_metadata={},
        )
        assert entered.wait(2)
        pending_reset = pool.submit(reset)
        assert reset_started.wait(2)
        assert not pending_reset.done()
        release.set()
        prediction.result(timeout=2)
        pending_reset.result(timeout=2)
    assert resets == [True]


def test_local_raw_discovery_requires_complete_matching_piperx_recording(tmp_path):
    episode = tmp_path / "episode"
    (episode / "control.zarr").mkdir(parents=True)
    manifest = {
        "complete": True, "retained": True, "alignable": True, "fps": 60,
        "metadata": {"robot_contract": {"arms": {"left": {"model": "PiperX"}}}},
    }
    (episode / "manifest.json").write_text(json.dumps(manifest))
    assert discover_local_raw_episodes(tmp_path, 60) == [str(episode)]
    with pytest.raises(ValueError, match="60 FPS"):
        discover_local_raw_episodes(tmp_path, 50)
    manifest["alignable"] = False
    (episode / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError, match="No complete PiperX"):
        discover_local_raw_episodes(tmp_path, 60)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_local_live_uses_measured_start_masked_inputs_and_latest_hold(monkeypatch, tmp_path, asynchronous):
    """Exercise the live control path with simulated hardware; never opens CAN or cameras."""
    from camera_utils import capture as camera_capture
    from hardware import arm_factory, runtime as hardware_runtime
    from inference import inference_direct as direct
    from pi_rollout import local_pi05, pi05_rollout
    from recording import record_episode_single
    from utils import masking
    import getkey

    cli = Namespace(
        remote_host=None, remote_port=None, api_key=None, prompt="pick up the blue box",
        blending_method=None, mixing_steps=None, rtc=False, rtc_prefix_steps=None,
        temporal_agg=None, action_interp=None, masking_strategy=None, masking_config=None,
        num_rollouts=1, max_timesteps=3, warmup_steps=2 if asynchronous else 1,
        start_position_path=str(tmp_path / "missing_start_pose.npz"),
        dry_run_episodes=1, dry_run_steps=3, dry_run_dataset_dir=None,
        local_checkpoint=str(tmp_path), checkpoint_fps=60, device="cpu",
    )
    config = Path(__file__).resolve().parents[1] / "configs/piperx_pi05_remote.yaml"
    args = load_pi05_args(config, cli)
    args.async_inference = asynchronous
    measured = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.04])
    commanded = measured + np.array([0.01, 0, 0, 0, 0, 0, 0.01])
    frame = np.full((480, 640, 3), 17, dtype=np.uint8)
    mask_calls, queries, runtimes = [], [], []
    keys = Queue()
    keys.put("c")
    if not asynchronous:
        keys.put("c")
        keys.put("q")

    class FakePolicy:
        def __init__(self):
            self.args = args
            self.client = self
            self.task = args._yaml_task.legacy()
            self.cameras = self.task["camera_names"]
            self.horizon = 50
            self.action_dim = 7
            self.timing = TimingStats(enabled=False, interval=10)
            self.hardware_metadata = {
                "robot_contract": {"robot_contract_version": 1, "arms": {"left": {"model": "PiperX"}}},
                "control_freq": 60, "action_command_style": "absolute", "action_dim": 7,
            }

        def reset(self):
            pass

        def policy_inputs(self, observation, images):
            return {**images, "observation.velocity": observation.qvel.copy()}

        def rtc_metadata(self, prefix=None):
            return {}

        def query(self, client, images, qpos, prompt, *, query_index, rtc_metadata):
            assert client is self and prompt == "pick up the blue box"
            assert images["video_left"][0, 0].tolist() == [0, 0, 0]
            np.testing.assert_array_equal(images["observation.velocity"], np.zeros(7))
            np.testing.assert_allclose(qpos, measured, rtol=1e-6)
            queries.append(query_index)
            chunk = np.broadcast_to(commanded, (1, 50, 7)).copy()
            return chunk, {"query_total": 0.001}, chunk.shape

    class FakeMasker:
        def __init__(self, strategy, config_path):
            assert strategy == "end_effector"
            assert str(config_path).endswith("masking.tuned.yaml")

        def mask(self, images, qpos):
            mask_calls.append(True)
            result = {name: image.copy() for name, image in images.items()}
            for image in result.values():
                image[0, 0] = 0
            return result, qpos

    class FakeArm:
        def describe(self):
            return SimpleNamespace(action_dim=7)

        def validate_target(self, target, *, interval_s):
            assert interval_s == pytest.approx(1 / 60)
            return np.asarray(target).copy()

    class FakeHardware:
        def __init__(self, arms):
            self.arms = arms
            self.action_dim = 7
            self.interval_s = 1 / 60
            self.targets = []
            self.connected = False
            runtimes.append(self)

        def require_policy(self, metadata):
            assert metadata["control_freq"] == 60

        def connect(self):
            self.connected = True

        def read_state(self):
            return {"qpos": measured.copy(), "qvel": np.zeros(7)}

        def submit_target(self, target):
            assert self.connected
            self.targets.append(np.asarray(target).copy())
            if asynchronous and np.array_equal(target, commanded) and not getattr(self, "finish_keys_sent", False):
                self.finish_keys_sent = True
                keys.put("c")
                keys.put("q")

        def capture(self, camera_names, *, include_images):
            assert include_images and self.connected
            return SimpleNamespace(
                qpos=measured.copy(), qvel=np.zeros(7),
                images={name: frame.copy() for name in camera_names},
            )

        def close(self):
            self.connected = False

        def live_arms(self):
            return self.arms

    def next_key():
        try:
            return keys.get(timeout=1.0)
        except Empty as exc:
            raise EOFError from exc

    monkeypatch.setattr(local_pi05, "LocalPi05Runtime", lambda _: FakePolicy())
    monkeypatch.setattr(arm_factory, "build_arms", lambda _: {"left": FakeArm()})
    monkeypatch.setattr(hardware_runtime, "HardwareRuntime", FakeHardware)
    monkeypatch.setattr(camera_capture, "capture_image_from_shared_memory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(record_episode_single, "wait_for_cameras", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(masking, "Masker", FakeMasker)
    monkeypatch.setattr(getkey, "getkey", next_key)
    monkeypatch.setattr(direct, "move_to_start_action", lambda *_args, **_kwargs: pytest.fail("saved pose move"))
    monkeypatch.setattr(pi05_rollout, "WebsocketOpenPIClient", lambda *_args: pytest.fail("websocket"))

    run_live(args)

    assert queries == ([0, 1, 0] if asynchronous else [0, 0])
    assert len(mask_calls) >= 2
    assert len(runtimes) == 1 and not runtimes[0].connected
    np.testing.assert_array_equal(runtimes[0].targets[0], measured)
    first_action = next(i for i, target in enumerate(runtimes[0].targets) if np.array_equal(target, commanded))
    assert all(np.array_equal(target, commanded) for target in runtimes[0].targets[first_action:])
