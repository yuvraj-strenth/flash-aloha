"""Headless unit tests for the PiperX collection GUI and joint stream resolution."""

from __future__ import annotations

import json
from multiprocessing import shared_memory
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from camera_utils.camera_timing import publish_shared_clock_contract
from recording.piperx_shm import PiperXJointStreamWriter
import scripts.piperx_joint_stream as joint_stream
from visualization.piperx_collection_gui import (
    CameraShmSource,
    JointHistoryBuffer,
    PiperXJointShmSource,
    format_gripper_state,
    resolve_gui_config,
)
from visualization.piperx_web_gui import create_server

ROOT = Path(__file__).resolve().parents[2]


def test_format_gripper_state_closed_partial_open():
    closed = format_gripper_state(0.0, max_width_m=0.070)
    assert closed['width_mm'] == pytest.approx(0.0)
    assert closed['percent'] == pytest.approx(0.0)
    assert closed['label'] == 'CLOSED'

    partial = format_gripper_state(0.035, max_width_m=0.070)
    assert partial['width_mm'] == pytest.approx(35.0)
    assert partial['percent'] == pytest.approx(50.0)
    assert partial['label'] == 'PARTIAL'

    opened = format_gripper_state(0.070, max_width_m=0.070)
    assert opened['width_mm'] == pytest.approx(70.0)
    assert opened['percent'] == pytest.approx(100.0)
    assert opened['label'] == 'OPEN'


def test_joint_history_buffer_window_and_clear():
    buf = JointHistoryBuffer(window_sec=5.0)
    for step in range(21):  # 0.0 .. 10.0 s at 2 Hz
        qpos = np.full(7, step * 0.1, dtype=np.float64)
        qvel = np.full(7, 0.5, dtype=np.float64)
        assert buf.append(step * 0.5, qpos, qvel, teaching=True) is True

    # Non-monotonic timestamp is ignored for waveform append
    assert buf.append(10.0, np.zeros(7), teaching=False) is False

    snap = buf.snapshot()
    assert snap['rel_times'][0] == pytest.approx(-5.0)
    assert snap['rel_times'][-1] == pytest.approx(0.0)
    assert len(snap['rel_times']) == 11
    assert snap['hz'] == pytest.approx(2.0)
    assert snap['latest_qpos'] == pytest.approx(np.full(7, 2.0))
    assert snap['teaching'] is False

    buf.clear()
    empty = buf.snapshot()
    assert len(empty['rel_times']) == 0
    assert empty['latest_qpos'] is None


def test_piperx_joint_shm_source_live_stale_and_waiting():
    shm_name = 'test_piperx_gui_joint_shm'
    now = [100.0]

    source = PiperXJointShmSource('can4', 'left', max_age_s=0.2, shm_name=shm_name, clock=lambda: now[0])
    try:
        assert source.poll().status == 'waiting'

        writer = PiperXJointStreamWriter('can4', 'left', name=shm_name)
        try:
            qpos = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.045]
            qvel = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.0]
            writer.write(qpos, qvel, teaching=True, timestamp=now[0])

            res = source.poll()
            assert res.status == 'live'
            assert res.qpos == pytest.approx(qpos)
            assert res.qvel == pytest.approx(qvel)
            assert res.teaching is True

            now[0] += 0.5
            stale = source.poll()
            assert stale.status == 'stale'
            assert 'stale' in stale.detail

            # Closing viewer source must not unlink writer's SHM
            source.close()
            now[0] += 0.1
            writer.write(qpos, qvel, teaching=False, timestamp=now[0])
            res2 = source.poll()
            assert res2.status == 'live'
            assert res2.teaching is False
        finally:
            writer.close(unlink=True)
    finally:
        source.close()


def test_camera_shm_source_reads_real_shm_and_strips_video_prefix():
    short_name = 'test_piperx_gui_cam'
    shm_name = f'flash_aloha_cam_{short_name}'
    width, height = 64, 48
    payload_size = width * height * 3
    total_size = 16 + payload_size
    now = [50.0]

    source = CameraShmSource(
        f'video_{short_name}', width=width, height=height, clock=lambda: now[0],
    )
    assert source.short_name == short_name
    assert source.shm_name == shm_name
    assert source.poll().status == 'waiting'

    try:
        existing = shared_memory.SharedMemory(name=shm_name, create=False)
        existing.close()
        existing.unlink()
    except FileNotFoundError:
        pass

    shm = shared_memory.SharedMemory(name=shm_name, create=True, size=total_size)
    clock_file = Path('/dev/shm') / f'{shm_name}.clock.json'
    try:
        publish_shared_clock_contract(shm)

        frame1 = np.full((height, width, 3), 42, dtype=np.uint8)
        shm.buf[16:total_size] = frame1.tobytes()
        shm.buf[:16] = struct.pack('Qd', 1, 49.99)

        res1 = source.poll()
        assert res1.status == 'live'
        assert res1.frame_number == 1
        assert res1.frame is not None
        assert res1.frame.shape == (height, width, 3)
        assert int(res1.frame[0, 0, 0]) == 42
        assert res1.age_ms == pytest.approx(10.0)

        now[0] += 0.04
        frame2 = np.full((height, width, 3), 99, dtype=np.uint8)
        shm.buf[16:total_size] = frame2.tobytes()
        shm.buf[:16] = struct.pack('Qd', 2, 50.03)

        res2 = source.poll()
        assert res2.status == 'live'
        assert res2.frame_number == 2
        assert int(res2.frame[0, 0, 0]) == 99
        assert res2.fps == pytest.approx(25.0)
    finally:
        source.close()
        clock_file.unlink(missing_ok=True)
        shm.close()
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


def test_resolve_gui_config_defaults_and_overrides():
    cfg = resolve_gui_config([])
    assert cfg.task_name == 'piperx_single'
    assert cfg.can_interface == 'can4'
    assert cfg.role == 'left'
    assert cfg.cameras == ('video_overhead', 'video_left')
    assert cfg.window_sec == pytest.approx(15.0)

    override = resolve_gui_config(['--can', 'can1', '--cameras', 'overhead', '--window-sec', '10'])
    assert override.can_interface == 'can1'
    assert override.cameras == ('overhead',)
    assert override.window_sec == pytest.approx(10.0)


def test_piperx_joint_stream_task_config_resolution():
    args = joint_stream.build_parser().parse_args(['--task-config', 'piperx_single'])
    role, model, can_interface, hz = joint_stream.resolve_stream_target(args)
    assert (role, model, can_interface, hz) == ('left', 'PiperX', 'can4', 100.0)


@pytest.mark.parametrize('args', [
    ['scripts/piperx_collection_gui.py', '--help'],
    ['scripts/visualize.py', 'piperx-live', '--help'],
    ['scripts/piperx_joint_stream.py', '--help'],
])
def test_gui_and_stream_help_cli(args):
    res = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert 'usage:' in res.stdout.lower()


def test_web_gui_serves_urdf_vendor_sse_and_mjpeg_from_shm():
    joint_shm_name = 'test_piperx_web_joint_shm'
    cam_short = 'test_piperx_web_cam'
    cam_shm_name = f'flash_aloha_cam_{cam_short}'
    w, h = 64, 48
    total = 16 + w * h * 3

    try:
        old = shared_memory.SharedMemory(name=cam_shm_name, create=False)
        old.close()
        old.unlink()
    except FileNotFoundError:
        pass

    writer = PiperXJointStreamWriter('can4', 'left', name=joint_shm_name)
    cam_shm = shared_memory.SharedMemory(name=cam_shm_name, create=True, size=total)
    clock_file = Path('/dev/shm') / f'{cam_shm_name}.clock.json'
    server = None
    runtime = None
    server_thread = None
    try:
        publish_shared_clock_contract(cam_shm)
        frame = np.full((h, w, 3), 180, dtype=np.uint8)
        cam_shm.buf[16:total] = frame.tobytes()
        cam_shm.buf[:16] = struct.pack('Qd', 1, time.monotonic())
        qpos = [0.15, 0.45, -0.8, 0.1, 0.25, -0.5, 0.052]
        writer.write(qpos, [0.0] * 7, teaching=True)

        cfg = resolve_gui_config([
            '--shm-name', joint_shm_name,
            '--cameras', f'video_{cam_short}',
            '--width', str(w),
            '--height', str(h),
        ])
        server, runtime, url = create_server(cfg, host='127.0.0.1', port=0)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        # Wait briefly for background SHM pollers to pick up initial samples
        deadline = time.monotonic() + 2.0
        snap = None
        while time.monotonic() < deadline:
            with urlopen(f'{url}/api/snapshot', timeout=2) as resp:
                snap = json.loads(resp.read().decode('utf-8'))
            if (snap['joint_status']['status'] == 'live'
                    and snap['cameras'][f'video_{cam_short}']['status'] == 'live'):
                break
            time.sleep(0.02)

        assert snap is not None
        assert snap['joint_status']['status'] == 'live'
        assert snap['joint_status']['teaching'] is True
        assert snap['latest_sample']['qpos'] == pytest.approx(qpos)
        assert snap['cameras'][f'video_{cam_short}']['status'] == 'live'

        with urlopen(f'{url}/', timeout=2) as resp:
            html = resp.read().decode('utf-8')
            assert 'urdf-viewport' in html
            assert 'URDFLoader.js' in html

        with urlopen(f'{url}/api/config', timeout=2) as resp:
            cfg_json = json.loads(resp.read().decode('utf-8'))
            assert cfg_json['urdf_url'] == '/urdf/piper_x_with_gripper.urdf'
            assert cfg_json['shm_name'] == joint_shm_name
            assert 'base_link.dae' in cfg_json['available_meshes']
            assert 'gripper_base.dae' in cfg_json['available_meshes']

        with urlopen(f'{url}/urdf/piper_x_with_gripper.urdf', timeout=2) as resp:
            urdf_xml = resp.read().decode('utf-8')
            assert '<robot' in urdf_xml
            assert 'gripper_joint1' in urdf_xml
            assert 'gripper_joint2' in urdf_xml

        for mesh_path in (
            '/urdf/agx_arm_urdf/piper_x/meshes/dae/base_link.dae',
            '/urdf/agx_arm_urdf/agx_gripper/meshes/dae/gripper_base.dae',
            '/urdf/agx_arm_urdf/agx_gripper/meshes/dae/gripper_link1.dae',
        ):
            with urlopen(f'{url}{mesh_path}', timeout=2) as resp:
                assert resp.status == 200
                assert b'<COLLADA' in resp.read(512)

        for vendor_path in (
            '/vendor/three/build/three.module.js',
            '/vendor/urdf-loader/URDFLoader.js',
            '/vendor/three/examples/jsm/controls/OrbitControls.js',
        ):
            with urlopen(f'{url}{vendor_path}', timeout=2) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100

        # SSE stream emits live JSON event
        with urlopen(f'{url}/api/events', timeout=3) as resp:
            line = resp.readline().decode('utf-8')
            assert line.startswith('data: ')
            event_payload = json.loads(line[len('data: '):])
            assert event_payload['joint_status']['status'] == 'live'
            assert event_payload['latest_sample']['qpos'] == pytest.approx(qpos)

        # Single-frame JPEG endpoint emits valid JPEG + X-Frame-Number header
        with urlopen(f'{url}/api/camera/video_{cam_short}.jpg', timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get('X-Frame-Number') == '1'
            jpg = resp.read()
            assert jpg[:2] == b'\xff\xd8'

        # MJPEG stream emits valid JPEG frame (starts with FF D8)
        with urlopen(f'{url}/stream/camera/video_{cam_short}.mjpg', timeout=3) as resp:
            chunk = b''
            for _ in range(10):
                part = resp.read1(4096)
                if part:
                    chunk += part
                if b'\xff\xd8' in chunk and b'\xff\xd9' in chunk:
                    break
            assert b'Content-Type: image/jpeg' in chunk
            assert b'\xff\xd8' in chunk

        # Path traversal is rejected
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f'{url}/vendor/../../pyproject.toml', timeout=2)
        assert exc_info.value.code == 404
    finally:
        if runtime is not None:
            runtime.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        if server_thread is not None:
            server_thread.join(timeout=2)
        writer.close(unlink=True)
        clock_file.unlink(missing_ok=True)
        cam_shm.close()
        try:
            cam_shm.unlink()
        except FileNotFoundError:
            pass
