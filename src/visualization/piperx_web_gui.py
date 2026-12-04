"""Web server for the split-screen PiperX collection monitor.

Serves the Three.js + URDF 3D viewer alongside live SHM camera MJPEG feeds and
real-time joint/gripper SSE telemetry from ``piperx_joint_<role>_<can>`` and
``flash_aloha_cam_<name>``.
"""

from __future__ import annotations

from collections import deque
import errno
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

import cv2

from visualization.piperx_collection_gui import (
    CameraPollResult,
    CameraShmSource,
    GuiConfig,
    JointHistoryBuffer,
    JointPollResult,
    PiperXJointShmSource,
)

WEB_ROOT = Path(__file__).resolve().parent / 'web'
URDF_ROOT = Path(__file__).resolve().parents[2] / 'calibration' / 'urdf'
AGX_URDF_ROOT = URDF_ROOT / 'agx_arm_urdf'
DEFAULT_URDF_PATH = AGX_URDF_ROOT / 'piper_x_with_gripper.urdf'

_MIME_OVERRIDES = {
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.html': 'text/html; charset=utf-8',
    '.urdf': 'application/xml; charset=utf-8',
    '.stl': 'application/octet-stream',
    '.json': 'application/json; charset=utf-8',
}


def _content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or 'application/octet-stream'


def _safe_child(root: Path, rel: str) -> Path | None:
    root_resolved = root.resolve()
    candidate = (root_resolved / rel.lstrip('/')).resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate


class PiperXWebRuntime:
    """Shared background pollers for PiperX joint SHM and camera SHMs."""

    def __init__(self, config: GuiConfig, *, urdf_path: Path | str | None = None,
                 jpeg_quality: int = 80):
        self.config = config
        self.urdf_path = Path(urdf_path).expanduser().resolve() if urdf_path else DEFAULT_URDF_PATH.resolve()
        self.jpeg_quality = int(jpeg_quality)
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self.history = JointHistoryBuffer(window_sec=config.window_sec)
        self.joint_source = PiperXJointShmSource(
            config.can_interface,
            config.role,
            max_age_s=config.stale_ms / 1000.0,
            shm_name=config.shm_name,
        )
        self.camera_sources = {
            name: CameraShmSource(name, width=config.width, height=config.height)
            for name in config.cameras
        }

        self._joint_status = JointPollResult(
            status='waiting',
            detail=f'Waiting for shm://{self.joint_source.shm_name}',
        )
        self._sample_seq = 0
        self._sample_ring: deque[dict[str, Any]] = deque(maxlen=6000)
        self._cam_states: dict[str, dict[str, Any]] = {
            name: {
                'status': 'waiting',
                'detail': f'Waiting for shm://{src.shm_name}',
                'fps': 0.0,
                'frame_number': -1,
                'age_ms': None,
                'jpeg': None,
            }
            for name, src in self.camera_sources.items()
        }

        self._joint_thread = threading.Thread(target=self._poll_joints_loop, daemon=True)
        self._cam_thread = threading.Thread(target=self._poll_cameras_loop, daemon=True)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._joint_thread.start()
        self._cam_thread.start()

    def available_meshes(self) -> list[str]:
        meshes: list[str] = []
        for candidate_dir in (
            self.urdf_path.parent / 'meshes',
            AGX_URDF_ROOT / 'piper_x' / 'meshes' / 'dae',
            AGX_URDF_ROOT / 'agx_gripper' / 'meshes' / 'dae',
        ):
            if candidate_dir.is_dir():
                meshes.extend(p.name for p in sorted(candidate_dir.iterdir()) if p.is_file())
        return sorted(set(meshes))

    def config_payload(self) -> dict[str, Any]:
        return {
            'can_interface': self.config.can_interface,
            'role': self.config.role,
            'shm_name': self.joint_source.shm_name,
            'cameras': list(self.config.cameras),
            'window_sec': self.config.window_sec,
            'gripper_max_m': self.config.gripper_max_m,
            'refresh_hz': self.config.refresh_hz,
            'task_name': self.config.task_name,
            'urdf_url': f'/urdf/{self.urdf_path.name}',
            'available_meshes': self.available_meshes(),
        }

    def _poll_joints_loop(self) -> None:
        while not self._stop.is_set():
            res = self.joint_source.poll()
            if res.status == 'live' and res.qpos is not None:
                added = self.history.append(
                    res.timestamp,
                    res.qpos,
                    res.qvel,
                    teaching=res.teaching,
                    wall_time=res.wall_time,
                )
                with self._lock:
                    self._joint_status = res
                    if added:
                        self._sample_seq += 1
                        self._sample_ring.append({
                            'seq': self._sample_seq,
                            'ts': float(res.timestamp),
                            'qpos': [float(v) for v in res.qpos],
                            'qvel': [float(v) for v in (res.qvel if res.qvel is not None else [0.0] * 7)],
                            'teaching': bool(res.teaching),
                        })
            else:
                with self._lock:
                    self._joint_status = res
            self._stop.wait(0.01)

    def _poll_cameras_loop(self) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        last_encoded: dict[str, int] = {}
        while not self._stop.is_set():
            for name, src in self.camera_sources.items():
                res: CameraPollResult = src.poll()
                jpeg_bytes = None
                if res.status == 'live' and res.frame is not None:
                    if last_encoded.get(name) != res.frame_number:
                        ok, encoded = cv2.imencode('.jpg', res.frame, encode_params)
                        if ok:
                            jpeg_bytes = encoded.tobytes()
                            last_encoded[name] = res.frame_number
                with self._lock:
                    entry = self._cam_states[name]
                    entry['status'] = res.status
                    entry['detail'] = res.detail
                    entry['fps'] = float(res.fps)
                    entry['frame_number'] = int(res.frame_number)
                    entry['age_ms'] = None if res.age_ms is None else float(res.age_ms)
                    if jpeg_bytes is not None:
                        entry['jpeg'] = jpeg_bytes
                    elif res.status != 'live':
                        entry['jpeg'] = None
                        last_encoded.pop(name, None)
            self._stop.wait(0.015)

    def event_payload(self, since_seq: int = 0) -> tuple[dict[str, Any], int]:
        snap = self.history.snapshot()
        with self._lock:
            status = self._joint_status
            latest_seq = self._sample_seq
            new_samples = [
                {k: v for k, v in s.items() if k != 'seq'}
                for s in self._sample_ring
                if s['seq'] > since_seq
            ]
            latest_sample = (
                {k: v for k, v in self._sample_ring[-1].items() if k != 'seq'}
                if self._sample_ring else None
            )
            cameras = {
                name: {k: v for k, v in entry.items() if k != 'jpeg'}
                for name, entry in self._cam_states.items()
            }
        payload = {
            'joint_status': {
                'status': status.status,
                'detail': status.detail,
                'teaching': bool(status.teaching),
                'hz': float(snap['hz']),
            },
            'new_samples': new_samples,
            'latest_sample': latest_sample,
            'cameras': cameras,
        }
        return payload, latest_seq

    def camera_frame(self, name: str) -> tuple[int, bytes | None]:
        with self._lock:
            entry = self._cam_states.get(name)
            if entry is None:
                return -1, None
            return int(entry['frame_number']), entry['jpeg']

    def close(self) -> None:
        self._stop.set()
        if self._started:
            self._joint_thread.join(timeout=2.0)
            self._cam_thread.join(timeout=2.0)
        self.joint_source.close()
        for src in self.camera_sources.values():
            src.close()


class _RequestHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def __init__(self, *args, runtime: PiperXWebRuntime, **kwargs):
        self.runtime = runtime
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(obj).encode('utf-8')
        self._send_bytes(status, body, 'application/json; charset=utf-8')

    def _send_file(self, path: Path) -> None:
        self._send_bytes(HTTPStatus.OK, path.read_bytes(), _content_type(path))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        if req_path in ('/', '/index.html'):
            return self._send_file(WEB_ROOT / 'index.html')
        if req_path == '/styles.css':
            return self._send_file(WEB_ROOT / 'styles.css')
        if req_path == '/app.js':
            return self._send_file(WEB_ROOT / 'app.js')

        if req_path.startswith('/vendor/'):
            target = _safe_child(WEB_ROOT / 'vendor', req_path[len('/vendor/'):])
            if target is None:
                return self._send_bytes(HTTPStatus.NOT_FOUND, b'Not found', 'text/plain')
            return self._send_file(target)

        if req_path in ('/urdf/piper_x_with_gripper.urdf', '/urdf/piper_description.urdf', f'/urdf/{self.runtime.urdf_path.name}'):
            if not self.runtime.urdf_path.is_file():
                return self._send_bytes(HTTPStatus.NOT_FOUND, b'URDF not found', 'text/plain')
            return self._send_file(self.runtime.urdf_path)

        if req_path.startswith('/urdf/agx_arm_urdf/'):
            target = _safe_child(AGX_URDF_ROOT, req_path[len('/urdf/agx_arm_urdf/'):]) if AGX_URDF_ROOT.is_dir() else None
            if target is None:
                return self._send_bytes(HTTPStatus.NOT_FOUND, b'Mesh not found', 'text/plain')
            return self._send_file(target)

        if req_path.startswith('/urdf/meshes/'):
            mesh_root = self.runtime.urdf_path.parent / 'meshes'
            target = _safe_child(mesh_root, req_path[len('/urdf/meshes/'):]) if mesh_root.is_dir() else None
            if target is None:
                return self._send_bytes(HTTPStatus.NOT_FOUND, b'Mesh not found', 'text/plain')
            return self._send_file(target)

        if req_path == '/api/config':
            return self._send_json(self.runtime.config_payload())

        if req_path == '/api/snapshot':
            payload, _ = self.runtime.event_payload(since_seq=0)
            return self._send_json(payload)

        if req_path == '/api/events':
            return self._serve_sse()

        if req_path.startswith('/api/camera/') and req_path.endswith('.jpg'):
            cam_name = req_path[len('/api/camera/'):-len('.jpg')]
            qs = parse_qs(parsed.query)
            try:
                after = int(qs['after'][0]) if 'after' in qs else -1
            except (ValueError, IndexError):
                after = -1
            return self._serve_jpeg(cam_name, after=after)

        if req_path.startswith('/stream/camera/') and req_path.endswith('.mjpg'):
            cam_name = req_path[len('/stream/camera/'):-len('.mjpg')]
            return self._serve_mjpeg(cam_name)

        return self._send_bytes(HTTPStatus.NOT_FOUND, b'Not found', 'text/plain')

    def _serve_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'keep-alive')
        self.end_headers()

        interval = 1.0 / max(1.0, float(self.runtime.config.refresh_hz))
        last_seq = 0
        try:
            while not self.runtime._stop.is_set():
                payload, last_seq = self.runtime.event_payload(since_seq=last_seq)
                chunk = f'data: {json.dumps(payload)}\n\n'.encode('utf-8')
                self.wfile.write(chunk)
                self.wfile.flush()
                time.sleep(interval)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _serve_jpeg(self, cam_name: str, *, after: int = -1) -> None:
        if cam_name not in self.runtime.camera_sources:
            return self._send_bytes(HTTPStatus.NOT_FOUND, b'Unknown camera', 'text/plain')
        deadline = time.monotonic() + 0.25
        frame_num, jpeg = self.runtime.camera_frame(cam_name)
        while (jpeg is None or frame_num == after) and time.monotonic() < deadline and not self.runtime._stop.is_set():
            time.sleep(0.01)
            frame_num, jpeg = self.runtime.camera_frame(cam_name)
        if jpeg is None or frame_num == after:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header('Content-Length', '0')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', str(len(jpeg)))
        self.send_header('X-Frame-Number', str(frame_num))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(jpeg)

    def _serve_mjpeg(self, cam_name: str) -> None:
        if cam_name not in self.runtime.camera_sources:
            return self._send_bytes(HTTPStatus.NOT_FOUND, b'Unknown camera', 'text/plain')

        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.end_headers()

        last_sent = -1
        try:
            while not self.runtime._stop.is_set():
                frame_num, jpeg = self.runtime.camera_frame(cam_name)
                if jpeg is not None and frame_num != last_sent:
                    header = (
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n'
                        + f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii')
                    )
                    self.wfile.write(header + jpeg + b'\r\n')
                    self.wfile.flush()
                    last_sent = frame_num
                else:
                    time.sleep(0.015)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _bind_http_server(host: str, port: int, handler_cls, *, attempts: int = 20):
    """Bind ``port``, or the next free port when that address is already in use.

    ``port`` 0 still asks the OS for any free port.
    """
    start = int(port)
    if start == 0:
        return _QuietThreadingHTTPServer((host, 0), handler_cls)
    last_error = None
    for candidate in range(start, start + attempts):
        try:
            return _QuietThreadingHTTPServer((host, candidate), handler_cls)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            last_error = exc
            print(
                f'[PiperX GUI] Port {candidate} is in use, trying {candidate + 1}',
                flush=True,
            )
    raise last_error


def create_server(
    config: GuiConfig,
    *,
    host: str = '127.0.0.1',
    port: int = 8768,
    urdf_path: Path | str | None = None,
) -> tuple[ThreadingHTTPServer, PiperXWebRuntime, str]:
    """Create and start the background SHM runtime + HTTP server without blocking."""
    runtime = PiperXWebRuntime(config, urdf_path=urdf_path)
    runtime.start()
    handler_cls = partial(_RequestHandler, runtime=runtime)
    try:
        server = _bind_http_server(host, int(port), handler_cls)
    except BaseException:
        runtime.close()
        raise
    actual_port = int(server.server_address[1])
    display_host = '127.0.0.1' if host in ('0.0.0.0', '') else host
    url = f'http://{display_host}:{actual_port}'
    return server, runtime, url


def launch_web_gui(
    config: GuiConfig,
    *,
    host: str = '127.0.0.1',
    port: int = 8765,
    urdf_path: Path | str | None = None,
    open_browser: bool = True,
) -> None:
    """Serve the split-screen PiperX Three.js URDF + camera/joint monitor."""
    server, runtime, url = create_server(config, host=host, port=port, urdf_path=urdf_path)
    print(f'[PiperX GUI] Serving split-screen monitor at {url}', flush=True)
    print(f'[PiperX GUI] Joint SHM: shm://{runtime.joint_source.shm_name}', flush=True)
    if runtime.camera_sources:
        cams = ', '.join(f'{k} -> shm://{v.shm_name}' for k, v in runtime.camera_sources.items())
        print(f'[PiperX GUI] Cameras:   {cams}', flush=True)
    print(f'[PiperX GUI] URDF:      {runtime.urdf_path}', flush=True)

    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n[PiperX GUI] Shutting down...', flush=True)
    finally:
        runtime.close()
        server.shutdown()
        server.server_close()
