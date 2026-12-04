#!/usr/bin/env python3
"""Live GUI for PiperX data collection visualization.

Displays real-time camera feeds read from camera-server POSIX shared memory
(``flash_aloha_cam_<name>``) alongside live graphs of the 6 PiperX joint angles
and linear gripper open/close width read from ``scripts/piperx_joint_stream.py``
POSIX shared memory (``piperx_joint_<role>_<can>``).
"""

from __future__ import annotations

import argparse
import bisect
from collections import deque
from dataclasses import dataclass
import math
from multiprocessing import resource_tracker
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parents[1]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from camera_utils.capture import SharedFrameReader
from config.task_config import CONFIG_ROOT, load_task_config, select_task_config
from recording.piperx_shm import PiperXJointStreamReader, shm_name_for_arm

DEFAULT_PIPERX_TASK = CONFIG_ROOT / 'tasks' / 'piperx_single.yaml'
DEFAULT_GRIPPER_MAX_M = 0.070
DEFAULT_WINDOW_SEC = 15.0
DEFAULT_REFRESH_HZ = 25.0
DEFAULT_STALE_MS = 300.0
JOINT_NAMES = ('Joint 1', 'Joint 2', 'Joint 3', 'Joint 4', 'Joint 5', 'Joint 6')
JOINT_COLORS = ('#58a6ff', '#3fb950', '#d29922', '#f778ba', '#a371f7', '#79c0ff')
GRIPPER_COLOR = '#ffa657'


def _unregister_shm_from_tracker(shm: Any) -> None:
    """Prevent read-only viewers from warning/unlinking owner-managed SHM on exit."""
    if shm is None:
        return
    name = getattr(shm, '_name', None)
    if not name:
        return
    try:
        resource_tracker.unregister(name, 'shared_memory')
    except Exception:
        pass


def format_gripper_state(width_m: float, *, max_width_m: float = DEFAULT_GRIPPER_MAX_M) -> dict[str, Any]:
    """Return linear gripper width (mm), normalized openness [0, 1], percent, and state label."""
    if max_width_m <= 0 or not math.isfinite(max_width_m):
        raise ValueError(f'max_width_m must be finite and positive, got {max_width_m}')
    val = float(width_m)
    if not math.isfinite(val):
        val = 0.0
    clamped = max(0.0, val)
    width_mm = clamped * 1000.0
    fraction = min(1.0, clamped / float(max_width_m))
    percent = fraction * 100.0
    if width_mm <= 3.0:
        label = 'CLOSED'
    elif fraction >= 0.90:
        label = 'OPEN'
    else:
        label = 'PARTIAL'
    return {
        'width_m': clamped,
        'width_mm': width_mm,
        'fraction': fraction,
        'percent': percent,
        'label': label,
    }


@dataclass(frozen=True)
class JointPollResult:
    status: str  # 'live' | 'waiting' | 'stale' | 'error'
    qpos: np.ndarray | None = None
    qvel: np.ndarray | None = None
    timestamp: float = 0.0
    wall_time: float = 0.0
    teaching: bool = False
    detail: str = ''


@dataclass(frozen=True)
class CameraPollResult:
    status: str  # 'live' | 'waiting' | 'error'
    frame: np.ndarray | None = None  # BGR uint8
    frame_number: int = -1
    timestamp: float = 0.0
    fps: float = 0.0
    age_ms: float | None = None
    detail: str = ''


class JointHistoryBuffer:
    """Thread-safe sliding-window buffer for 7-DOF PiperX joint + gripper state."""

    def __init__(self, window_sec: float = DEFAULT_WINDOW_SEC, maxlen: int = 6000):
        if window_sec <= 0:
            raise ValueError('window_sec must be positive')
        self.window_sec = float(window_sec)
        self._lock = threading.Lock()
        self._times: deque[float] = deque(maxlen=maxlen)
        self._qpos: deque[np.ndarray] = deque(maxlen=maxlen)
        self._qvel: deque[np.ndarray] = deque(maxlen=maxlen)
        self._last_teaching = False
        self._last_wall_time = 0.0
        self._sample_intervals: deque[float] = deque(maxlen=50)
        self._last_sample_ts: float | None = None

    def set_window_sec(self, window_sec: float) -> None:
        if window_sec <= 0:
            raise ValueError('window_sec must be positive')
        with self._lock:
            self.window_sec = float(window_sec)
            self._prune_locked()

    def clear(self) -> None:
        with self._lock:
            self._times.clear()
            self._qpos.clear()
            self._qvel.clear()
            self._sample_intervals.clear()
            self._last_sample_ts = None

    def append(self, timestamp: float, qpos: np.ndarray, qvel: np.ndarray | None = None,
               *, teaching: bool = False, wall_time: float = 0.0) -> bool:
        """Append a sample if its timestamp is newer than the previous sample."""
        ts = float(timestamp)
        pos = np.asarray(qpos, dtype=np.float64).reshape(7)
        vel = np.zeros(7, dtype=np.float64) if qvel is None else np.asarray(qvel, dtype=np.float64).reshape(7)
        with self._lock:
            if self._last_sample_ts is not None:
                dt = ts - self._last_sample_ts
                if dt <= 0:
                    self._last_teaching = bool(teaching)
                    self._last_wall_time = float(wall_time)
                    return False
                if dt < 1.0:
                    self._sample_intervals.append(dt)
            self._last_sample_ts = ts
            self._times.append(ts)
            self._qpos.append(pos.copy())
            self._qvel.append(vel.copy())
            self._last_teaching = bool(teaching)
            self._last_wall_time = float(wall_time)
            self._prune_locked()
            return True

    def _prune_locked(self) -> None:
        if not self._times:
            return
        cutoff = self._times[-1] - max(self.window_sec, 30.0)
        while self._times and self._times[0] < cutoff:
            self._times.popleft()
            self._qpos.popleft()
            self._qvel.popleft()

    def snapshot(self) -> dict[str, Any]:
        """Return relative time array ``[-window_sec, 0]`` and aligned qpos/qvel arrays."""
        with self._lock:
            if not self._times:
                return {
                    'rel_times': np.empty(0, dtype=np.float64),
                    'qpos': np.empty((0, 7), dtype=np.float64),
                    'qvel': np.empty((0, 7), dtype=np.float64),
                    'latest_qpos': None,
                    'latest_qvel': None,
                    'teaching': self._last_teaching,
                    'hz': 0.0,
                }
            latest_ts = self._times[-1]
            min_ts = latest_ts - self.window_sec
            times_list = list(self._times)
            start_idx = bisect.bisect_left(times_list, min_ts)
            rel_times = np.asarray(times_list[start_idx:], dtype=np.float64) - latest_ts
            qpos_arr = np.vstack(list(self._qpos)[start_idx:])
            qvel_arr = np.vstack(list(self._qvel)[start_idx:])
            mean_dt = float(np.mean(self._sample_intervals)) if self._sample_intervals else 0.0
            hz = (1.0 / mean_dt) if mean_dt > 0 else 0.0
            return {
                'rel_times': rel_times,
                'qpos': qpos_arr,
                'qvel': qvel_arr,
                'latest_qpos': qpos_arr[-1].copy(),
                'latest_qvel': qvel_arr[-1].copy(),
                'teaching': self._last_teaching,
                'hz': hz,
            }


class PiperXJointShmSource:
    """Non-owning reader for PiperX joint angles and gripper width in POSIX SHM."""

    def __init__(self, can_interface: str = 'can4', role: str = 'left', *,
                 max_age_s: float = 0.3, shm_name: str | None = None,
                 clock=time.monotonic):
        self.can_interface = str(can_interface)
        self.role = str(role)
        self.max_age_s = float(max_age_s)
        self.shm_name = shm_name or shm_name_for_arm(self.can_interface, self.role)
        self._clock = clock
        self._reader: PiperXJointStreamReader | None = None

    def _ensure_connected(self) -> bool:
        if self._reader is not None:
            return True
        try:
            reader = PiperXJointStreamReader(
                self.can_interface,
                self.role,
                max_age_s=self.max_age_s,
                name=self.shm_name,
                clock=self._clock,
            )
        except FileNotFoundError:
            return False
        _unregister_shm_from_tracker(getattr(reader, '_shm', None))
        self._reader = reader
        return True

    def poll(self) -> JointPollResult:
        if not self._ensure_connected():
            return JointPollResult(status='waiting', detail=f'Waiting for shm://{self.shm_name}')
        assert self._reader is not None
        try:
            sample = self._reader.read()
        except TimeoutError as exc:
            return JointPollResult(status='stale', detail=str(exc))
        except FileNotFoundError:
            self.close()
            return JointPollResult(status='waiting', detail=f'Waiting for shm://{self.shm_name}')
        except Exception as exc:
            self.close()
            return JointPollResult(status='error', detail=str(exc))
        return JointPollResult(
            status='live',
            qpos=sample['qpos'],
            qvel=sample['qvel'],
            timestamp=float(sample['timestamp']),
            wall_time=float(sample['wall_time']),
            teaching=bool(sample['teaching']),
        )

    def close(self) -> None:
        if self._reader is not None:
            reader, self._reader = self._reader, None
            try:
                reader.close()
            except Exception:
                pass


class CameraShmSource:
    """Non-owning reader for a camera-server POSIX SHM stream."""

    def __init__(self, camera_name: str, *, width: int | None = None,
                 height: int | None = None, reader_factory=SharedFrameReader,
                 clock=time.monotonic):
        self.display_name = str(camera_name)
        self.short_name = self.display_name.removeprefix('video_')
        self.shm_name = f'flash_aloha_cam_{self.short_name}'
        self.width = width
        self.height = height
        self._reader_factory = reader_factory
        self._clock = clock
        self._reader: Any = None
        self._last_frame: np.ndarray | None = None
        self._last_frame_number: int = -1
        self._last_timestamp: float = 0.0
        self._last_arrival_mono: float | None = None
        self._fps: float = 0.0

    def _connect(self) -> str | None:
        if self._reader is not None:
            return None
        try:
            reader = self._reader_factory(self.short_name, width=self.width, height=self.height)
            connected = reader.connect()
        except Exception as exc:
            return str(exc)
        if not connected:
            try:
                reader.close()
            except Exception:
                pass
            return 'waiting'
        self._reader = reader
        return None

    def poll(self) -> CameraPollResult:
        err = self._connect()
        if err == 'waiting':
            self._last_frame = None
            return CameraPollResult(status='waiting', detail=f'Waiting for shm://{self.shm_name}')
        if err is not None:
            self.close()
            return CameraPollResult(status='error', detail=err)

        try:
            frame, frame_number, timestamp = self._reader.read_frame()
        except Exception as exc:
            self.close()
            return CameraPollResult(status='error', detail=str(exc))

        now = self._clock()
        if frame is not None and frame_number >= 0:
            if self._last_arrival_mono is not None and frame_number > self._last_frame_number:
                dt = now - self._last_arrival_mono
                if dt > 0:
                    inst_fps = 1.0 / dt
                    self._fps = inst_fps if self._fps <= 0 else (0.8 * self._fps + 0.2 * inst_fps)
            self._last_arrival_mono = now
            self._last_frame = frame
            self._last_frame_number = int(frame_number)
            self._last_timestamp = float(timestamp)

        if self._last_frame is None:
            return CameraPollResult(status='waiting', detail=f'Connected to shm://{self.shm_name}, awaiting frames')

        # If a camera server restarted, the unlinked SHM inode stops advancing;
        # close after 2s without new frames so the next poll reattaches cleanly.
        if self._last_arrival_mono is not None and (now - self._last_arrival_mono) > 2.0 and (frame is None):
            self.close()
            self._last_arrival_mono = None
            return CameraPollResult(status='waiting', detail=f'Reconnecting to shm://{self.shm_name}')

        age_ms = max(0.0, (now - self._last_timestamp) * 1000.0) if self._last_timestamp > 0 else None
        return CameraPollResult(
            status='live',
            frame=self._last_frame,
            frame_number=self._last_frame_number,
            timestamp=self._last_timestamp,
            fps=self._fps,
            age_ms=age_ms,
        )

    def close(self) -> None:
        if self._reader is not None:
            reader, self._reader = self._reader, None
            try:
                reader.close()
            except Exception:
                pass


@dataclass(frozen=True)
class GuiConfig:
    can_interface: str
    role: str
    shm_name: str | None
    cameras: tuple[str, ...]
    width: int | None
    height: int | None
    window_sec: float
    gripper_max_m: float
    refresh_hz: float
    stale_ms: float
    task_name: str | None


def _load_task_if_specified(task_config: str | None):
    if task_config is None:
        if DEFAULT_PIPERX_TASK.is_file():
            return load_task_config(DEFAULT_PIPERX_TASK)
        return None
    candidate = Path(task_config).expanduser()
    task = (
        load_task_config(candidate)
        if candidate.is_file() or '/' in task_config or candidate.suffix in ('.yaml', '.yml')
        else select_task_config(task_config)
    )
    if task is None:
        raise ValueError(f'Unknown task config {task_config!r}')
    return task


def resolve_gui_config(argv: list[str] | None = None) -> GuiConfig:
    parser = build_parser()
    args = parser.parse_args(argv)

    task = None if args.no_task_config else _load_task_if_specified(args.task_config)
    can_interface = 'can4'
    role = 'left'
    cameras: tuple[str, ...] = ('video_overhead', 'video_left')
    window_sec = DEFAULT_WINDOW_SEC
    task_name = None

    if task is not None:
        doc = task.as_dict()
        if doc['robot']['type'] != 'piperx':
            raise ValueError(f'{task.source} is not a piperx task (got {doc["robot"]["type"]!r})')
        arms = doc['robot']['arms']
        chosen_role = args.role if args.role is not None else next(iter(arms))
        if chosen_role not in arms:
            raise ValueError(f'Task {task.name} has no {chosen_role!r} arm')
        role = chosen_role
        can_interface = str(arms[role]['can_interface'])
        cameras = tuple(doc['cameras']['names'])
        max_dur = doc.get('collection', {}).get('max_duration_seconds')
        if max_dur:
            window_sec = float(max_dur)
        task_name = task.name

    if args.can is not None:
        can_interface = args.can
    if args.role is not None:
        role = args.role
    if args.cameras is not None:
        cameras = tuple(args.cameras)
    if args.window_sec is not None:
        window_sec = float(args.window_sec)

    return GuiConfig(
        can_interface=can_interface,
        role=role,
        shm_name=args.shm_name,
        cameras=cameras,
        width=args.width,
        height=args.height,
        window_sec=window_sec,
        gripper_max_m=float(args.gripper_max_mm) / 1000.0,
        refresh_hz=float(args.refresh_hz),
        stale_ms=float(args.stale_ms),
        task_name=task_name,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Live GUI showing PiperX joint angles, linear gripper state, and SHM camera feeds.',
    )
    parser.add_argument(
        '--task-config', default=None,
        help='PiperX task YAML or name (defaults to piperx_single if present)',
    )
    parser.add_argument(
        '--no-task-config', action='store_true',
        help='Ignore default task config and rely solely on --can/--role/--cameras',
    )
    parser.add_argument('--can', default=None, help='SocketCAN interface (default from task or can4)')
    parser.add_argument('--role', default=None, choices=('left', 'right'), help='Arm role')
    parser.add_argument('--shm-name', default=None, help='Override PiperX joint SHM segment name')
    parser.add_argument(
        '--cameras', nargs='*', default=None,
        help='Camera names to read from flash_aloha_cam_<name> SHM (e.g. overhead left)',
    )
    parser.add_argument('--width', type=int, default=None, help='Expected camera width override')
    parser.add_argument('--height', type=int, default=None, help='Expected camera height override')
    parser.add_argument('--window-sec', type=float, default=None, help='Graph history window in seconds')
    parser.add_argument('--gripper-max-mm', type=float, default=70.0, help='Full-open gripper width in mm')
    parser.add_argument('--refresh-hz', type=float, default=DEFAULT_REFRESH_HZ, help='UI redraw rate in Hz')
    parser.add_argument('--stale-ms', type=float, default=DEFAULT_STALE_MS, help='Joint SHM staleness threshold in ms')
    parser.add_argument(
        '--ui', choices=('web', 'tk'), default='web',
        help='UI frontend: split-screen Three.js URDF web app (default) or legacy Tk window',
    )
    parser.add_argument('--host', default='127.0.0.1', help='Web UI bind host (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8765, help='Web UI port (default: 8765)')
    parser.add_argument('--no-browser', action='store_true', help='Do not auto-open the web browser')
    parser.add_argument('--urdf', default=None, help='Path to PiperX URDF file (default: calibration/urdf/agx_arm_urdf/piper_x_with_gripper.urdf)')
    return parser


class PiperXCollectionApp:
    """Tkinter dashboard rendering SHM camera streams, 6 joint waveforms, and linear gripper state."""

    BG = '#0d1117'
    PANEL_BG = '#161b22'
    CANVAS_BG = '#0b0f14'
    BORDER = '#30363d'
    TEXT = '#e6edf3'
    MUTED = '#8b949e'
    OK = '#3fb950'
    WARN = '#d29922'
    ERR = '#f85149'

    def __init__(self, root, config: GuiConfig):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk

        self._tk = tk
        self._Image = Image
        self._ImageTk = ImageTk
        self.root = root
        self.config = config
        self._paused = False
        self._use_degrees = False
        self._stop_event = threading.Event()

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
        self._status_lock = threading.Lock()
        self._cam_photos: dict[str, Any] = {}

        title_suffix = f' [{config.task_name}]' if config.task_name else ''
        self.root.title(f'PiperX Data Collection Monitor{title_suffix}')
        self.root.configure(bg=self.BG)
        self.root.geometry('1440x900')
        self.root.minsize(1024, 680)

        self._configure_styles(ttk)
        self._build_layout(tk, ttk)

        self._poller_thread = threading.Thread(target=self._poll_joints_loop, daemon=True)
        self._poller_thread.start()

        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self._schedule_tick()

    def _configure_styles(self, ttk) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use('clam')
        except Exception:
            pass
        style.configure('TFrame', background=self.BG)
        style.configure('Panel.TFrame', background=self.PANEL_BG)
        style.configure('TLabel', background=self.BG, foreground=self.TEXT, font=('TkDefaultFont', 10))
        style.configure('Panel.TLabel', background=self.PANEL_BG, foreground=self.TEXT, font=('TkDefaultFont', 10))
        style.configure('Muted.TLabel', background=self.PANEL_BG, foreground=self.MUTED, font=('TkDefaultFont', 9))
        style.configure('Header.TLabel', background=self.BG, foreground=self.TEXT, font=('TkDefaultFont', 13, 'bold'))

    def _build_layout(self, tk, ttk) -> None:
        top = tk.Frame(self.root, bg=self.PANEL_BG, highlightbackground=self.BORDER, highlightthickness=1)
        top.pack(fill='x', padx=10, pady=(10, 6))

        title = tk.Label(
            top,
            text=f'PiperX Collection Monitor  •  {self.config.role} ({self.config.can_interface})',
            bg=self.PANEL_BG, fg=self.TEXT, font=('TkDefaultFont', 12, 'bold'),
        )
        title.pack(side='left', padx=12, pady=8)

        self._joint_badge = tk.Label(
            top, text='SHM: WAITING', bg='#21262d', fg=self.WARN,
            font=('TkFixedFont', 10, 'bold'), padx=10, pady=3,
        )
        self._joint_badge.pack(side='left', padx=6, pady=8)

        self._teach_badge = tk.Label(
            top, text='TEACH: --', bg='#21262d', fg=self.MUTED,
            font=('TkFixedFont', 10, 'bold'), padx=10, pady=3,
        )
        self._teach_badge.pack(side='left', padx=6, pady=8)

        controls = tk.Frame(top, bg=self.PANEL_BG)
        controls.pack(side='right', padx=10, pady=6)

        tk.Label(controls, text='Window:', bg=self.PANEL_BG, fg=self.MUTED).pack(side='left', padx=(0, 4))
        self._window_var = tk.StringVar(value=f'{self.config.window_sec:g}s')
        window_menu = ttk.Combobox(
            controls, textvariable=self._window_var, values=('5s', '10s', '15s', '30s'),
            state='readonly', width=5,
        )
        window_menu.pack(side='left', padx=(0, 8))
        window_menu.bind('<<ComboboxSelected>>', self._on_window_change)

        self._unit_btn = tk.Button(
            controls, text='Units: rad', command=self._toggle_units,
            bg='#21262d', fg=self.TEXT, activebackground='#30363d', activeforeground=self.TEXT,
            relief='flat', padx=10, pady=3,
        )
        self._unit_btn.pack(side='left', padx=4)

        self._pause_btn = tk.Button(
            controls, text='Pause', command=self._toggle_pause,
            bg='#21262d', fg=self.TEXT, activebackground='#30363d', activeforeground=self.TEXT,
            relief='flat', padx=10, pady=3,
        )
        self._pause_btn.pack(side='left', padx=4)

        tk.Button(
            controls, text='Clear', command=self.history.clear,
            bg='#21262d', fg=self.TEXT, activebackground='#30363d', activeforeground=self.TEXT,
            relief='flat', padx=10, pady=3,
        ).pack(side='left', padx=4)

        # Main split: camera feeds (top) + joints/gripper (bottom)
        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        body.rowconfigure(0, weight=5)
        body.rowconfigure(1, weight=6)
        body.columnconfigure(0, weight=1)

        # Camera feeds strip
        cam_outer = tk.Frame(body, bg=self.BG)
        cam_outer.grid(row=0, column=0, sticky='nsew', pady=(0, 6))
        self._cam_widgets: dict[str, tuple[Any, Any]] = {}
        cam_names = list(self.camera_sources)
        if not cam_names:
            empty = tk.Label(
                cam_outer, text='No cameras configured', bg=self.PANEL_BG, fg=self.MUTED,
                highlightbackground=self.BORDER, highlightthickness=1,
            )
            empty.pack(fill='both', expand=True)
        else:
            for col, cam_name in enumerate(cam_names):
                cam_outer.columnconfigure(col, weight=1)
                cam_outer.rowconfigure(0, weight=1)
                card = tk.Frame(
                    cam_outer, bg=self.PANEL_BG,
                    highlightbackground=self.BORDER, highlightthickness=1,
                )
                card.grid(row=0, column=col, sticky='nsew', padx=(0 if col == 0 else 6, 0))
                hdr = tk.Frame(card, bg=self.PANEL_BG)
                hdr.pack(fill='x', padx=8, pady=(6, 2))
                tk.Label(
                    hdr, text=cam_name, bg=self.PANEL_BG, fg=self.TEXT,
                    font=('TkDefaultFont', 10, 'bold'),
                ).pack(side='left')
                meta_lbl = tk.Label(
                    hdr, text='waiting...', bg=self.PANEL_BG, fg=self.MUTED,
                    font=('TkFixedFont', 9),
                )
                meta_lbl.pack(side='right')
                canvas = tk.Canvas(card, bg=self.CANVAS_BG, highlightthickness=0)
                canvas.pack(fill='both', expand=True, padx=6, pady=(2, 6))
                self._cam_widgets[cam_name] = (canvas, meta_lbl)

        # Lower area: 6 joint graphs (left 3x2) + Gripper panel (right)
        telemetry = tk.Frame(body, bg=self.BG)
        telemetry.grid(row=1, column=0, sticky='nsew')
        telemetry.rowconfigure(0, weight=1)
        telemetry.columnconfigure(0, weight=3)
        telemetry.columnconfigure(1, weight=2)

        joints_grid = tk.Frame(telemetry, bg=self.BG)
        joints_grid.grid(row=0, column=0, sticky='nsew', padx=(0, 6))
        self._joint_widgets: list[tuple[Any, Any]] = []
        for idx in range(6):
            r, c = divmod(idx, 3)
            joints_grid.rowconfigure(r, weight=1)
            joints_grid.columnconfigure(c, weight=1)
            card = tk.Frame(
                joints_grid, bg=self.PANEL_BG,
                highlightbackground=self.BORDER, highlightthickness=1,
            )
            card.grid(
                row=r, column=c, sticky='nsew',
                padx=(0 if c == 0 else 6, 0),
                pady=(0 if r == 0 else 6, 0),
            )
            hdr = tk.Frame(card, bg=self.PANEL_BG)
            hdr.pack(fill='x', padx=8, pady=(5, 2))
            tk.Label(
                hdr, text=JOINT_NAMES[idx], bg=self.PANEL_BG, fg=JOINT_COLORS[idx],
                font=('TkDefaultFont', 10, 'bold'),
            ).pack(side='left')
            val_lbl = tk.Label(
                hdr, text='--', bg=self.PANEL_BG, fg=self.TEXT,
                font=('TkFixedFont', 9),
            )
            val_lbl.pack(side='right')
            canvas = tk.Canvas(card, bg=self.CANVAS_BG, highlightthickness=0)
            canvas.pack(fill='both', expand=True, padx=6, pady=(0, 6))
            self._joint_widgets.append((canvas, val_lbl))

        # Gripper linear close/open card
        gripper_card = tk.Frame(
            telemetry, bg=self.PANEL_BG,
            highlightbackground=self.BORDER, highlightthickness=1,
        )
        gripper_card.grid(row=0, column=1, sticky='nsew')

        ghdr = tk.Frame(gripper_card, bg=self.PANEL_BG)
        ghdr.pack(fill='x', padx=10, pady=(8, 4))
        tk.Label(
            ghdr, text='Gripper (Linear Close / Open)', bg=self.PANEL_BG,
            fg=GRIPPER_COLOR, font=('TkDefaultFont', 11, 'bold'),
        ).pack(side='left')
        self._gripper_state_pill = tk.Label(
            ghdr, text='--', bg='#21262d', fg=self.MUTED,
            font=('TkFixedFont', 10, 'bold'), padx=8, pady=2,
        )
        self._gripper_state_pill.pack(side='right')

        self._gripper_readout = tk.Label(
            gripper_card, text='Width: -- mm (--%)', bg=self.PANEL_BG, fg=self.TEXT,
            font=('TkFixedFont', 12, 'bold'),
        )
        self._gripper_readout.pack(anchor='w', padx=10, pady=(0, 4))

        self._gripper_gauge = tk.Canvas(
            gripper_card, height=84, bg=self.CANVAS_BG, highlightthickness=0,
        )
        self._gripper_gauge.pack(fill='x', padx=10, pady=(0, 6))

        self._gripper_plot = tk.Canvas(
            gripper_card, bg=self.CANVAS_BG, highlightthickness=0,
        )
        self._gripper_plot.pack(fill='both', expand=True, padx=10, pady=(0, 8))

    def _on_window_change(self, _event=None) -> None:
        raw = self._window_var.get().rstrip('s')
        try:
            self.history.set_window_sec(float(raw))
        except ValueError:
            pass

    def _toggle_units(self) -> None:
        self._use_degrees = not self._use_degrees
        self._unit_btn.configure(text='Units: deg' if self._use_degrees else 'Units: rad')

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self._pause_btn.configure(text='Resume' if self._paused else 'Pause')

    def _poll_joints_loop(self) -> None:
        while not self._stop_event.is_set():
            res = self.joint_source.poll()
            with self._status_lock:
                self._joint_status = res
            if res.status == 'live' and not self._paused and res.qpos is not None:
                self.history.append(
                    res.timestamp, res.qpos, res.qvel,
                    teaching=res.teaching, wall_time=res.wall_time,
                )
            self._stop_event.wait(0.01)

    def _schedule_tick(self) -> None:
        if self._stop_event.is_set():
            return
        self._render_tick()
        interval_ms = max(15, int(round(1000.0 / max(1.0, self.config.refresh_hz))))
        self.root.after(interval_ms, self._schedule_tick)

    def _render_tick(self) -> None:
        with self._status_lock:
            status = self._joint_status
        snap = self.history.snapshot()
        self._render_status_badges(status, snap)
        if not self._paused:
            self._render_cameras()
            self._render_joint_plots(snap)
            self._render_gripper(snap)

    def _render_status_badges(self, status: JointPollResult, snap: dict[str, Any]) -> None:
        if status.status == 'live':
            hz = snap['hz']
            hz_str = f'{hz:.0f} Hz' if hz > 0 else 'live'
            self._joint_badge.configure(
                text=f'SHM: {self.joint_source.shm_name} ({hz_str})',
                fg=self.OK,
            )
            if status.teaching:
                self._teach_badge.configure(text='TEACH: ON', fg=self.OK)
            else:
                self._teach_badge.configure(text='TEACH: OFF', fg=self.WARN)
        elif status.status == 'stale':
            self._joint_badge.configure(text=f'SHM: STALE ({self.joint_source.shm_name})', fg=self.WARN)
            self._teach_badge.configure(text='TEACH: --', fg=self.MUTED)
        elif status.status == 'waiting':
            self._joint_badge.configure(text=f'SHM: WAITING ({self.joint_source.shm_name})', fg=self.WARN)
            self._teach_badge.configure(text='TEACH: --', fg=self.MUTED)
        else:
            self._joint_badge.configure(text=f'SHM: ERROR ({status.detail[:40]})', fg=self.ERR)
            self._teach_badge.configure(text='TEACH: --', fg=self.MUTED)

    def _render_cameras(self) -> None:
        import cv2

        for cam_name, source in self.camera_sources.items():
            canvas, meta_lbl = self._cam_widgets[cam_name]
            res = source.poll()
            w = max(1, canvas.winfo_width())
            h = max(1, canvas.winfo_height())
            if res.status != 'live' or res.frame is None:
                meta_lbl.configure(text=res.status.upper(), fg=self.WARN if res.status == 'waiting' else self.ERR)
                canvas.delete('all')
                canvas.create_text(
                    w // 2, h // 2,
                    text=res.detail or f'Waiting for {source.shm_name}',
                    fill=self.MUTED, font=('TkDefaultFont', 10), width=max(100, w - 24),
                )
                continue

            age_txt = f'{res.age_ms:.0f} ms' if res.age_ms is not None else '-- ms'
            fps_txt = f'{res.fps:.1f} fps' if res.fps > 0 else '-- fps'
            meta_lbl.configure(text=f'{fps_txt}  |  #{res.frame_number}  |  age {age_txt}', fg=self.OK)

            fh, fw = res.frame.shape[:2]
            scale = min(w / max(1, fw), h / max(1, fh))
            disp_w = max(1, int(round(fw * scale)))
            disp_h = max(1, int(round(fh * scale)))
            rgb = cv2.cvtColor(res.frame, cv2.COLOR_BGR2RGB)
            if (disp_w, disp_h) != (fw, fh):
                rgb = cv2.resize(rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
            photo = self._ImageTk.PhotoImage(self._Image.fromarray(rgb))
            self._cam_photos[cam_name] = photo
            canvas.delete('all')
            canvas.create_image(w // 2, h // 2, image=photo, anchor='center')

    def _draw_timeseries(self, canvas, rel_times: np.ndarray, values: np.ndarray, *,
                         color: str, unit_label: str, fixed_min: float | None = None,
                         min_span: float = 0.2) -> None:
        canvas.delete('all')
        w = max(2, canvas.winfo_width())
        h = max(2, canvas.winfo_height())
        pad_l, pad_r, pad_t, pad_b = 46, 10, 10, 20
        pw = max(10, w - pad_l - pad_r)
        ph = max(10, h - pad_t - pad_b)

        win = self.history.window_sec
        if len(values) > 0:
            vmin = float(np.min(values)) if fixed_min is None else min(float(fixed_min), float(np.min(values)))
            vmax = float(np.max(values))
        else:
            vmin = 0.0 if fixed_min is not None else -1.0
            vmax = 1.0
        span = vmax - vmin
        if span < min_span:
            mid = 0.5 * (vmin + vmax)
            vmin = mid - 0.5 * min_span if fixed_min is None else fixed_min
            vmax = vmin + min_span if fixed_min is not None else mid + 0.5 * min_span
        else:
            margin = 0.1 * span
            if fixed_min is None:
                vmin -= margin
            vmax += margin

        # Grid & axes
        for frac in (0.0, 0.5, 1.0):
            y = pad_t + ph * (1.0 - frac)
            val = vmin + frac * (vmax - vmin)
            canvas.create_line(pad_l, y, pad_l + pw, y, fill='#1f2937', dash=(2, 3))
            canvas.create_text(
                pad_l - 4, y, text=f'{val:.2f}', anchor='e',
                fill=self.MUTED, font=('TkFixedFont', 8),
            )

        if vmin < 0.0 < vmax:
            y0 = pad_t + ph * (1.0 - (0.0 - vmin) / (vmax - vmin))
            canvas.create_line(pad_l, y0, pad_l + pw, y0, fill='#374151')

        canvas.create_rectangle(pad_l, pad_t, pad_l + pw, pad_t + ph, outline='#253041')
        canvas.create_text(pad_l, pad_t + ph + 10, text=f'-{win:g}s', anchor='w', fill=self.MUTED, font=('TkFixedFont', 8))
        canvas.create_text(pad_l + pw, pad_t + ph + 10, text=f'0s ({unit_label})', anchor='e', fill=self.MUTED, font=('TkFixedFont', 8))

        if len(rel_times) < 2:
            if len(values) == 0:
                canvas.create_text(pad_l + pw // 2, pad_t + ph // 2, text='No samples yet', fill=self.MUTED, font=('TkDefaultFont', 9))
            return

        xs = pad_l + ((rel_times + win) / win) * pw
        ys = pad_t + ph * (1.0 - (values - vmin) / (vmax - vmin))
        coords: list[float] = []
        step = max(1, len(xs) // max(1, pw))
        for x, y in zip(xs[::step], ys[::step]):
            coords.extend((float(x), float(y)))
        if step > 1 and len(xs) > 1:
            coords.extend((float(xs[-1]), float(ys[-1])))
        if len(coords) >= 4:
            canvas.create_line(*coords, fill=color, width=2.0, smooth=False)

    def _render_joint_plots(self, snap: dict[str, Any]) -> None:
        rel_times = snap['rel_times']
        qpos = snap['qpos']
        latest_qpos = snap['latest_qpos']
        latest_qvel = snap['latest_qvel']
        scale = (180.0 / math.pi) if self._use_degrees else 1.0
        unit_label = 'deg' if self._use_degrees else 'rad'
        min_span = 15.0 if self._use_degrees else 0.25

        for idx, (canvas, val_lbl) in enumerate(self._joint_widgets):
            if latest_qpos is not None:
                val = float(latest_qpos[idx]) * scale
                vel = float(latest_qvel[idx]) if latest_qvel is not None else 0.0
                val_lbl.configure(text=f'{val:+.3f} {unit_label}  ({vel:+.2f} r/s)')
            else:
                val_lbl.configure(text='--')
            series = qpos[:, idx] * scale if len(qpos) else np.empty(0, dtype=np.float64)
            self._draw_timeseries(
                canvas, rel_times, series,
                color=JOINT_COLORS[idx], unit_label=unit_label, min_span=min_span,
            )

    def _render_gripper(self, snap: dict[str, Any]) -> None:
        latest_qpos = snap['latest_qpos']
        if latest_qpos is None:
            self._gripper_state_pill.configure(text='NO DATA', fg=self.MUTED)
            self._gripper_readout.configure(text='Width: -- mm (--%)')
            self._draw_gripper_gauge(None)
        else:
            info = format_gripper_state(float(latest_qpos[6]), max_width_m=self.config.gripper_max_m)
            pill_color = self.ERR if info['label'] == 'CLOSED' else (self.OK if info['label'] == 'OPEN' else GRIPPER_COLOR)
            self._gripper_state_pill.configure(text=info['label'], fg=pill_color)
            self._gripper_readout.configure(
                text=f"Width: {info['width_mm']:.1f} mm  ({info['width_m']:.4f} m)  |  {info['percent']:.0f}% open",
            )
            self._draw_gripper_gauge(info)

        rel_times = snap['rel_times']
        qpos = snap['qpos']
        gripper_mm = qpos[:, 6] * 1000.0 if len(qpos) else np.empty(0, dtype=np.float64)
        max_mm = self.config.gripper_max_m * 1000.0
        self._draw_timeseries(
            self._gripper_plot, rel_times, gripper_mm,
            color=GRIPPER_COLOR, unit_label='mm', fixed_min=0.0, min_span=max(10.0, max_mm),
        )

    def _draw_gripper_gauge(self, info: dict[str, Any] | None) -> None:
        c = self._gripper_gauge
        c.delete('all')
        w = max(40, c.winfo_width())
        h = max(40, c.winfo_height())
        pad_x = 24
        track_w = max(20, w - 2 * pad_x)
        max_mm = self.config.gripper_max_m * 1000.0

        # Symmetric two-jaw linear visualizer + bottom progress bar
        cy = int(h * 0.40)
        center_x = w * 0.5
        max_half_gap = track_w * 0.42
        frac = 0.0 if info is None else info['fraction']
        half_gap = frac * max_half_gap
        jaw_w = 14
        jaw_h = 26

        # Guide rail
        c.create_line(center_x - max_half_gap - jaw_w, cy, center_x + max_half_gap + jaw_w, cy, fill='#30363d', width=4)
        c.create_line(center_x, cy - 16, center_x, cy + 16, fill='#374151', dash=(2, 2))

        jaw_color = self.MUTED if info is None else GRIPPER_COLOR
        # Left jaw
        c.create_rectangle(
            center_x - half_gap - jaw_w, cy - jaw_h // 2,
            center_x - half_gap, cy + jaw_h // 2,
            fill=jaw_color, outline='#e6edf3', width=1,
        )
        # Right jaw
        c.create_rectangle(
            center_x + half_gap, cy - jaw_h // 2,
            center_x + half_gap + jaw_w, cy + jaw_h // 2,
            fill=jaw_color, outline='#e6edf3', width=1,
        )

        # Linear progress bar underneath
        bar_y1 = int(h * 0.68)
        bar_y2 = bar_y1 + 10
        c.create_rectangle(pad_x, bar_y1, pad_x + track_w, bar_y2, fill='#1f2937', outline='#30363d')
        if info is not None and frac > 0:
            c.create_rectangle(pad_x, bar_y1, pad_x + track_w * frac, bar_y2, fill=GRIPPER_COLOR, outline='')

        c.create_text(pad_x, bar_y2 + 10, text='0 mm (Closed)', anchor='w', fill=self.MUTED, font=('TkFixedFont', 8))
        c.create_text(pad_x + track_w, bar_y2 + 10, text=f'{max_mm:g} mm (Open)', anchor='e', fill=self.MUTED, font=('TkFixedFont', 8))

    def close(self) -> None:
        self._stop_event.set()
        self.joint_source.close()
        for source in self.camera_sources.values():
            source.close()
        try:
            self.root.destroy()
        except Exception:
            pass


def launch_gui(config: GuiConfig) -> None:
    import tkinter as tk

    root = tk.Tk()
    app = PiperXCollectionApp(root, config)
    try:
        root.mainloop()
    finally:
        app.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = resolve_gui_config(argv)
    if args.ui == 'tk':
        launch_gui(config)
    else:
        from visualization.piperx_web_gui import launch_web_gui
        launch_web_gui(
            config,
            host=args.host,
            port=args.port,
            urdf_path=args.urdf,
            open_browser=not args.no_browser,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
