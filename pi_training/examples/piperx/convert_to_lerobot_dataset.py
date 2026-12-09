#!/usr/bin/env python3
"""Convert Flash-Aloha raw PiperX recordings to a local LeRobot v2.1 dataset.

Run from ``pi_training``:
    uv run examples/piperx/convert_to_lerobot_dataset.py \
        --data-dir ../data/piperx_single \
        --repo-id <namespace>/piperx-single

The dataset is written under ``HF_LEROBOT_HOME``. This script never uploads it.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import tyro

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SOURCE_ROOT = _REPO_ROOT / "src"
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from data_processing.episode_data import clear_episode_cache  # noqa: E402
from data_processing.episode_data import open_episode  # noqa: E402
from recording.recording_alignment import audit_episode_data  # noqa: E402
from contracts.standard_image_processing import lerobot_pi05_native_rgb  # noqa: E402

IMAGE_WRITER_THREADS = 4
MAX_TIMESTEP_ERROR_FRACTION = 0.5


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _recording_dirs(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Raw dataset directory does not exist: {data_dir}")
    return sorted(path.parent for path in data_dir.rglob("control.zarr") if path.is_dir())


def _skip_reason(recording_dir: Path, manifest: dict) -> str | None:
    reasons = []
    if manifest.get("complete") is not True:
        reasons.append("manifest is incomplete")
    if manifest.get("retained") is False:
        reasons.append("manifest retained flag is false")
    if manifest.get("alignable") is not True:
        reasons.append("manifest does not mark recording as alignable")

    report_path = recording_dir / "alignment_report.json"
    if not report_path.is_file():
        reasons.append("alignment_report.json is missing")
    else:
        report = _read_json(report_path)
        if report.get("alignable") is not True:
            reasons.append("alignment report is not alignable")
        if report.get("errors"):
            reasons.extend(report["errors"])

    quality_errors = manifest.get("quality_errors") or []
    if quality_errors:
        reasons.extend(quality_errors)
    return "; ".join(dict.fromkeys(reasons)) or None


def _camera_shape(recording_dir: Path, camera: str) -> tuple[int, int]:
    attrs_path = recording_dir / f"{camera}.zarr" / ".zattrs"
    attrs = _read_json(attrs_path)
    config = attrs.get("camera_configs", {}).get("main")
    if not isinstance(config, dict):
        raise ValueError(f"{attrs_path}: missing main camera configuration")
    width, height = config.get("width"), config.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError(f"{attrs_path}: invalid camera dimensions")
    if config.get("type") != "rgb":
        raise ValueError(f"{attrs_path}: expected RGB camera data")
    return height, width


def _validate_piperx_manifest(manifest: dict, recording_dir: Path) -> None:
    arms = manifest.get("metadata", {}).get("robot_contract", {}).get("arms", {})
    if not arms or any(arm.get("model") != "PiperX" for arm in arms.values()):
        raise ValueError(f"{recording_dir}: manifest does not describe PiperX arms")


def _prepare_recordings(data_dir: Path) -> tuple[list[tuple[Path, dict]], list[tuple[Path, str]]]:
    accepted = []
    skipped = []
    expected_cameras = None
    expected_fps = None
    expected_shapes = None

    for recording_dir in _recording_dirs(data_dir):
        manifest_path = recording_dir / "manifest.json"
        if not manifest_path.is_file():
            skipped.append((recording_dir, "manifest.json is missing"))
            continue

        manifest = _read_json(manifest_path)
        reason = _skip_reason(recording_dir, manifest)
        if reason:
            skipped.append((recording_dir, reason))
            continue

        try:
            _validate_piperx_manifest(manifest, recording_dir)
            report = audit_episode_data(recording_dir)
            if not report["alignable"]:
                raise ValueError("; ".join(report["errors"]))

            cameras = manifest.get("camera_names")
            if not isinstance(cameras, list) or not cameras or len(set(cameras)) != len(cameras):
                raise ValueError("manifest must contain unique camera names")
            cameras = tuple(sorted(cameras))
            fps_value = float(manifest["fps"])
            if not np.isfinite(fps_value) or fps_value <= 0 or not fps_value.is_integer():
                raise ValueError(f"LeRobot requires a positive integer FPS, got {fps_value}")
            fps = int(fps_value)
            shapes = {camera: _camera_shape(recording_dir, camera) for camera in cameras}

            with open_episode(recording_dir) as episode:
                if episode.qpos.ndim != 2 or episode.qpos.shape[1] != 7:
                    raise ValueError(f"expected a 7D PiperX state, got shape {episode.qpos.shape}")
                if episode.qvel.shape != episode.qpos.shape or episode.actions.shape != episode.qpos.shape:
                    raise ValueError("qpos, qvel, and commanded_action dimensions do not match")
                if set(episode.images) != set(cameras):
                    raise ValueError("episode camera streams do not match the manifest")
                if episode.fps != fps:
                    raise ValueError(f"episode FPS {episode.fps} differs from manifest FPS {fps}")

                if len(episode.timestamps) > 1:
                    timestep_error = np.abs(np.diff(episode.timestamps) - 1.0 / fps)
                    max_error = float(timestep_error.max())
                    tolerance = MAX_TIMESTEP_ERROR_FRACTION / fps
                    if max_error > tolerance:
                        raise ValueError(
                            f"source timestep deviation {max_error:.6f}s exceeds "
                            f"LeRobot tolerance {tolerance:.6f}s"
                        )

            if expected_cameras is not None and cameras != expected_cameras:
                raise ValueError(f"camera set differs from earlier episodes: {cameras}")
            if expected_fps is not None and fps != expected_fps:
                raise ValueError(f"FPS differs from earlier episodes: {fps} != {expected_fps}")
            if expected_shapes is not None and shapes != expected_shapes:
                raise ValueError(f"camera dimensions differ from earlier episodes: {shapes}")

            expected_cameras = cameras
            expected_fps = fps
            expected_shapes = shapes
            accepted.append((recording_dir, manifest))
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
            skipped.append((recording_dir, str(exc)))
        finally:
            clear_episode_cache()

    return accepted, skipped


def _repo_output_path(repo_id: str) -> Path:
    repo_path = Path(repo_id)
    if repo_path.is_absolute() or not repo_path.parts or any(part in {".", ".."} for part in repo_path.parts):
        raise ValueError(f"Invalid local LeRobot repo ID: {repo_id!r}")
    return HF_LEROBOT_HOME / repo_path


def _features(camera_shapes: dict[str, tuple[int, int]]) -> dict:
    joint_names = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": [joint_names],
        },
        "observation.velocity": {
            "dtype": "float32",
            "shape": (7,),
            "names": [joint_names],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": [joint_names],
        },
    }
    for camera, (height, width) in camera_shapes.items():
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": (3, height, width),
            "names": ["channels", "height", "width"],
        }
    return features


def main(
    data_dir: Path,
    repo_id: str,
    *,
    task: str | None = None,
    dry_run: bool = False,
) -> None:
    """Convert complete, aligned PiperX raw recordings to local LeRobot format."""
    data_dir = data_dir.expanduser().resolve()
    output_path = _repo_output_path(repo_id)
    recordings, skipped = _prepare_recordings(data_dir)

    print(f"Validated {len(recordings)} recording(s) for export from {data_dir}")
    for recording_dir, reason in skipped:
        print(f"SKIP {recording_dir.name}: {reason}")
    if not recordings:
        raise ValueError("No complete, aligned PiperX recordings are available to export")
    if dry_run:
        print("Dry run: no LeRobot dataset was created.")
        return
    if output_path.exists():
        raise FileExistsError(f"Output dataset already exists; refusing to overwrite: {output_path}")

    cameras = tuple(sorted(recordings[0][1]["camera_names"]))
    camera_shapes = {camera: _camera_shape(recordings[0][0], camera) for camera in cameras}
    fps = int(float(recordings[0][1]["fps"]))
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_path,
        fps=fps,
        robot_type="piperx",
        features=_features(camera_shapes),
        use_videos=True,
        tolerance_s=MAX_TIMESTEP_ERROR_FRACTION / fps,
        image_writer_threads=IMAGE_WRITER_THREADS,
    )
    # Carry the export's playback tolerance into training without changing capture timestamps.
    dataset.meta.info["tolerance_s"] = dataset.tolerance_s

    try:
        for recording_dir, manifest in recordings:
            recording_task = task or manifest.get("rollout_task_name") or manifest.get("metadata", {}).get("task_name")
            if not isinstance(recording_task, str) or not recording_task.strip():
                raise ValueError(f"{recording_dir}: no task label; pass --task to supply one")
            print(f"Exporting {recording_dir.name} ({manifest['sample_count']} rows) ...", flush=True)
            with open_episode(recording_dir) as episode:
                for index in range(len(episode.timestamps)):
                    images = episode.frame_bundle(index, cameras)
                    frame = {
                        "observation.state": np.asarray(episode.qpos[index], dtype=np.float32),
                        "observation.velocity": np.asarray(episode.qvel[index], dtype=np.float32),
                        "action": np.asarray(episode.actions[index], dtype=np.float32),
                        "timestamp": np.asarray(
                            [episode.timestamps[index]], dtype=np.float32
                        ),
                        "task": recording_task,
                    }
                    for camera in cameras:
                        # The shared raw reader returns BGR; LeRobot stores RGB.
                        frame[f"observation.images.{camera}"] = lerobot_pi05_native_rgb(images[camera])
                    dataset.add_frame(frame)
            # LeRobot v2.1 validates timestamp features as shape (1,), but its
            # episode sync check expects a flat timestamp column.
            dataset.episode_buffer["timestamp"] = [
                float(value[0]) for value in dataset.episode_buffer["timestamp"]
            ]
            dataset.save_episode()
            clear_episode_cache()

        dataset.stop_image_writer()
    except BaseException:
        dataset.stop_image_writer()
        raise
    finally:
        clear_episode_cache()

    print(f"Saved {dataset.num_episodes} episode(s) locally to {output_path}")
    print("No data was uploaded.")


if __name__ == "__main__":
    tyro.cli(main)
