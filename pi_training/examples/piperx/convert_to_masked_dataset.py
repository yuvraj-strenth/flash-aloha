#!/usr/bin/env python3
"""Copy a local PiperX LeRobot dataset with calibrated masks applied to its videos.

Run from ``pi_training``:
    uv run examples/piperx/convert_to_masked_dataset.py \
        --source-dir /path/to/lerobot/dataset \
        --repo-id <namespace>/piperx-single-masked \
        --masking-strategy end_effector

The destination is written under ``HF_LEROBOT_HOME`` and is never uploaded.
The default mask is ``calibration/masking/piperx/masking.tuned.yaml``.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import torch
import tyro

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SOURCE_ROOT = _REPO_ROOT / "src"
_KDL_PARSER_ROOT = _REPO_ROOT / "src/kdl_parser/kdl_parser_py"
_PIPERX_MASKING_CONFIG = _REPO_ROOT / "calibration/masking/piperx/masking.tuned.yaml"
for import_root in (_SOURCE_ROOT, _KDL_PARSER_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from utils.masking import Masker  # noqa: E402

IMAGE_WRITER_THREADS = 4
MAX_TIMESTEP_ERROR_FRACTION = 0.5
_DATASET_INDEX_FEATURES = {"episode_index", "frame_index", "index", "task_index"}


def _output_path(repo_id: str) -> Path:
    relative_path = Path(repo_id)
    if relative_path.is_absolute() or not relative_path.parts or any(
        part in {".", ".."} for part in relative_path.parts
    ):
        raise ValueError(f"Invalid local LeRobot repo ID: {repo_id!r}")
    return HF_LEROBOT_HOME / relative_path


def _validate_masking_dependencies(masker: Masker) -> None:
    if not masker.is_projected:
        return
    try:
        from kdl_parser_py.urdf import treeFromUrdfModel  # noqa: F401
        import PyKDL  # noqa: F401
        from urdf_parser_py.urdf import URDF  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"Masking strategy {masker.strategy!r} uses projected masks and requires PyKDL "
            "and the URDF parser packages for this Python interpreter. Install or build a "
            "matching PyKDL extension before converting."
        ) from exc


def _camera_features(dataset: LeRobotDataset, masker: Masker) -> dict[str, str]:
    camera_features = {}
    calibrated_cameras = set(masker.cameras)
    for key in dataset.meta.camera_keys:
        feature = dataset.features[key]
        if feature["dtype"] != "video":
            raise ValueError(f"{key}: expected a LeRobot video feature, got {feature['dtype']!r}")
        camera_name = key.rsplit(".", 1)[-1]
        if camera_name not in calibrated_cameras:
            raise ValueError(
                f"{key}: camera name {camera_name!r} is not in the PiperX calibration "
                f"({', '.join(sorted(calibrated_cameras))})"
            )
        if camera_name in camera_features.values():
            raise ValueError(f"More than one LeRobot feature maps to camera {camera_name!r}")
        camera_features[key] = camera_name

    if set(camera_features.values()) != calibrated_cameras:
        missing = sorted(calibrated_cameras - set(camera_features.values()))
        raise ValueError(f"Dataset is missing calibrated PiperX camera video(s): {', '.join(missing)}")
    return camera_features


def _numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _video_frame_hwc(frame, feature: dict, key: str) -> np.ndarray:
    """Convert LeRobot's decoded CxHxW RGB frame to the Masker HxWxC uint8 input."""
    image = _numpy(frame)
    shape = tuple(feature["shape"])
    if image.shape != shape or len(shape) != 3 or shape[0] != 3:
        raise ValueError(f"{key}: expected decoded RGB frame with shape {shape}, got {image.shape}")
    if image.dtype == np.uint8:
        pass
    elif np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"{key}: expected finite float video pixels in [0, 1]")
        image = np.rint(image * 255).astype(np.uint8)
    else:
        raise ValueError(f"{key}: expected uint8 or normalized float video pixels, got {image.dtype}")
    return np.ascontiguousarray(image.transpose(1, 2, 0))


def _episode_rows(dataset: LeRobotDataset):
    episodes = sorted(dataset.meta.episodes.items())
    starts = dataset.episode_data_index["from"].tolist()
    ends = dataset.episode_data_index["to"].tolist()
    if len(episodes) != len(starts) or len(episodes) != len(ends):
        raise ValueError("LeRobot episode metadata and data index disagree")
    for position, (episode_index, episode_metadata) in enumerate(episodes):
        start, end = starts[position], ends[position]
        expected_length = episode_metadata["length"]
        if end - start != expected_length:
            raise ValueError(f"Episode {episode_index}: metadata length does not match its data rows")
        yield episode_index, range(start, end)


def main(
    source_dir: Path,
    repo_id: str,
    *,
    masking_strategy: str,
    masking_config: Path = _PIPERX_MASKING_CONFIG,
    dry_run: bool = False,
) -> None:
    """Copy a local LeRobot dataset while masking calibrated PiperX camera videos."""
    source_dir = source_dir.expanduser().resolve()
    info_path = source_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot metadata not found under source directory: {source_dir}")
    with info_path.open(encoding="utf-8") as stream:
        source_info = json.load(stream)
    fps = source_info.get("fps")
    if type(fps) is not int or fps <= 0:
        raise ValueError(f"{info_path}: expected a positive integer FPS, got {fps!r}")
    # Match the raw PiperX exporter and allow normal capture timestamp jitter.
    tolerance_s = MAX_TIMESTEP_ERROR_FRACTION / fps

    output_path = _output_path(repo_id).resolve()
    if output_path == source_dir or output_path.is_relative_to(source_dir):
        raise ValueError("Output dataset must not be the source directory or one of its subdirectories")
    if output_path.exists():
        raise FileExistsError(f"Output dataset already exists; refusing to overwrite: {output_path}")

    masker = Masker(masking_strategy, config_path=masking_config.expanduser().resolve())
    _validate_masking_dependencies(masker)
    if not any(
        kind in operation
        for operation in masker.operations
        for kind in ("project", "region", "blank")
    ):
        raise ValueError(f"Masking strategy {masking_strategy!r} does not contain any image-masking operation")
    source = LeRobotDataset(
        repo_id=source_dir.name,
        root=source_dir,
        tolerance_s=tolerance_s,
        download_videos=False,
    )
    camera_features = _camera_features(source, masker)
    missing_videos = [
        source.root / source.meta.get_video_file_path(episode_index, key)
        for episode_index in source.meta.episodes
        for key in source.meta.video_keys
        if not (source.root / source.meta.get_video_file_path(episode_index, key)).is_file()
    ]
    if missing_videos:
        raise FileNotFoundError(f"Source LeRobot video file is missing: {missing_videos[0]}")
    if "observation.state" not in source.features:
        raise ValueError("LeRobot dataset is missing the required observation.state feature")
    if tuple(source.features["observation.state"]["shape"]) != (7,):
        raise ValueError(
            "PiperX masking requires a 7D observation.state (six joints followed by gripper); "
            f"got {source.features['observation.state']['shape']}"
        )

    print(
        f"Validated {source.num_episodes} episode(s), {source.num_frames} frame(s), "
        f"and cameras {', '.join(camera_features.values())}."
    )
    if dry_run:
        print("Dry run: no output dataset was created.")
        return

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_path,
        fps=source.fps,
        robot_type=source.meta.robot_type,
        features=deepcopy(source.features),
        use_videos=True,
        tolerance_s=source.tolerance_s,
        image_writer_threads=IMAGE_WRITER_THREADS,
        video_backend=source.video_backend,
    )
    dataset.meta.info["tolerance_s"] = dataset.tolerance_s

    try:
        special_features = _DATASET_INDEX_FEATURES | {"timestamp"} | set(source.meta.camera_keys)
        for episode_index, row_indices in _episode_rows(source):
            print(f"Masking episode {episode_index} ...", flush=True)
            for row_index in row_indices:
                # LeRobot performs its normal timestamp/tolerance validation while decoding.
                item = source[row_index]
                state = _numpy(item["observation.state"]).reshape(-1)
                if state.shape != (7,):
                    raise ValueError(
                        f"Episode {episode_index}, row {row_index}: expected 7D state, got {state.shape}"
                    )

                images = {
                    camera_features[key]: _video_frame_hwc(item[key], source.features[key], key)
                    for key in camera_features
                }
                masked_images, _ = masker.mask(images, state)

                frame = {
                    "timestamp": np.asarray([float(_numpy(item["timestamp"]).reshape(-1)[0])], dtype=np.float32),
                    "task": item["task"],
                }
                for key in source.features:
                    if key not in special_features:
                        frame[key] = _numpy(item[key])
                for key, camera_name in camera_features.items():
                    frame[key] = masked_images[camera_name]
                dataset.add_frame(frame)

            dataset.episode_buffer["timestamp"] = [
                float(_numpy(value).reshape(-1)[0]) for value in dataset.episode_buffer["timestamp"]
            ]
            dataset.save_episode()
        print(f"Saved {dataset.num_episodes} masked episode(s) locally to {output_path}")
        print("No data was uploaded.")
    finally:
        dataset.stop_image_writer()


if __name__ == "__main__":
    tyro.cli(main)
