#!/usr/bin/env python3
"""Measure a RealSense color stream directly, without the camera server.

Example: python scripts/cameras/realsense_fps.py --serial 410622064950 --fps 60
"""
import argparse
import sys
import time


def window_metrics(samples):
    """Samples are (host seconds, camera milliseconds, frame number, clock domain)."""
    pairs = list(zip(samples, samples[1:]))
    host_intervals = [b[0] - a[0] for a, b in pairs]
    timestamp_intervals = [b[1] - a[1] for a, b in pairs]
    timestamp_valid = all(
        b[3] == a[3] and delta > 0
        for (a, b), delta in zip(pairs, timestamp_intervals)
    )
    return {
        'received_fps': len(pairs) / sum(host_intervals),
        'timestamp_fps': (
            1000 * len(pairs) / sum(timestamp_intervals) if timestamp_valid else None
        ),
        'min_interval_ms': min(host_intervals) * 1000,
        'max_interval_ms': max(host_intervals) * 1000,
        'sequence_gaps': sum(max(0, b[2] - a[2] - 1) for a, b in pairs),
    }


def frame_metadata(frame, rs):
    # SDK units: actual_fps is FPS * 1000; actual_exposure is microseconds.
    fields = []
    for name, label, divisor in (
        ('actual_fps', 'metadata_fps', 1000),
        ('actual_exposure', 'exposure_us', 1),
        ('gain_level', 'gain', 1),
        ('auto_exposure', 'auto_exposure', 1),
    ):
        key = getattr(rs.frame_metadata_value, name)
        value = (
            f'{frame.get_frame_metadata(key) / divisor:g}'
            if frame.supports_frame_metadata(key) else 'n/a'
        )
        fields.append(f'{label}={value}')
    return ' '.join(fields)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Stop any camera server using this serial first. Ctrl+C stops capture.',
    )
    parser.add_argument('--serial', required=True, help='RealSense serial number')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30, help='Requested color FPS (default: 30)')
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.fps) <= 0:
        parser.error('--width, --height and --fps must be positive')
    if not args.serial.strip():
        parser.error('--serial must not be empty')
    try:
        import pyrealsense2 as rs
    except ImportError:
        parser.exit(1, 'pyrealsense2 is required; use the lerobot_env2 Python environment.\n')

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    started = False
    try:
        profile = pipeline.start(config)
        started = True
        device = profile.get_device()
        for name in ('name', 'serial_number', 'firmware_version', 'usb_type_descriptor'):
            key = getattr(rs.camera_info, name)
            print(f'{name}: {device.get_info(key) if device.supports(key) else "n/a"}')
        stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        print(f'Active color: {stream.width()}x{stream.height()} {stream.format()} '
              f'configured_fps={stream.fps()}')
        print('Received FPS uses the host clock; timestamp FPS uses frame timestamps. '
              'Sequence gaps count missing frame numbers, not their cause.')
        print('Reporting every second. Ctrl+C to stop.', flush=True)
        samples = []
        total_frames = total_gaps = 0
        while True:
            frame = pipeline.wait_for_frames(5000).get_color_frame()
            if not frame:
                continue
            sample = (time.perf_counter(), frame.get_timestamp(), frame.get_frame_number(),
                      frame.get_frame_timestamp_domain())
            total_frames += 1
            samples.append(sample)
            if len(samples) < 2 or samples[-1][0] - samples[0][0] < 1:
                continue
            stats = window_metrics(samples)
            total_gaps += stats['sequence_gaps']
            timestamp_fps = stats['timestamp_fps']
            timestamp_text = 'n/a (clock changed/reset)' if timestamp_fps is None else f'{timestamp_fps:.2f}'
            print(
                f'received_fps={stats["received_fps"]:.2f} timestamp_fps={timestamp_text} '
                f'host_interval_ms={stats["min_interval_ms"]:.1f}..{stats["max_interval_ms"]:.1f} '
                f'frames={total_frames} frame_no={sample[2]} sequence_gaps={total_gaps} '
                f'clock={sample[3]} {frame_metadata(frame, rs)}',
                flush=True,
            )
            samples = [sample]
    except KeyboardInterrupt:
        print('\nStopped.')
    except RuntimeError as exc:
        print(f'RealSense error: {exc}\nCheck the serial, supported mode, and camera ownership.',
              file=sys.stderr)
        return 1
    finally:
        if started:
            pipeline.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
