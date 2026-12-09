"""Offline checks for the standalone diagnostic; never open a camera."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location(
    'realsense_fps', Path(__file__).resolve().parents[1] / 'cameras/realsense_fps.py',
)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def test_rates_use_delivered_frames_and_report_sequence_gaps():
    samples = [
        (1.0, 1000, 10, 'hardware'),
        (1.1, 1100, 11, 'hardware'),
        (1.3, 1300, 13, 'hardware'),
    ]
    stats = diagnostic.window_metrics(samples)
    assert stats['received_fps'] == pytest.approx(2 / 0.3)
    assert stats['timestamp_fps'] == pytest.approx(2 / 0.3)
    assert stats['min_interval_ms'] == pytest.approx(100)
    assert stats['max_interval_ms'] == pytest.approx(200)
    assert stats['sequence_gaps'] == 1


@pytest.mark.parametrize('stamp,domain', [(900, 'hardware'), (1100, 'global')])
def test_timestamp_reset_or_domain_change_is_not_reported_as_fps(stamp, domain):
    stats = diagnostic.window_metrics([
        (1, 1000, 10, 'hardware'), (2, stamp, 11, domain),
    ])
    assert stats['timestamp_fps'] is None
    assert stats['received_fps'] == 1


def test_metadata_units_and_unsupported_fields():
    rs = SimpleNamespace(frame_metadata_value=SimpleNamespace(
        actual_fps='fps', actual_exposure='exposure', gain_level='gain', auto_exposure='auto',
    ))
    values = {'fps': 29970, 'exposure': 8000, 'gain': 16}
    frame = SimpleNamespace(
        supports_frame_metadata=lambda key: key in values,
        get_frame_metadata=lambda key: values[key],
    )
    assert diagnostic.frame_metadata(frame, rs) == (
        'metadata_fps=29.97 exposure_us=8000 gain=16 auto_exposure=n/a'
    )


@pytest.mark.parametrize('args', [[], ['--serial', ''], ['--serial', '123', '--fps', '0']])
def test_invalid_arguments_fail_before_loading_sdk(args):
    with pytest.raises(SystemExit) as error:
        diagnostic.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize('fail', [False, True])
def test_pipeline_stops_on_interrupt_or_capture_failure(monkeypatch, fail):
    events = []
    stream = SimpleNamespace(
        width=lambda: 640, height=lambda: 480, format=lambda: 'bgr8', fps=lambda: 30,
    )
    profile = SimpleNamespace(
        get_device=lambda: SimpleNamespace(supports=lambda key: False),
        get_stream=lambda key: SimpleNamespace(as_video_stream_profile=lambda: stream),
    )

    def wait(timeout):
        raise RuntimeError('capture failed') if fail else KeyboardInterrupt()

    pipeline = SimpleNamespace(
        start=lambda config: profile, wait_for_frames=wait,
        stop=lambda: events.append('stop'),
    )
    config = SimpleNamespace(
        enable_device=lambda serial: events.append(serial),
        enable_stream=lambda *args: events.append(args),
    )
    rs = SimpleNamespace(
        pipeline=lambda: pipeline, config=lambda: config,
        stream=SimpleNamespace(color='color'), format=SimpleNamespace(bgr8='bgr8'),
        camera_info=SimpleNamespace(
            name='name', serial_number='serial', firmware_version='firmware',
            usb_type_descriptor='usb',
        ),
    )
    monkeypatch.setitem(sys.modules, 'pyrealsense2', rs)
    assert diagnostic.main(['--serial', '123', '--fps', '60']) == int(fail)
    assert events == ['123', ('color', 640, 480, 'bgr8', 60), 'stop']
