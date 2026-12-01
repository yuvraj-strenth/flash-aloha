"""Pi0.5 server request checks. These tests do not load weights or open a socket."""
import numpy as np
import pytest

from inference.serve_pi05_policy import (
    PUBLISHED_CAMERAS,
    REBOT_ROBOT_CONTRACT,
    degrees_to_wire,
    pi05_image_contract,
    publish_pi05_contract,
    require_letterboxed_images,
    wire_state_to_degrees,
)


FEATURES = {
    "observation.images.d415": {"shape": [3, 480, 640]},
    "observation.images.d405": {"shape": [3, 480, 640]},
}


def test_pi05_contract_is_the_224_letterbox():
    contract = pi05_image_contract(FEATURES)
    assert contract["profile"] == "openpi_letterbox_224"
    assert contract["model_image_shape"] == [224, 224, 3]
    assert contract["resize_owner"] == "client"
    assert list(contract["cameras"]) == ["d415", "d405"]


def test_published_contract_renames_cameras_without_changing_order():
    contract, features = publish_pi05_contract(FEATURES)
    assert features == ["d415", "d405"]
    assert list(contract["cameras"]) == ["video_overhead", "video_left"]
    assert [PUBLISHED_CAMERAS[name] for name in features] == list(contract["cameras"])
    assert contract["profile"] == "openpi_letterbox_224"
    assert REBOT_ROBOT_CONTRACT["arms"]["left"]["model"] == "RebotB601"


def test_radians_round_trip_the_policy_degree_frame():
    radians = np.array([0.1, -1.0, 0.5, 0.0, 0.2, -0.3, -1.5], np.float32)
    degrees = wire_state_to_degrees(radians, "rad")
    np.testing.assert_allclose(degrees, np.degrees(radians), rtol=0, atol=1e-5)
    back = degrees_to_wire(degrees, "rad")
    np.testing.assert_allclose(back, radians, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(wire_state_to_degrees(degrees, "deg"), degrees)


def test_server_rejects_a_frame_it_would_have_to_resize():
    contract = pi05_image_contract(FEATURES)
    native = {camera["request_key"]: np.zeros(tuple(camera["source_shape"]), np.uint8)
              for camera in contract["cameras"].values()}
    obs = {"client/image_preprocessing_sha256": contract["fingerprint"]["sha256"], **native}
    with pytest.raises(ValueError, match="does not resize"):
        require_letterboxed_images(obs, contract)
