"""Read the reBot with the motors left off and save the home pose.

The arm is not enabled and this is not gravity compensation. Support it, pose
it, then press Enter. The file is the radian pose the Pi0.5 rollout moves to
before the policy starts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/thor/flash-aloha")
CONTROL_ROOT = Path("/home/thor/strenth-flow/vendor/reBotArm_control_py")
SDK_SRC = Path("/home/thor/strenth-flow/vendor/rebot_arm_sdk/src")
HARDWARE_YAML = CONTROL_ROOT / "config" / "rebotarm_dm.yaml"
OUT = ROOT / "calibration" / "start_positions" / "rebot_b601.npz"

sys.path[:0] = [str(CONTROL_ROOT), str(SDK_SRC)]
from rebot_arm_sdk import RebotArmSDK  # noqa: E402


def main() -> None:
    if not HARDWARE_YAML.is_file():
        raise SystemExit(f"Hardware config not found: {HARDWARE_YAML}")
    sdk = RebotArmSDK(hardware_yaml=str(HARDWARE_YAML))
    try:
        sdk.connect(enable_motors=False)
        print("Motors are off. Support the arm, set the arm and the gripper, then press Enter.")
        input()
        gripper = sdk.get_gripper_position()
        if gripper is None or not np.isfinite(gripper):
            raise SystemExit("Gripper position was not available")
        arm = np.asarray(sdk.get_joints(), dtype=np.float64).reshape(-1)
        if arm.shape != (6,) or not np.isfinite(arm).all():
            raise SystemExit(f"Refusing to save arm joints {arm}")
        pose = np.concatenate([arm, [float(gripper)]])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            OUT,
            left_qpos=pose,
            qpos=pose,
            gripper=np.array([float(gripper)], dtype=np.float64),
            arms=np.array(["left"]),
        )
    finally:
        sdk.close()
    print(f"Saved {OUT}")
    print("arm radians", np.array2string(pose[:6], precision=3, separator=" "))
    print(f"gripper radians {pose[6]:.3f}")


if __name__ == "__main__":
    main()
