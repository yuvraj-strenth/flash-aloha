"""Explicitly opt in to demonstration motion with --move."""
import argparse
import time

from rebot_arm_sdk import MotionAbortedError, RebotArmSDK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", required=True, help="Hardware YAML path")
    parser.add_argument("--calibration", help="Session calibration YAML")
    parser.add_argument("--pid", help="Session PID YAML")
    parser.add_argument("--move", action="store_true", help="Execute small joint moves and abort")
    args = parser.parse_args()
    arm = RebotArmSDK(args.hardware)
    if args.calibration:
        arm.load_calibration(args.calibration)
    if args.pid:
        arm.load_pid(args.pid)
    with arm:
        print("Joints (rad):", arm.get_joints())
        print("TCP (m, rad):", arm.get_tcp_pose())
        if args.move:
            arm.move_joint("joint1", angle_deg=1, velocity_percent=20, acceleration_percent=20)
            handle = arm.move_joint("joint1", angle_deg=-1, velocity_percent=20,
                                    acceleration_percent=20, wait=False)
            time.sleep(.1)
            arm.abort()
            try:
                handle.result()
            except MotionAbortedError:
                print("Motion aborted; holding", arm.get_joints())
            input("Arm is holding. Press Enter to disable motors and close: ")


if __name__ == "__main__":
    main()
