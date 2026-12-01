from __future__ import annotations

import numpy as np
import pinocchio as pin

from reBotArm_control_py.kinematics import compute_fk, load_robot_model
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams, solve_ik

from .config import Calibration, JOINT_NAMES, vector
from .errors import ConfigurationError, IKError, MotionAbortedError
from .trajectory import cubic_spline
from .types import Pose


def transform(pose):
    if not isinstance(pose, Pose):
        pose = Pose(*vector(pose, 6, "pose"))
    p = pose.as_tuple()
    return pin.SE3(pin.rpy.rpyToMatrix(*p[3:]), np.array(p[:3]))


def as_pose(t):
    return Pose(*t.translation, *pin.rpy.matrixToRpy(t.rotation))


class Kinematics:
    def __init__(self, hardware):
        self.model = load_robot_model(str(hardware.urdf))
        self.frame = hardware.frame
        self.frame_id = self.model.getFrameId(self.frame)
        if self.frame_id >= len(self.model.frames):
            raise ConfigurationError(f"TCP frame {self.frame!r} is missing from the URDF")
        # The existing IK solver operates on the first six scalar arm DoFs.
        for i, name in enumerate(JOINT_NAMES):
            joint_id = self.model.getJointId(name)
            joint = self.model.joints[joint_id]
            if not joint_id or joint.nq != 1 or joint.nv != 1 or joint.idx_q != i or joint.idx_v != i:
                raise ConfigurationError("URDF must begin with six scalar B601 arm joints")
        self.default_calibration = Calibration(np.zeros(6), self.model.lowerPositionLimit[:6].copy(),
            self.model.upperPositionLimit[:6].copy(), np.zeros(3), np.zeros(3))
        self.apply(self.default_calibration)

    def apply(self, calibration):
        self.calibration = calibration
        self.model.lowerPositionLimit[:6] = calibration.lower
        self.model.upperPositionLimit[:6] = calibration.upper
        self.tcp = pin.SE3(pin.rpy.rpyToMatrix(*calibration.tcp_rpy), calibration.tcp_xyz)

    def full_q(self, joints):
        q = pin.neutral(self.model)
        q[:6] = joints
        return q

    def check(self, joints):
        q = vector(joints, 6, "joints")
        lower, upper = self.calibration.lower, self.calibration.upper
        outside = np.flatnonzero((q < lower - 1e-9) | (q > upper + 1e-9))
        if outside.size:
            details = "; ".join(
                f"{JOINT_NAMES[i]}={q[i]:.6f} rad (allowed [{lower[i]:.6f}, {upper[i]:.6f}])"
                for i in outside
            )
            raise ConfigurationError(f"Joint position is outside calibrated limits: {details}")
        return q

    def fk(self, joints):
        _, _, homogeneous = compute_fk(self.model, self.full_q(joints), frame_name=self.frame)
        return pin.SE3(homogeneous) * self.tcp

    def ik(self, target, seed):
        target_frame = target * self.tcp.inverse()
        result = solve_ik(self.model, self.model.createData(), self.frame_id, target_frame,
                          self.check(seed), IKParams(max_iter=1000, tolerance=1e-6),
                          controlled_joints=6, position_only=False)
        if not result.success:
            raise IKError(f"IK did not converge (error={result.error:.3g})")
        q = self.check(result.q)
        error = pin.log6(self.fk(q).inverse()*target).vector
        if np.linalg.norm(error[:3]) > 1e-5 or np.linalg.norm(error[3:]) > 1e-5:
            raise IKError("IK solution does not reproduce the requested calibrated TCP pose")
        return q

    def gravity(self, joints):
        return np.asarray(pin.computeGeneralizedGravity(
            self.model, self.model.createData(), self.full_q(joints)))[:6].copy()

    def cartesian_path(self, start, target, tcp_vel, tcp_acc, angular_vel, angular_acc, joint_vel, joint_acc):
        origin = self.fk(start)
        delta = target.translation-origin.translation
        rotation = pin.log3(origin.rotation.T @ target.rotation)
        distance, angle = np.linalg.norm(delta), np.linalg.norm(rotation)
        duration = max(.02, 1.875*distance/tcp_vel, np.sqrt(10*np.sqrt(3)/3*distance/tcp_acc),
                       1.875*angle/angular_vel, np.sqrt(10*np.sqrt(3)/3*angle/angular_acc))

        def reference(t):
            u = t/duration
            s = 10*u**3 - 15*u**4 + 6*u**5
            return pin.SE3(origin.rotation @ pin.exp3(rotation*s), origin.translation+delta*s)

        # Refine geometry before execution. Timing is subsequently stretched,
        # preserving the joint spline and all solved poses.
        count = max(3, int(np.ceil(duration/.02))+1)
        for _ in range(4):
            if count > 20001:
                raise IKError("Cartesian path exceeds the 20,001-sample planning limit")
            times = np.linspace(0, duration, count)
            points, seed = [], np.array(start)
            for t in times:
                if getattr(self, "cancelled", lambda: False)():
                    raise MotionAbortedError("Cartesian planning aborted")
                seed = self.ik(reference(t), seed)
                points.append(seed)
            path = cubic_spline(points, times)
            path.validate_positions(self.calibration.lower, self.calibration.upper)
            valid = True
            for left, right in zip(times[:-1], times[1:]):
                for fraction in (.25, .5, .75):
                    t = left+(right-left)*fraction
                    actual = self.fk(path.sample(t)[0])
                    expected = reference(t)
                    if (np.linalg.norm(actual.translation-expected.translation) > 1e-4 or
                        np.linalg.norm(pin.log3(actual.rotation.T @ expected.rotation)) > 1e-4):
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                break
            count = 2*count-1
        else:
            raise IKError("Cartesian interpolation could not meet the 0.1 mm / 0.1 mrad path tolerance")

        path = path.limit_rates(joint_vel, joint_acc)
        # Check actual TCP derivatives of the joint interpolant, rather than
        # assuming that the ideal Cartesian reference bounds also bound it.
        sample_times = np.linspace(0, path.duration, max(201, 4*count))
        poses = [self.fk(path.sample(t)[0]) for t in sample_times]
        step = sample_times[1]-sample_times[0]
        positions = np.array([p.translation for p in poses])
        v = np.gradient(positions, step, axis=0, edge_order=2)
        a = np.gradient(v, step, axis=0, edge_order=2)
        omega = np.array([pin.log3(b.rotation @ a.rotation.T)/step for a, b in zip(poses, poses[1:])])
        alpha = np.gradient(omega, step, axis=0, edge_order=2)
        factor = max(1., np.max(np.linalg.norm(v, axis=1))/tcp_vel,
                     np.sqrt(np.max(np.linalg.norm(a, axis=1))/tcp_acc),
                     np.max(np.linalg.norm(omega, axis=1))/angular_vel,
                     np.sqrt(np.max(np.linalg.norm(alpha, axis=1))/angular_acc))
        return path.scaled(factor*1.02)
