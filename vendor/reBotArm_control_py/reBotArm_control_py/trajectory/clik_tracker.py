"""reBot-DevArm CLIK 跟踪模块。

基于阻尼最小二乘（DLS）的闭环逆运动学（CLIK）跟踪笛卡尔轨迹，
通过零空间投影实现关节限位避让。与 C++ trajectory_planner_geodesic.cpp
中的 trackTrajectory() 完全对齐。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from ..kinematics.joint_limits import validate_position_limits


@dataclass
class IKParams:
    """CLIK 跟踪参数"""

    max_iter: int = 200
    tolerance: float = 1e-4
    damping: float = 1e-6
    step_size: float = 0.8


@dataclass
class JointTrajectoryPoint:
    """关节轨迹中的一个采样点。"""

    time: float
    q: np.ndarray
    ik_success: bool


def _joint_limit_grad(
    model: pin.Model,
    q: np.ndarray,
    position_limits: np.ndarray,
) -> np.ndarray:
    """关节限位梯度（零空间投影用）。"""
    g = np.zeros(model.nv)
    for joint in model.joints[1:]:
        if joint.nq != 1 or joint.nv != 1:
            continue
        lower, upper = position_limits[joint.idx_q]
        value = q[joint.idx_q]
        dl = value - lower
        dh = upper - value
        if np.isfinite(lower) and np.isfinite(upper) and dl > 1e-6 and dh > 1e-6:
            g[joint.idx_v] = (dh - dl) / (dl * dh)
    return g


def _clamp_config(q: np.ndarray, position_limits: np.ndarray) -> np.ndarray:
    """Clamp finite, bounded configuration axes to the active limits."""
    lo = position_limits[:, 0]
    hi = position_limits[:, 1]
    qc = q.copy()
    valid = np.isfinite(q) & np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
    qc[valid] = np.clip(q[valid], lo[valid], hi[valid])
    return qc


def track_trajectory(
    model: pin.Model,
    end_frame_id: int,
    traj,  # CartesianTrajectory — avoid circular import
    q_init: np.ndarray,
    ik_params: IKParams | None = None,
    null_gain: float = 0.0,
    position_limits: np.ndarray | None = None,
) -> list[JointTrajectoryPoint]:
    """用 CLIK（DLS 伪逆 + 零空间投影）跟踪笛卡尔轨迹。

    与 C++ trajectory_planner_geodesic.cpp 中的 trackTrajectory() 完全一致：
      - computeJointJacobians → log6 误差 → DLS 伪逆 → 零空间投影
      - 使用自适应阻尼 λ = damping * max(1.0, ||err|| * 10)（Levenberg-Marquardt 风格）
      - LDLT 分解求解 (JJᵀ + λI)dq = err

    参数:
        model:          Pinocchio 机器人模型。
        end_frame_id:   末端执行器帧 ID。
        traj:           笛卡尔轨迹（来自 :func:`sampler.plan_cartesian_geodesic_trajectory`）。
        q_init:         初始关节配置 (nq,)。
        ik_params:      IK 参数（默认 :class:`IKParams`）。
        null_gain:      零空间关节限位梯度增益，设为 0 则禁用。
        position_limits: 可选 ``(model.nq, 2)`` 运行时关节限位；省略时使用模型限位。

    返回:
        关节轨迹点列表，每个点含时间、关节角和 IK 收敛标记。
    """
    if ik_params is None:
        ik_params = IKParams()

    limits = validate_position_limits(model, position_limits)
    q = q_init.astype(float).copy()
    if q.shape != (model.nq,) or not np.isfinite(q).all():
        raise ValueError(f"q_init must be a finite vector of length {model.nq}")
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("q_init is outside position_limits")
    data = model.createData()
    J = np.zeros((6, model.nv))
    err = np.zeros(6)
    result: list[JointTrajectoryPoint] = []

    for pt in traj.points():
        converged = False
        for _ in range(ik_params.max_iter):
            pin.computeJointJacobians(model, data, q)
            pin.updateFramePlacements(model, data)

            oMf = data.oMf[end_frame_id]
            err = pin.log6(oMf.inverse() * pt.pose).vector

            if np.linalg.norm(err) < ik_params.tolerance:
                converged = True
                break

            J = pin.getFrameJacobian(
                model, data, end_frame_id, pin.ReferenceFrame.LOCAL
            )
            err_norm = np.linalg.norm(err)
            lam = ik_params.damping * max(1.0, err_norm * 10.0)
            JJT = J @ J.T
            JJT[np.diag_indices_from(JJT)] += lam
            dq = ik_params.step_size * J.T @ np.linalg.solve(JJT, err)

            if null_gain > 0.0:
                g = _joint_limit_grad(model, q, limits)
                dq += null_gain * (g - J.T @ np.linalg.solve(JJT, J @ g))

            q = _clamp_config(pin.integrate(model, q, dq), limits)

        result.append(JointTrajectoryPoint(pt.time, q.copy(), converged))

    return result
