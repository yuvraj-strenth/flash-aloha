"""Polynomial joint paths with analytic bounds and uniform time scaling."""
from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as poly

from .errors import ConfigurationError, StopLimitError


class PolynomialPath:
    """Piecewise power-basis polynomial; coefficients use local seconds."""

    def __init__(self, times, coefficients):
        self.times = np.asarray(times, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.duration = float(self.times[-1])

    def sample(self, time):
        t = float(np.clip(time, 0, self.duration))
        index = min(np.searchsorted(self.times, t, side="right") - 1, len(self.coefficients)-1)
        c = self.coefficients[max(0, index)]
        local = t - self.times[max(0, index)]
        return tuple(np.array([poly.polyval(local, poly.polyder(row, order)) for row in c])
                     for order in range(3))

    def bounds(self, order=0):
        size = self.coefficients.shape[1]
        low, high = np.full(size, np.inf), np.full(size, -np.inf)
        for width, segment in zip(np.diff(self.times), self.coefficients):
            for i, row in enumerate(segment):
                c = poly.polyder(row, order)
                roots = poly.polyroots(poly.polyder(c))
                ts = [0.0, width] + [float(r.real) for r in roots
                    if abs(r.imag) < 1e-9 and 0 < r.real < width]
                values = poly.polyval(ts, c)
                low[i], high[i] = min(low[i], min(values)), max(high[i], max(values))
        return low, high

    def validate_positions(self, lower, upper):
        low, high = self.bounds()
        if np.any(low < lower - 1e-9) or np.any(high > upper + 1e-9):
            raise ConfigurationError("Interpolated path exceeds joint limits (including between waypoints)")

    def scaled(self, factor):
        c = self.coefficients / float(factor) ** np.arange(self.coefficients.shape[-1])
        return PolynomialPath(self.times * factor, c)

    def limit_rates(self, vel, acc):
        vlow, vhigh = self.bounds(1)
        alow, ahigh = self.bounds(2)
        factor = max(1.0, float(np.max(np.maximum(abs(vlow), abs(vhigh)) / vel)),
                     float(np.sqrt(np.max(np.maximum(abs(alow), abs(ahigh)) / acc))))
        return self.scaled(factor * (1 + 1e-10))


def minimum_jerk(start, end, vel, acc, minimum_duration=0.02):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end-start
    duration = max(minimum_duration, float(np.max(1.875 * abs(delta) / vel)),
                   float(np.sqrt(np.max((10*np.sqrt(3)/3) * abs(delta) / acc))))
    c = np.zeros((1, len(start), 6))
    c[0, :, 0] = start
    c[0, :, 3] = 10*delta/duration**3
    c[0, :, 4] = -15*delta/duration**4
    c[0, :, 5] = 6*delta/duration**5
    return PolynomialPath([0, duration], c)


def cubic_spline(points, times):
    """Clamped C2 interpolating spline, stationary at its two endpoints."""
    q = np.asarray(points, dtype=float)
    times = np.asarray(times, dtype=float)
    h = np.diff(times)
    if len(q) < 2 or len(times) != len(q) or np.any(h <= 0):
        raise ConfigurationError("Spline requires increasing knots and at least two points")
    n = len(q)
    # Tridiagonal solve, O(n) memory/time per axis (Cartesian paths can be long).
    diag = np.empty(n)
    below, above = np.zeros(n), np.zeros(n)
    rhs = np.zeros_like(q)
    slopes = np.diff(q, axis=0) / h[:, None]
    diag[0], above[0], rhs[0] = 2*h[0], h[0], 6*slopes[0]
    below[-1], diag[-1], rhs[-1] = h[-1], 2*h[-1], -6*slopes[-1]
    for i in range(1, n-1):
        below[i], diag[i], above[i] = h[i-1], 2*(h[i-1]+h[i]), h[i]
        rhs[i] = 6*(slopes[i]-slopes[i-1])
    for i in range(1, n):
        ratio = below[i]/diag[i-1]
        diag[i] -= ratio*above[i-1]
        rhs[i] -= ratio*rhs[i-1]
    second = np.empty_like(q)
    second[-1] = rhs[-1]/diag[-1]
    for i in range(n-2, -1, -1):
        second[i] = (rhs[i]-above[i]*second[i+1])/diag[i]
    c = np.empty((n-1, q.shape[1], 4))
    c[:, :, 0] = q[:-1]
    c[:, :, 1] = slopes - h[:, None]*(2*second[:-1]+second[1:])/6
    c[:, :, 2] = second[:-1]/2
    c[:, :, 3] = (second[1:]-second[:-1])/(6*h[:, None])
    return PolynomialPath(times, c)


def waypoint_path(start, waypoints, vel, acc, lower, upper):
    points = [np.asarray(start)]
    for point in waypoints:
        if not np.allclose(point, points[-1], rtol=0, atol=1e-12):
            points.append(np.asarray(point))
    if len(points) == 1:
        return minimum_jerk(start, start, vel, acc)
    times = [0.0]
    for a, b in zip(points, points[1:]):
        times.append(times[-1] + max(0.02, float(np.max(abs(b-a)/vel))))
    path = cubic_spline(points, times)
    path.validate_positions(lower, upper)
    return path.limit_rates(vel, acc)


def timed_waypoint_path(start, waypoints, times, velocities, accelerations,
                        vel_limit, acc_limit, lower, upper, *,
                        enforce_rate_limits=True):
    """Interpolate a timed joint trajectory without changing its geometry."""
    q = np.asarray(waypoints, dtype=float)
    t = np.asarray(times, dtype=float)
    start = np.asarray(start, dtype=float)
    if q.ndim != 2 or q.shape[1:] != (len(start),):
        raise ConfigurationError("Timed waypoints must contain six-joint rows")
    if t.shape != (len(q),):
        raise ConfigurationError("Timed positions and times must align")
    if len(q) < 2 or not np.isfinite(q).all() or not np.isfinite(t).all():
        raise ConfigurationError("Timed trajectory contains no finite waypoints")
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ConfigurationError("Timed trajectory times must strictly increase")
    supplied_rates = velocities is not None or accelerations is not None
    if supplied_rates and (velocities is None or accelerations is None):
        raise ConfigurationError(
            "Timed velocities and accelerations must be supplied together"
        )
    if supplied_rates:
        v = np.asarray(velocities, dtype=float)
        a = np.asarray(accelerations, dtype=float)
        if v.shape != q.shape or a.shape != q.shape:
            raise ConfigurationError(
                "Timed positions, velocities and accelerations must align"
            )
        if not np.isfinite(v).all() or not np.isfinite(a).all():
            raise ConfigurationError("Timed trajectory rates must be finite")
    if t[0] > 1e-9:
        q = np.vstack((start, q))
        t = np.r_[0.0, t]
        if supplied_rates:
            v = np.vstack((np.zeros_like(start), v))
            a = np.vstack((np.zeros_like(start), a))
    elif not np.allclose(q[0], start, rtol=0, atol=1e-3):
        raise ConfigurationError(
            "Timed trajectory first point does not match measured joints"
        )
    else:
        q[0] = start

    if supplied_rates:
        coefficients = np.empty((len(q) - 1, len(start), 6))
        for index, duration in enumerate(np.diff(t)):
            coefficients[index, :, :3] = np.column_stack(
                (q[index], v[index], a[index] / 2)
            )
            rhs = np.column_stack((
                q[index + 1]
                - q[index]
                - v[index] * duration
                - a[index] * duration**2 / 2,
                v[index + 1] - v[index] - a[index] * duration,
                a[index + 1] - a[index],
            ))
            matrix = np.array((
                (duration**3, duration**4, duration**5),
                (3 * duration**2, 4 * duration**3, 5 * duration**4),
                (6 * duration, 12 * duration**2, 20 * duration**3),
            ))
            coefficients[index, :, 3:] = np.linalg.solve(
                matrix, rhs.T
            ).T
        path = PolynomialPath(t, coefficients)
    else:
        path = cubic_spline(q, t)
    path.validate_positions(lower, upper)
    if enforce_rate_limits:
        speed = np.maximum(*map(abs, path.bounds(1)))
        acceleration = np.maximum(*map(abs, path.bounds(2)))
        if np.any(speed > vel_limit + 1e-6):
            raise ConfigurationError(
                "Timed trajectory exceeds joint velocity limits"
            )
        if np.any(acceleration > acc_limit + 1e-6):
            raise ConfigurationError(
                "Timed trajectory exceeds joint acceleration limits"
            )
    return path


def braking_path(position, velocity, acc, lower, upper):
    """Each axis decelerates at its limit, then stays at its stopping position."""
    position, velocity = np.asarray(position), np.asarray(velocity)
    stop_times = abs(velocity)/acc
    times = np.unique(np.r_[0.0, stop_times, max(0.02, max(stop_times))])
    c = np.zeros((len(times)-1, len(position), 3))
    sign = np.sign(velocity)
    for i, t in enumerate(times[:-1]):
        elapsed = np.minimum(t, stop_times)
        c[i, :, 0] = position + velocity*elapsed - .5*sign*acc*elapsed**2
        c[i, :, 1] = np.where(t < stop_times, velocity-sign*acc*t, 0)
        c[i, :, 2] = np.where(t < stop_times, -.5*sign*acc, 0)
    path = PolynomialPath(times, c)
    try:
        path.validate_positions(lower, upper)
    except ConfigurationError as exc:
        raise StopLimitError("Insufficient joint travel for a stop at the configured acceleration") from exc
    return path
