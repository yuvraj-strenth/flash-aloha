# reBot B601 Python SDK

An object-oriented, session-based SDK that calls the local
`reBotArm_control_py` controller directly. It supports the six arm joints on
both B601 DM and RS hardware, plus the optional motor gripper.

## Install

From the workspace root, create and activate the project environment:

```bash
bash setup_env.sh
source .venv/bin/activate
```

Setup selects Python 3.10 or 3.11 and installs both local reBot packages,
the Star Arm dependencies, and pytest. It constrains the native robotics stack
to compatible versions. The Bash activation script automatically isolates ROS
Python/library overrides and user-site packages; `deactivate` restores your
previous settings. Run scripts with plain `python` while activated. See the
[project setup instructions](../README.md) for details.

The SDK requires the additive controller module
`reBotArm_control_py.actuator.runtime` in this checkout. The old released
controller wheel does not contain these hooks. Both legacy controller classes
retain their existing behaviour.

URDF/config assets currently belong to the controller checkout. Keep it installed
editably, or supply a hardware YAML with an absolute `urdf_path` when distributing
the SDK elsewhere. For custom YAMLs, a relative URDF path resolves relative to
the YAML directory first, then the controller project root. No working-directory
change or global configuration rewrite is needed.

## Start a session

```python
from rebot_arm_sdk import RebotArmSDK, Pose

arm = RebotArmSDK(
    hardware_yaml="config/robot/rebotarm_dm.yaml",
    joint_vel=0.8,   # maximum rad/s: scalar or six values
    joint_acc=1.0,   # maximum rad/s²: scalar or six values
)

# These operations are offline. The constructor does not open the bus.
arm.load_calibration("sdk/examples/calibration.example.yaml")
arm.load_pid("sdk/examples/pid_dm.example.yaml")

with arm:  # connect, read feedback, seed current-position hold, then enable
    print(arm.get_joints())
    print(arm.get_tcp_pose())
    arm.move_joint("joint1", angle_deg=1.0, velocity_percent=50)  # up to 0.4 rad/s
    arm.move_translate(x=0.001, y=0, z=0, velocity_percent=40, acceleration_percent=50)
# Context exit disables motors and closes the connection; it does not home.
```

Leaving out `hardware_yaml` uses the controller's `config/rebotarm.yaml`
selection. Explicit `connect()` / `close()`
are also available. Repeated `close()`
is harmless. Only one connected SDK instance may own a channel in a process.
Separate instances have independent calibration, models, PID overrides, and limits.

`policy_test.live` opens one feedback-only SDK session for supported manual
positioning. After a valid start pose, `arm_from_passive()` configures the arm
in PosVel and the gripper in MIT while motors are disabled. It loads hardware-YAML
gains, takes fresh feedback, seeds a hold at that pose, and enables torque on the
same open controller. The caller confirms the hold before policy streaming.

## Units and motion API

Arm vectors always contain **six values**, in `joint1` through `joint6` order.
The gripper never appears in an arm vector, even though the URDF has passive finger
joints. Returned joint values are immutable tuples. `Pose` is an immutable object
with `x`, `y`, `z`, `roll`, `pitch`, `yaw` and `as_tuple()`.

| Quantity | Unit / convention |
|---|---|
| Cartesian position / translation | metres |
| Joint angles and RPY | radians |
| `move_joint(..., angle_deg=...)` only | relative degrees |
| Joint and angular velocity / acceleration | rad/s and rad/s² |
| TCP linear velocity / acceleration | m/s and m/s² |
| Pose frame | robot base |
| RPY rotation | `Rz(yaw) @ Ry(pitch) @ Rx(roll)` |

The constructor's velocity and acceleration parameters are **session maxima in
physical units**. They cannot be exceeded by a motion-method override. The default
maxima are 0.5 rad/s and 1 rad/s² for joints, 0.05 m/s and 0.1 m/s² for TCP
translation, 0.5 rad/s and 1 rad/s² for TCP rotation, and 0.5 rad/s and 1 rad/s²
for the gripper. Set different maxima in the constructor as needed.

Motion methods take keyword-only `velocity_percent=100` and
`acceleration_percent=100`, plus `wait=True` and `timeout=None`.
`rate = session_maximum * percentage / 100`. Percentages must be finite,
greater than 0 and at most 100; invalid inputs are rejected, not clamped. Use
`abort()` to stop instead of passing 0. Joint methods accept a scalar percentage
or six per-joint percentages. Cartesian and gripper methods accept scalar rates.

For example, `RebotArmSDK(joint_vel=0.8)` with `velocity_percent=50` requests a
0.4 rad/s joint velocity limit. Short moves may never reach that limit. After
percentage scaling, joint velocity is also capped by the URDF and POS_VEL
controller `vlim`. A lower hardware cap can slow a move; a higher PID `vlim`
cannot raise the session maximum. Startup and hold commands respect these
caps too.

```python
arm.move_to_joint([q1, q2, q3, q4, q5, q6], velocity_percent=50, acceleration_percent=50)
arm.move_trajectory([waypoint1, waypoint2, waypoint3], velocity_percent=50, acceleration_percent=50)

arm.move_to_pose(x, y, z, roll, pitch, yaw,
                 velocity_percent=50, acceleration_percent=50,
                 angular_velocity_percent=40, angular_acceleration_percent=40)
arm.move_translate(dx, dy, dz, velocity_percent=50, acceleration_percent=50, frame="base")
arm.move_rotate(droll, dpitch, dyaw, velocity_percent=50, acceleration_percent=50, frame="tool")
arm.move_joint("joint3", angle_deg=2, velocity_percent=50, acceleration_percent=50)

joints = arm.calculate_inverse_kinematics(
    Pose(x, y, z, roll, pitch, yaw), seed=current_six_joints
)
```

`move_to_pose` scales both linear and angular maxima by the given percentages.
Its optional `angular_velocity_percent` and `angular_acceleration_percent` select
different percentages for rotation. `move_translate` scales the TCP linear
maxima; `move_rotate` scales the TCP angular maxima. Cartesian planning continues
to enforce the constructor joint maxima as well.

**API change:** motion-method arguments `joint_vel`, `joint_acc`, `tcp_vel`,
`tcp_acc`, `angular_vel`, `angular_acc`, `vel`, and `acc` have been replaced by
the explicit percentage keywords. Old absolute-rate keywords and positional
rate arguments raise `TypeError`; they are not silently interpreted as
percentages. Constructor parameter names and physical units are unchanged.
`RebotWrapper` uses the same percentage interface for named positions and direct
motion controls.

`calculate_inverse_kinematics` also accepts a six-element pose sequence. It does
not move hardware. Its default seed is measured joints when connected, or zero
clipped to calibrated limits offline. Supply a nearby seed to select a local IK
branch. Failed IK raises `IKError`; no failed solution is returned as a target.

Joint moves use synchronized minimum-jerk profiles. A waypoint list is an ordered
list of absolute **joint** configurations. A clamped cubic spline passes through
them with continuous velocity and acceleration and zero endpoint velocity.
Duplicate consecutive waypoints are removed. Any spline overshoot beyond limits
is rejected before execution rather than clipped. A reversal can require a joint
to reach zero speed even during a blended trajectory.

Cartesian motion follows a straight positional path and the shortest orientation
rotation, with IK solved along the entire path before sending it. Intermediate
IK failure rejects the whole command. Adaptive sampling checks the interpolated
TCP path to 0.1 mm / 0.1 mrad and numerically checks TCP derivative limits with a
2% timing margin. Joint polynomial limits are checked analytically. The planner
caps Cartesian paths at 20,001 samples. Translation preserves orientation;
rotation preserves TCP position. `frame="base"` uses base axes and `frame="tool"`
uses current TCP axes. Relative rotations compose matrices, not Euler sums.

## Completion, abort, and errors

Motion calls return a `MotionHandle`. `wait=True` waits for measured settling and
raises execution errors directly. `wait=False` still plans and validates the path
synchronously, then returns while the control thread executes it.

```python
from rebot_arm_sdk import MotionAbortedError

handle = arm.move_to_joint(target, wait=False)
print(handle.status)          # running / stopping / succeeded / aborted / failed
finished = handle.wait(0.1)   # bool; a wait timeout does not cancel motion
arm.abort()                  # wait for controlled stop and enabled hold
try:
    handle.result()           # returns the handle on success, otherwise raises
except MotionAbortedError:
    pass
```

`abort()` is thread-safe, cancels in-progress planning, and stops active arm and
gripper moves using their acceleration limits. It waits for measured settling,
then continuously commands the stopped positions until a new move or `close()`.
Repeated aborts are harmless. `close()` disables motors; use `abort()` when you
need an enabled hold.

If the acceleration-limited stop would exceed joint bounds, the SDK commands the
measured position with zero velocity instead, keeping torque enabled. This
fallback does not enforce the planned braking acceleration. After measured
settling, the motion handle reports `StopLimitError` (a `MotionError`); `abort()`
accepts this confirmed hold without faulting or closing the session. Failure to
settle or communicate still latches a fault.

By default, normal move completion requires 0.01 rad position error and 0.01 rad/s
estimated velocity for 0.1 s. Configure these through `position_tolerance`,
`velocity_tolerance`, and `settle_time`. Velocity is derived from position samples.
The optional constructor argument `gripper_position_tolerance` overrides only
the gripper's completion/stop position tolerance; when omitted it inherits
`position_tolerance`. It must be finite and positive. The teleop manager exposes
it through `gripper_position_tolerance_rad` in the teleop runtime config.
This does not change arm checks, speed/settling checks, gains, or travel limits.
For a verified acceptable stationary tracking offset, set this above the measured
offset; for example, 0.03 rad accommodates a 0.021684 rad offset. An object or
mechanical end stop requires checking contact and calibrated limits before
using a larger tolerance. A confirmed stop holds the measured position, which
can reduce gripping force if the fingers are pressing against an object.
Stop confirmation uses a full `settle_time` window after braking ends: every
position sample must be within `position_tolerance` of the stopping target, and
each motor's peak-to-peak position variation must be at most
`velocity_tolerance * settle_time` (0.001 rad with the defaults). This avoids
amplifying small encoder changes into large per-tick speed estimates, while
rejecting drift and oscillation larger than that bound. A gap between reads
longer than `settle_time` restarts the window. Braking still uses the instantaneous
velocity estimate; motion caps and braking acceleration are unchanged.
The installed motorbridge state API has no acquisition timestamp or sequence
counter, so repeated cached feedback cannot be distinguished from fresh identical
readings. The settling window does not establish motor-feedback freshness.
The default execution deadline is `max(5, 2 * planned_duration + 5)` seconds;
an explicit motion `timeout` starts after planning. Execution timeout initiates
a controlled stop before raising `MotionTimeoutError`. A stop has five additional
seconds to settle. A handle's `result(timeout=...)` only limits the caller's wait.

An unconfirmed stop reports the affected arm/gripper, the worst motor position
error with measured/target angles, window motion with its limit, the observed window duration, raw
estimated speed, and the original stop cause. A persistent position error points
to tracking, calibration, or contact; excessive window motion points to movement
or feedback variation. Use these diagnostics before changing tolerances. This
fault remains latched: support the follower, exit the manager with Ctrl+C (which
disables torque), correct the cause, and start a new session. `r` only restarts
streams in a healthy SDK session; it cannot clear a latched fault.

The arm and gripper can move concurrently. A second command for the same subsystem
raises `BusyError`; there is no implicit queue or target replacement. Calibration
and PID reloads are rejected while either subsystem is moving or planning.

Errors derive from `SDKError`: `ConfigurationError`, `ConnectionError`, `BusyError`,
`IKError`, `MotionError`, `MotionTimeoutError`, and `MotionAbortedError`. Transport
failures, invalid feedback, and failed PID writes latch a session fault and fail
active handles. A best-effort hold is attempted, but success is never reported
for a failed transport or an unconfirmed stop. Close/reconnect before resuming.

## Calibration and PID YAML

Files require `version: 1`. Updates validate before replacing session state;
omitted fields retain their current values. See [calibration example](examples/calibration.example.yaml).

```yaml
version: 1
joints:
  joint1:
    zero_offset_rad: 0.0
    lower_rad: -2.8
    upper_rad: 2.8
tcp_offset:
  xyz_m: [0.0, 0.0, 0.0]
  rpy_rad: [0.0, 0.0, 0.0]
# Supply actual measured actuator positions before percentage gripper control:
# gripper:
#   open_position_rad: <measured open endpoint>
#   closed_position_rad: <measured closed endpoint>
```

`calibrated_joint = motor_joint + zero_offset_rad`; targets use the inverse
conversion. Joint limits are expressed in calibrated coordinates and **replace**
the selected URDF bounds when supplied. Unspecified limits retain the URDF/current
values. The TCP transform is from the configured end-effector frame to the tool
tip; FK, IK, and motion all apply it. Reloading offsets preserves the physical
hold target. A connected reload rejects bounds that exclude the current position.
No file is rewritten and motor zero positions are never changed.

```python
arm.control_gripper(True, 50)   # halfway from current position toward open
arm.control_gripper(True, 50)   # halfway through the remaining opening travel
arm.control_gripper(False)     # all the way toward closed
arm.control_gripper(True, 50, velocity_percent=25, acceleration_percent=50)
# halfway toward open, at 25% of maximum speed and 50% of maximum acceleration
```

`percentage` is 0–100 and controls remaining **travel**, not force or speed.
`velocity_percent` and `acceleration_percent` scale the constructor gripper
maxima independently of travel. Both measured
gripper endpoints must be loaded initially. Without them, or without a configured
gripper, control raises a configuration error.

For a recorded motor angle, load a teleoperation config with gripper travel
bounds and use `arm.move_gripper_to_position(-4.4, velocity_percent=25)`. This
absolute move uses a minimum-jerk path, waits for measured settling by default,
and does not require semantic open/closed endpoint calibration.

PID YAML uses a joint-name mapping. Only the selected control mode is accepted
for each joint; the gripper uses MIT. See [DM example](examples/pid_dm.example.yaml)
and [RS example](examples/pid_rs.example.yaml).

- MIT accepts `kp` and `kd`.
- DM POS_VEL accepts `vel_kp`, `vel_ki`, `pos_kp`, `pos_ki`, and `vlim`.
- RS POS_VEL accepts `vel_kp`, `vel_ki`, `pos_kp`, and `vlim`.

Disconnected updates are staged until connection. MIT gains are sent with every
command. POS_VEL gains are written to runtime registers, with no flash-save call.
Original hardware gains are read before startup writes and restored on normal
close. Failed updates attempt rollback and report partial/rollback failures.
The session is faulted after a failed live PID transaction even if rollback
succeeds. Process termination or loss of communication can prevent restoration.

For compatibility, `move_trajactory`, `laod_calibtation`, and
`calcilate_inverse_kinematics` alias the correctly spelled methods.

## PosVel teleoperation

The standalone `core/teleop/teleop_manager.py` follows six Star Arm joints and
the calibrated handle/gripper using the existing shared-memory producer.
Run the producer in its own terminal, with
the Star Arm dependencies installed in that Python environment:

```bash
source .venv/bin/activate
python bots/star_arm/service.py --serial-port /dev/ttyUSB0
```

First run the two-step calibration script with the Star Arm service and the
teleoperation manager stopped. Calibration needs exclusive serial access:

```bash
python core/teleop/calibration.py
```

Support the follower arm and gripper before starting. Both remain torque-disabled
throughout calibration; there is no MIT tuning, gravity compensation, automatic
motion, or motor-zero reset.

1. Press Enter to teach arm limits or type `s` to reuse a valid saved
   `core/teleop/config/teleop.yaml`. Teaching polls all six joints as you move them through
   their intended usable ranges. Press Enter to save measured `lower_rad` and
   `upper_rad`, preserving `max_velocity_rad_s`.
2. Move the follower gripper to its open position and press Enter, then move it
   to its closed position and press Enter. The endpoints must differ by at least
   0.01 rad. Finally, place both arms in matching poses, move leader joint 7
   (handle, servo ID 6) to the desired switch angle, and press Enter. The script
   writes only the six arm offsets and their `scale` list to
   `core/teleop/config/joint_delta.json`. It writes the follower endpoints and
   leader switch angle to `core/teleop/config/teleop.yaml`.

Set paths and `calibration.skip_joint_limits` in
`core/teleop/config/runtime.yaml`. A missing
teleop config is created with the SDK's default velocity maxima when teaching arm
limits. The skip setting reuses a valid saved config without the initial prompt;
digital gripper capture and all arm offsets remain required. Invalid feedback, Ctrl+C, EOF, or
a failed write leaves that step's previous file unchanged. Already saved arm limits
remain saved if a later capture is cancelled. Digital gripper settings and arm
deltas are written together after step 2 succeeds. Calibration derives
`gripper.lower_rad` and `gripper.upper_rad` from the open/closed endpoints.
The YAML gripper speed is preserved, or defaults to 0.5 rad/s when the block is
missing. The manager uses the YAML bounds and speed for following.

The SDK supplies the feedback-only connection used by this workflow:

```python
with arm.connect(enable_motors=False):
    positions = arm.get_joints()
    gripper_position = arm.get_gripper_position()  # Radians; None if no gripper is configured.
```

It disables motors before requesting feedback and accepts finite measured
positions beyond the old software bounds, allowing new bounds to be taught.
The background thread reads feedback only; startup, idle, faults and `abort()`
send no motion targets. Motion methods, streaming and live PID writes are rejected.
For a PosVel session, `arm_from_passive()` can configure gains and enable a hold
at the measured pose without closing the serial connection. Other control-mode
changes still require closing the session.

Finish calibration before starting the producer. The delta file contains six finite
offsets named `joint1` through `joint6`, in radians, plus a `scale` list ordered
joint1–joint6. The configured scales are `[-1, -1, 1, 1, 1, -1]`. The manager uses
`target = scale * star_angle + joint_delta` for Star servo IDs 0–5. Servo ID 6
(the handle) is compared with the YAML switch angle. Scales must be six finite, nonzero numbers; older files
without `scale` retain the previous all-`+1` mapping. Scales change target positions;
the follower's configured speed limits stay fixed. **After changing scales, rerun calibration before
teleoperation:** old offsets do not preserve the matching pose with new scales.

Start the manager from the workspace root using the SDK environment:

```bash
source .venv/bin/activate
python core/teleop/teleop_manager.py
```

The manager only reads shared memory; it does not need the Star Arm serial SDK.
Paths to its default hardware YAML and delta file are relative to the script,
so execution does not depend on the current working directory. It creates a
temporary hardware-config copy with the requested port and `posvel` arm mode.
It does not rewrite shared hardware configuration; the gripper retains MIT control.

The SDK normally gets position limits from the selected URDF. With the default
DM hardware YAML, that is
`vendor/rebot_arm_control/urdf/DM/urdf/ReBot_Arm_DM.urdf`;
its joint2 range is `[-3.14, 0]` radians. SDK calibration files can replace those
bounds. Velocity limits are the minimum of the session maximum, the URDF velocity
limit, and PosVel hardware/PID `vlim`.

Teleoperation loads **`core/teleop/config/teleop.yaml`** before connecting.
All six joints must specify the following fields (this excerpt shows joint2):

```yaml
version: 1
joints:
  joint2:
    lower_rad: -3.14
    upper_rad: 0.0
    max_velocity_rad_s: 0.5
```

The file must include joint1 through joint6. Positions are in the follower's calibrated
coordinate system, so these bounds check the mapped `scale * star_angle + joint_delta`
target. **The YAML position bounds replace the URDF bounds for this SDK session**;
set them to the follower's measured usable range. The SDK does not clip or wrap
out-of-range targets. This file does not change `joint_delta.json`, motor zeros,
PID gains, the URDF file, or the shared hardware YAML.

The YAML velocity values explicitly replace the constructor's six arm session
speed maxima. The optional `joint_velocity_limit_rad_s` runtime setting adds a further ceiling; it
cannot increase a file's per-joint maximum. The effective speed sent to PosVel is:

```text
min(YAML maximum, optional CLI ceiling,
    URDF velocity limit, PosVel hardware/PID vlim)
```

Startup prints the selected file, position ranges, session speed maxima, and
effective speed maxima. Restart the manager after editing the file; pressing
`r` restarts streaming with the already loaded settings.

Gripper following takes its digital endpoints, switch, limits, and speed from an optional
top-level block in the same YAML:

```yaml
gripper:
  lower_rad: 1.2
  upper_rad: 6.2
  max_velocity_rad_s: 2.0
  open_position_rad: 6.2
  closed_position_rad: 1.2
  leader_switch_rad: 1.5
```

Choose these values for your follower. All values must be finite; the endpoints
must differ by at least 0.01 rad, lower/upper must match the sorted endpoints,
and speed must be positive. The YAML
speed replaces the SDK constructor's gripper speed, independently of the arm's
runtime joint-velocity ceiling. The manager does not use JSON gripper bounds or
accept a separate gripper-velocity override. It never rewrites the YAML. If this block is absent or
contains only legacy limits, the manager reports arm-only operation and requests
recalibration; an invalid block is a configuration error.

The SDK also exposes these settings directly:

```python
arm.load_teleop_config("core/teleop/config/teleop.yaml")
# Optional extra scalar or six-joint speed ceiling:
arm.load_teleop_config("core/teleop/config/teleop.yaml", joint_vel=0.3)
print(arm.get_joint_limits())
print(arm.get_gripper_limits())  # YAML gripper snapshot, or None if absent.
```

`load_teleop_config()` applies both position and velocity settings atomically.
It requires an idle SDK session, preserves zero offsets and TCP/gripper
calibration, and rejects a connected reload that would exclude the current
follower arm or gripper pose. Subsequent arm motion, stream validation, and braking
use these session settings. For gripper streaming, pass the YAML bounds returned
by `get_gripper_limits()` when starting the stream; the loaded speed is applied
automatically. Both getters work offline and return copies. `get_joint_limits()` returns
the six joints' `lower_rad`, `upper_rad`, `max_velocity_rad_s`, and
`effective_max_velocity_rad_s` values. None of these calls starts motor motion.

| Runtime key | Default | Meaning |
|---|---|---|
| `rebot_port` | `/dev/ttyACM0` | Follower serial port or CAN channel |
| `hardware` | `config/robot/rebotarm_dm.yaml` | Hardware definition; arm mode is set to PosVel |
| `joint_delta` | `config/joint_delta.json` | Six arm offsets and scales |
| `teleop_config` | `config/teleop.yaml` | Arm and gripper position/speed limits |
| `mailbox` | `stararm_joint_angles_v1` | Existing Star Arm mailbox |
| `joint_velocity_limit_rad_s` | null | Additional ceiling on YAML arm joint speeds |
| `joint_acceleration_rad_s2` | `1.0` | Planned braking acceleration |
| `gripper_acceleration_rad_s2` | `1.0` | Gripper braking acceleration |
| `gripper_position_tolerance_rad` | `0.03` | Gripper completion/hold tolerance; arm tolerance stays unchanged |

`--min-speed` has been removed: the manager now uses fixed per-joint speed limits,
including while catching up to a stationary leader.

The terminal reports these stages:

1. **Waiting for fresh leader data:** hold the follower's current position until
   the first fresh sample arrives. There is no steady-pose wait or alignment move.
2. **Teleoperation active:** submit `scale * star_angle + joint_delta` for each
   fresh sample. Starting from the follower's measured pose, the SDK advances
   commanded positions toward the latest target at fixed per-joint speed limits.
   The follower may move toward that pose even if the leader is stationary.
3. **Arm/gripper stopped:** invalid readings or an arm target outside its limits
   brake only the affected stream and hold it. Shared data loss, stale samples,
   or sequence/timestamp errors stop both streams. Type `r` and Enter to request
   restart of stopped streams; each waits for confirmed hold and a fresh valid
   reading. If follower gripper feedback is outside its taught range, this explicit
   restart reads leader joint 7, selects the saved open or closed endpoint, moves
   inward to it, and then starts the normal bounded stream. Healthy streams continue.
   Fresh data alone does not restart motion.
4. **Teleoperation paused:** runtime faults abort both streams and hold without
   closing the SDK. Type `r` and Enter to restart after correcting the cause.
   Insufficient braking travel uses the measured-position hold fallback described
   above. If hold cannot be confirmed, the terminal reports it and keeps motion
   paused; a latched transport/control fault still requires reconnection.

Mapped arm targets must remain inside the follower's calibrated joint limits. Limit
errors identify each offending joint, its requested position, and its allowed
range in radians. Arm streaming does not clamp or wrap positions to disguise
a mapping or range mismatch; a corrected pose or calibration is needed before
restarting if the target is still out of range.

The manager polls at 100 Hz and submits mapped positions with the same effective
per-joint speed limits for every sample. It does not estimate leader velocity.
Source timestamps are still validated for freshness and ordering. Duplicates do
not renew the deadline. Source
restarts and invalid or reversed timestamps stop both streams. Missing handle
feedback stops only the gripper; missing arm readings stop only the arm.

When the YAML includes complete digital settings and the hardware has a gripper
actuator, the manager maps the seventh leader angle (servo ID 6) to one endpoint:

```text
gripper_target = (open_position_rad
                  if leader_joint7 > leader_switch_rad
                  else closed_position_rad)
```

Equality selects closed. There is no hysteresis or debounce, so choose a switch
angle away from the handle's resting noise. Every fresh sample resends the selected
endpoint to refresh the watchdog. Legacy `gripper_scale` and `delta_rad` fields in
`joint_delta.json` are ignored and removed by the next successful calibration.
The backend retains MIT gripper control with zero velocity feedforward. Both
streams use one SDK connection and control worker; each has its own watchdog,
motion handle, and nonblocking stop request. If digital YAML settings or hardware
are absent, startup explicitly reports arm-only operation. Malformed
settings are rejected. Calibration saves the endpoints, switch, and derived bounds
into the YAML while preserving the configured speed.

Fresh, unchanged angles keep the follower holding its target; moving the leader
updates that target automatically while teleoperation is active. A stop requires
`r` even if fresh data subsequently returns. The 50 ms deadline is not relaxed
when the manager misses polls. A fresh mailbox sample after such a gap reports
`Leader polling missed the 50 ms deadline`, rather than blaming stale producer
data. Stops also print mailbox poll spacing, newest sample age, and the last SDK
call durations. A large follower-check or stream-update duration with a
small sample age points to consumer/SDK delay. An old newest sample points to the
producer or acquisition path. These timings describe the last calls, not averages.

The SDK control worker yields between ticks, including a 1 ms pause when
hardware I/O overruns the requested period, so pending feedback queries, stream
updates, and stop requests can acquire its shared lock. The configured control
rate is a target; slow I/O reduces the achieved rate. Neither Python scheduling
nor hardware transactions provide a hard real-time deadline guarantee.

At each SDK control tick, the position command advances using elapsed control time:

```text
max_step = effective_speed_limit * elapsed_time
command += clip(latest_target - command, -max_step, +max_step)
```

This runs between mailbox publications and never steps past the latest target.
Changing the target does not reset interpolation; restarting a stream starts
again from the measured follower pose. PosVel receives the interpolated position
and a **fixed positive speed limit**, with no MIT velocity feedforward. Limits
remain capped by the session, URDF, and PosVel hardware/PID settings. With fresh
unchanged targets the follower catches up and then holds. Leader motion no longer
causes alternating `Speed limited` / `Speed limiting cleared` messages.

The follower can lag and catch up; equal physical leader/follower velocities are
not guaranteed. Interpolation limits commanded velocity, but does not filter all
position noise or bound acceleration/jerk. `joint_acc` applies to braking and the
SDK's separate planned-motion methods, not to acceleration during streaming.

Ctrl+C brakes and closes the reader and SDK. **SDK close disables torque**;
support the arm before exiting. The consumer closes but never unlinks the
producer's shared memory.

### SDK joint-stream interface

Only a connected PosVel session with an idle arm can start an arm stream; an
independent gripper stream or move may already be active. The methods
are additive; existing trajectory APIs and their percentage arguments remain
unchanged:

```python
handle = arm.start_joint_stream(timeout=0.05)
# Call for each NEW source sample, with six positions and six positive caps:
limited_joints = arm.update_joint_stream(
    mapped_positions_rad,
    speed_limits_rad_per_second,
    timestamp_ns=source_sample.timestamp_ns,
)
arm.stop_joint_stream()  # Wait for braking and enabled hold.
```

`timestamp_ns` must be a strictly increasing `time.monotonic_ns()` timestamp
from this host, not wall-clock time. The SDK worker enforces the deadline from
the **source timestamp**, even if the caller stalls. The timeout also covers the
interval between start and the first update. Accepted updates replace one latest
target in memory; the control worker interpolates toward it at the effective
speed caps, without queuing trajectories. General SDK callers can still change
the supplied caps; the teleoperation manager uses fixed caps for the session.
Conflicting arm motion and calibration/PID/teleoperation-config changes raise `BusyError`.

`start_joint_stream` returns a `MotionHandle`. Explicit stop/abort finishes it
with `MotionAbortedError`; watchdog expiry finishes it with `MotionTimeoutError`
after braking and holding. Invalid updates initiate braking and raise an input
error. `stop_joint_stream()` and `abort()` can wait for an already expired stream
without treating normal expiry as a hardware fault. Insufficient braking travel
uses enabled position hold and reports `StopLimitError` after settling; an
unconfirmed hold or transport failure remains latched. Starting a new stream is explicit; an update cannot
revive a stopped stream. `close()` cancels the stream and disables motors as it
does for existing motions; use stop/abort first when a controlled stop is needed.

### SDK gripper-stream interface

The gripper stream reserves only the gripper, so it can start before or after an
arm stream. Its bounds are measured motor angles; they do not set the open/closed
endpoints used by `control_gripper()`. The measured starting position must already
be inside the supplied bounds.

If startup feedback is outside those bounds, normal absolute moves and streaming
remain rejected. After an explicit operator decision, the manager uses
`recover_gripper_to_position()` to move inward to the open or closed endpoint
selected by leader joint 7. That recovery target must be inside the loaded YAML
bounds. `stop_gripper_motion(wait=False)` can brake this recovery independently
while the arm continues. Once recovery reaches the endpoint, the manager starts
the normal bounded stream; fresh data without `r` never triggers recovery.

```python
arm.load_teleop_config("core/teleop/config/teleop.yaml")  # Load while idle.
grip_limits = arm.get_gripper_limits()  # Requires the YAML gripper block.
gripper_handle = arm.start_gripper_stream(
    lower_rad=grip_limits["lower_rad"], upper_rad=grip_limits["upper_rad"], timeout=0.05,
)
arm.update_gripper_stream(
    (grip_limits["open_position_rad"]
     if leader_sample.angles_rad[6] > grip_limits["leader_switch_rad"]
     else grip_limits["closed_position_rad"]),
    timestamp_ns=leader_sample.timestamp_ns,
)
arm.stop_gripper_stream(wait=False)  # Start braking; keep updating the arm.
# Poll gripper_handle.done to confirm that stopping has completed.
```

Updates must contain a finite angle and use the same strictly increasing source
timestamp contract as arm streaming. Targets are clamped to the supplied bounds
and interpolated at the loaded YAML speed (or the constructor's `gripper_vel`
for SDK callers that do not load gripper YAML settings); `gripper_acc` controls
braking. Streaming limits velocity, not acceleration or jerk. Each stream has its
own watchdog, including the interval before its first update.

`stop_gripper_stream()` defaults to waiting for hold. Both it and
`stop_joint_stream()` accept `wait=False` to initiate stopping without waiting.
A stream occupies its subsystem until braking and measured settling complete.
Another command on that subsystem raises `BusyError`, as do configuration changes
while either subsystem is moving. Invalid updates stop only their stream;
transport faults or inability to confirm hold fault the whole session. `abort()` stops
both streams and waits; `close()` clears both and disables torque. Feedback-only
connections reject both streaming APIs.

A possible later improvement is buffering timestamped positions to interpolate
between samples, rather than advancing toward only the latest goal. This adds
latency and complexity and is not included in the current velocity-limited approach.

## Recording observations and actions

`get_recording_snapshot()` copies cached state under the SDK lock without any
hardware read/write. It contains seven-element measured `qpos`/estimated `qvel`,
accepted streaming `action`, last successfully sent `applied` setpoints, stream
status and host monotonic timestamps. `action` is unavailable unless both arm and
gripper streams have accepted targets and are running. Gripper values are motor
radians. A failed send never replaces the last successful applied command.
Returned tuples/dictionaries do not expose mutable SDK state. The snapshot does
not certify individual motor feedback freshness.

`set_recording_history(capacity)` enables bounded in-memory telemetry, and
`get_recording_history()` returns copies of feedback, separate arm/gripper target
acceptance events, and successful send events. Times are host monotonic ns.
It captures target updates even between feedback ticks; rejected targets and
failed sends are excluded. Zero capacity disables history (the default).
Enabling resets it, so allow fresh records before sampling. It does not perform
additional hardware I/O. The independent teleoperation process publishes these
histories through a read-only local socket. The collector uses them to interpolate
feedback to image receipt time and select commands accepted/completed by that
time; image processing, alignment, and disk writing happen in the collector.
Collector shutdown never disables the publisher's history or closes its SDK.

`get_recording_description()` returns the active URDF/frame, tool and joint
offsets, and joint/gripper limits without hardware I/O. The collector uses this
description for offline FK and stores it in each episode's metadata.

`calculate_forward_kinematics(joints)` returns the calibrated base-frame TCP
`Pose` for six supplied joint radians without connecting hardware. It computes
outside the control lock and accepts measured positions beyond command limits.

The optional [ACT collector](../data_collector/README.md) consumes these APIs;
recording dependencies are not required for ordinary SDK or teleoperation use.

## Verification

From the workspace root after installing both projects:

```bash
source .venv/bin/activate
python -m pytest vendor/rebot_arm_sdk/tests core/teleop/tests -q
```

Tests use fake motors/controllers for execution and the real DM/RS URDFs for
kinematics. They never open CAN or serial hardware. Hardware acceptance steps are
in [HARDWARE_ACCEPTANCE.md](HARDWARE_ACCEPTANCE.md).

Python timing and motor position tracking are not hard real-time guarantees.
The installed motor backend provides cached feedback without receive timestamps;
the SDK detects missing/non-finite data and reported I/O errors, but cannot certify
freshness of unchanged cached feedback. Physical stopping distance, hold strength,
collision avoidance, and fault behavior require hardware validation. The SDK does
not perform collision checking or implement a safety-rated emergency stop.
