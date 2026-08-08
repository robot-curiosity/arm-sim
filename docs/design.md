# SO-101 Studio — design

A GUI for teaching the SO-101 poses, assembling them into macros, and watching a
virtual arm run the macro before the real one does.

Supersedes nothing. The three CLI scripts (`so101_poses.py`, `so101_move_to_xyz.py`,
`so101_live_pose.py`) keep working against the same `SO101/poses.json`.

## Goals

- Record and replay taught poses, as `so101_poses.py` does, but with a UI.
- Assemble poses into a macro: goto, grip, wait, per-step duration, repeat count,
  and abort when a grab comes up empty.
- Show a rendered arm so a macro can be checked before it reaches hardware.
- **Run with no arm plugged in.** Hardware is optional everywhere.

## Non-goals

- Cartesian targeting from the GUI. `so101_move_to_xyz.py` already does that, and
  mixing joint-space teaching with Cartesian IK in one UI invites confusion about
  which one produced a pose.
- Nested loops or branching. A repeat count on the whole macro covers the cases at
  hand; control flow beyond that is a language, not a macro.
- Editing the table/edge-mount model. Still the flat z-floor from the CLI scripts.

## Architecture

Seven units. The split keeps hardware and kinematics away from the UI layer, which
is the part that changes most.

| unit        | job                                                     | depends on   |
| ----------- | ------------------------------------------------------- | ------------ |
| `state.py`  | `Pose`, `MacroStep`, `Macro`, `StudioState`; validation | —            |
| `arm.py`    | `ArmLink` protocol; `RealArm` and `NoArm`               | lerobot      |
| `chain.py`  | placo FK, clearance, self-collision                     | placo        |
| `motion.py` | time scaling, input shapers, profile validation         | numpy        |
| `runner.py` | macro execution as a step generator                     | state, chain, motion |
| `viewer.py` | meshcat render of the URDF                              | pinocchio    |
| `server.py` | stdlib HTTP: `GET /state`, `POST /command`              | all          |
| `static/`   | editor page, meshcat in an iframe                       | —            |

Package at `so101_studio/`, launched as `python so101_studio`.

`motion.py` was originally `profile.py`. A module of that name at `sys.path[0]` shadows
the stdlib `profile` for the entire process, and meshcat imports it — so the 3D view
died with no error that pointed anywhere near the cause. A test now asserts that no
module here shares a name with a stdlib module.

### Why ArmLink

`NoArm` accepts commanded joint angles and reports them straight back. `RealArm`
sends them to servos and reports what the servos actually did.

The runner is one generator over interpolated waypoints; dry run and live run are
the same code path with a different `ArmLink` behind it. A dry run therefore
exercises the real sequencing logic rather than a parallel simulation that can
drift out of sync with the thing it is meant to predict.

### Why meshcat rather than custom three.js

Meshcat ships a bundled three.js viewer that works offline, loads the URDF through
pinocchio, and sends no `X-Frame-Options`, so it embeds. Custom three.js would
allow per-link collision highlighting, but costs vendoring a 3D library and an STL
loader. Not worth it for the one feature gained.

### Why the motion profile is host-side

The servos can run their own trapezoidal profile (`Acceleration`, `Goal_Velocity`).
Doing it here instead buys three things they cannot: jerk limiting, coordination across
joints so a leg stays on one straight line through joint space, and — most of all — a
trajectory that exists as data *before* it is sent, so it can be checked.

Legs use the 7th-order scaling `s(τ) = 35τ⁴ − 84τ⁵ + 70τ⁶ − 20τ⁷`, which has zero
velocity, acceleration *and* jerk at both ends. A quintic still starts with a jerk
step, and a jerk step is what a servo answers by overshooting and ringing.

The profile is then **re-measured rather than trusted**: every generated leg is checked
for overshoot, non-finite numbers, failing to arrive, leaving the joint limits, and
exceeding the speed/acceleration/jerk ceilings. A bug in the maths therefore stops the
arm moving instead of moving it wrongly. Measured on the bundled macros, profiling cuts
peak jerk 30–43× and peak acceleration ~10×, for 10–30% more time.

### Why input shaping shapes the scalar, not the joints

A smooth profile stops the *command* containing a sudden change. It does nothing about
the arm ringing at its own natural frequency afterwards — and a payload lowers that
frequency, which is why the wobble returns only when something heavy is in the jaws.

The shaper convolves the **time scaling** rather than the joint angles. Every joint
shares one `s`, so the shaped move stays on the same straight line through joint space
and remains a trajectory the collision check has already seen. The impulse amplitudes
are positive and sum to 1, so the shaped scaling is a convex combination of a monotonic
ramp: still monotonic, still bounded by its endpoints, still landing exactly on target,
and — being a moving average — it can only *lower* the peaks the limits guard. No
safeguard needed an exemption.

`zv` cancels perfectly at one frequency and collapses either side; `zvd` and `ei` give
up a little there to survive a payload moving it. The UI shows the residual across
0.6×–1.6× so the choice is informed.

### Why load is read, and why it is not called force

`Present_Load` is duty cycle, not newtons — gearing, friction and the arm's own weight
are all in it. It is worth reading anyway because it is the *same* quantity the servo's
overload protection compares against `Overload_Torque`, so scaling by that register
gives a real distance to a real fault rather than a guessed threshold.

Two things this exposed that were previously invisible:

- lerobot's `SO101Follower.configure()` sets the gripper's `Overload_Torque` to 25 and
  `Max_Torque_Limit` to 500 on every connect. The gripper latches at a quarter of full
  load where the arm joints allow 80%, and cannot be granted more than 50% torque.
- Torque ceilings are therefore **read back** after being written, and the lower of
  `Torque_Limit` and `Max_Torque_Limit` reported. Echoing the request would overstate
  the force the arm can apply, and would do so in the one place where believing it
  matters.

`Status` is decoded with the Feetech SDK's own `getRxPacketError` bit values, so a
latched motor names its fault instead of being inferred from the arm going quiet.

Sampling is 2 Hz and pauses during a live run, because it shares the serial bus with
the position writes the motion is made of.

## Safety properties carried over from the CLI scripts

Each of these was paid for with hardware time and is non-negotiable:

- **Preflight everything.** Every interpolated waypoint is validated before any
  motion. A blocked macro moves nothing at all.
- **Tolerated pre-existing contacts.** A parked arm rests links together by design;
  only collisions not present at the start abort.
- **Torque held on exit.** `disable_torque_on_disconnect=False`, always.
- **`goto` holds the current jaw angle.** Never replays the recorded grip — doing so
  drops a carried object the moment a leg starts.

## New hazard: the Run button

A GUI makes it possible to click Run meaning Dry run, with the arm plugged in.

Mitigation: dry run is the default and the unadorned button. Live run requires a
connected arm, and while it executes the header turns red and the Run control is
replaced in place by Stop.

## Grab-failure detection is live-only

The signal is servos stalling against a real object, so there is nothing to read
when unplugged. Dry runs report those steps as `skipped — needs hardware` rather
than passing them. Visibly missing beats quietly green.

## Data

`SO101/poses.json` keeps its exact current format; the GUI reads and writes it in
place so `so101_poses.py` continues to work. Macros go in a new
`SO101/macros.json`:

```json
{
  "pick_and_place": {
    "repeat": 1,
    "steps": [
      { "kind": "goto", "pose": "grab", "duration": 1.5 },
      { "kind": "grip", "value": "close", "stop_if_empty": true },
      { "kind": "wait", "seconds": 0.5 },
      { "kind": "goto", "pose": "mid", "duration": 2.0 }
    ]
  }
}
```

## Error handling

- Arm fails to connect → app stays up unplugged, surfaces the reason.
- Preflight collision → offending step highlighted, nothing moves.
- **Browser closed mid-live-run** → state polling stops; after 2 s the runner halts
  the arm. Otherwise closing a tab leaves a macro running against unwatched
  hardware.

## The UI cannot rebuild what you are touching

The page polls every 120 ms. Rebuilding a list on every poll destroys `<select>`
popups mid-open and drops clicks — a click needs mousedown and mouseup on the *same*
node — which is what broke the dropdowns and the reorder arrows.

Every rebuilt list is therefore guarded twice: it skips the rebuild if focus is inside
it, and if a signature of its inputs is unchanged. Edits pass `force` to redraw
immediately rather than waiting for the signature to differ. There is a test that
asserts every list follows this rule, so the next list added cannot quietly reintroduce
it.

Panels are hidden unless the server advertises the command behind them. Static files
reload on refresh and the Python does not, so a long-running server can be older than
the page it just served; offering a control it will reject is worse than not offering
it.

## Testing

`state.py`, `motion.py` and `runner.py` run headless against `NoArm`, covering macro
semantics, repeat counts, preflight abort, profile validation, shaper behaviour and the
watchdog without hardware. Servo-facing code is tested against a fake bus that answers
the real registers, so register names, raw units, sign-magnitude decoding and the
`normalize=False` requirement are all covered without an arm. The viewer and server
layers are verified by driving them.

Two rules the tests exist to enforce, both learned the hard way:

- **Prove the safeguard fires.** An injected fault was once caught by the collision
  check before the profile check could see it, so the test passed without testing
  anything. Disable the earlier guard to prove the intended one works.
- **Measure the whole trajectory.** Comparing linear against profiled per-leg reported
  zero jerk for linear, because linear's jerk lives at the leg boundaries.
