# arm-sim

Pose teaching, macros, and a virtual arm for the [SO-101](https://github.com/TheRobotStudio/SO-ARM100).

Teach the arm positions by hand, chain them into a macro, and watch a simulated
arm run the macro before the real one does. **The arm is optional** — everything
except the actual motion works with nothing plugged in.

Built on [lerobot](https://github.com/huggingface/lerobot) for hardware and
[placo](https://github.com/rhoban/placo) for kinematics and self-collision.

## Setup

```bash
uv sync
./scripts/fetch_model.sh    # URDF + meshes, ~15 MB, not committed
```

## Run

```bash
uv run python so101_studio
```

Opens a browser at <http://127.0.0.1:8811>: pose library and macro editor on the
left, the 3D arm on the right.

```bash
uv run python so101_studio --port /dev/cu.usbmodemXXXX   # connect an arm
uv run python so101_studio --table-z -0.24               # add a table plane
uv run python so101_studio --max-jerk 2000               # gentler, slower motion
uv run python so101_studio --linear                      # profile off, for comparison
```

```bash
uv run python so101_studio --grip-torque 35 --guard 4   # gentler, less trigger-happy grip
```

Grip and torque are editable live too:

| knob | what it does |
|---|---|
| **guard** | Degrees short of the commanded angle that count as the jaws having found something. Smaller is more sensitive, and more likely to mistake servo lag for an object |
| **firmness** | Degrees past the stall to keep commanding. More is a firmer squeeze and more standing current |
| **grip torque** | Ceiling on gripper current. Low enough cannot crush, and cannot overload |
| **arm torque** | Ceiling on arm-joint current. Floored at 25%, because the arm has to hold itself up |

**A torque request is not always granted.** lerobot's own `SO101Follower.configure()`
writes the gripper's EEPROM `Max_Torque_Limit` down to 500 — 50% — on every connect,
"to avoid burnout", along with `Overload_Torque` = 25. So asking for 100% gripper
torque gets you 50%, and the gripper's overload latches at a quarter of full load
rather than the 80% the arm joints allow. The panel reads `Torque_Limit` and
`Max_Torque_Limit` back after writing and reports the lower of the two, so what is on
screen is the ceiling actually in force rather than the one requested.

Torque ceilings are written to `Torque_Limit`, which is RAM: they reset when the arm is
powered off, and are re-applied on connect. The EEPROM twin is deliberately left alone,
since a mistake there would survive the reboot that should undo it.

## Reading effort

The Effort panel shows how hard each servo reports it is working, sampled twice a
second whenever the arm is connected and not mid-run.

The number is `Present_Load` — the servo's own effort measure, in 0.1% units of full
torque, signed by the direction it is pushing. **It is not a calibrated force.** It is
essentially duty cycle, so gearing, friction and the arm's own weight are all mixed
into it, and there is no honest conversion to newtons at the fingertips.

What makes it worth reading anyway is that it is the *same* quantity the servo's
overload protection compares against its `Overload_Torque` register — which the studio
reads from each servo on connect. Every bar is scaled to that servo's real trip point,
so a full bar means that motor is about to latch its fault and drop off the bus.
Crossing 80% of the threshold logs a warning once, not once per sample.

Alongside the load, each servo reports its temperature and a fault byte. The fault bits
are decoded with the Feetech SDK's own `getRxPacketError` values — voltage, angle
sensor, overheating, over-current, overload — so a motor that has latched says *why*,
by name, instead of being inferred from the arm going quiet. A live fault takes over
the row and is logged once as an error; the hint line carries the hottest servo, since
overload is often the tail end of a thermal problem.

`Present_Current` is closer to true torque, and is shown in mA when the firmware
populates it. Some STS3215 firmware never does, in which case the panel falls back to
percent rather than printing a `0 mA` that would look like a measurement.

Sampling pauses during a live run: it shares the serial bus with the position writes
the motion is made of, and that bus is already the thing that says "There is no status
packet!" when it gets crowded.

## Input shaping

A smooth profile stops the *command* from containing a sudden change. It does nothing
about the arm ringing at its own natural frequency once the move is over — and a
payload lowers that frequency, which is why the wobble comes back only when something
heavy is in the jaws.

Input shaping splits each move into impulses spaced half a damped period apart, so the
vibration the first excites is cancelled by the second. Simulated against a damped mode
on a 30° move:

| | move | wobble @3 Hz | wobble @2 Hz (loaded) |
|---|---|---|---|
| linear, no shaper | 1.00s | 4.851° | 5.810° |
| profiled, no shaper | 1.63s | 0.118° | 0.449° |
| profiled + ZVD @3 Hz | 1.97s | 0.000° | 0.089° |
| profiled + EI @3 Hz | 1.97s | 0.006° | **0.077°** |

`zv` cancels perfectly at the frequency it is told and falls apart either side of it.
`zvd` and `ei` give up a little at the tuned frequency to keep working when a payload
moves it — which is the case worth designing for. The panel shows what is left at
0.6×–1.6× the tuned frequency, so the choice is informed rather than guessed.

```bash
uv run python so101_studio --shaper ei --shaper-hz 3 --shaper-damping 0.08
```

To find the frequency: run a macro, watch the arm settle, and count the wobbles per
second. Tune with the payload you actually carry.

Speed, acceleration and jerk are also editable live in the Motion panel. Jerk is the
one to reach for: lower means gentler and slower, and it is what trades settling time
against ringing. Measured on the bundled macros, profiling cuts peak jerk by 30–43×
and peak acceleration by ~10×, for 10–30% more time.

## What's here

| path | what |
|---|---|
| `so101_studio/` | The GUI — see [its README](so101_studio/README.md) |
| `scripts/so101_poses.py` | CLI: record, list, goto, grip, sequence |
| `scripts/so101_move_to_xyz.py` | CLI: move the gripper to a Cartesian target |
| `scripts/so101_live_pose.py` | CLI: live joint angles and gripper position |
| `SO101/poses.json` | Poses taught by hand. **Irreplaceable** |
| `SO101/macros.json` | Saved macros |
| `SO101/calibration_so_follower.json` | Motor calibration the poses depend on |
| `docs/design.md` | Why the studio is built the way it is |

## poses.json only means anything with its calibration

Poses are stored as **joint angles**, which are interpreted through the motor
calibration. Recalibrating the arm, or running these poses on a different SO-101,
sends the arm somewhere other than where it was taught — without erroring.
`calibration_so_follower.json` is committed alongside so the pair stays together.

To restore it:

```bash
cp SO101/calibration_so_follower.json \
   ~/.cache/huggingface/lerobot/calibration/robots/so_follower/None.json
```

(The filename is `None` because the arm was calibrated without an `--id`.)

## Safety

The rules below are enforced in code and covered by tests, because each one cost
real hardware time to learn:

- **Nothing moves until the whole macro validates.** Every interpolated waypoint of
  every repeat is collision-checked first, so a fault in the last step stops the
  first step from being sent.
- **Contacts already present at the start are tolerated.** A parked arm rests links
  together by design; only new collisions abort.
- **Torque is held on exit, never dropped** — lerobot's default is to drop it, which
  makes the arm fall the moment a script ends.
- **`goto` holds the current jaw angle** instead of replaying the pose's recorded
  grip, which would drop whatever the arm is carrying.
- **Legs start and finish at rest.** Motion is shaped so velocity, acceleration and
  jerk are all zero at both ends of every leg, which is what stops a servo answering
  a speed step by overshooting and ringing. A duration that would need the arm driven
  past a limit stretches instead, and the log says so.
- **The profile is re-measured, not trusted.** Every generated leg is checked for
  overshoot, non-finite numbers, failing to arrive, leaving the joint limits, and
  exceeding the speed, acceleration or jerk ceilings — at planning time, so a fault
  in the maths stops the arm from moving at all.
- **A stalled grip eases off.** Once the jaws stop on an object, the jaw is commanded
  to where it actually reached rather than the angle originally asked for. Leaving
  the gap in place makes the servo pull hard for as long as the arm is powered, which
  trips its overload protection and drops the motor off the bus.
- **The grab guard only applies to closing.** An opening grip has nothing to grab, so
  it can never come up empty.
- **Engaging torque adopts the current pose first.** A Feetech servo waking up drives
  to its *stored* goal, not to where it is — so after the arm has been moved by hand
  with torque off, enabling torque alone snaps it back to whatever was last commanded.
- **Numbers on screen are read back, not assumed.** Torque ceilings in particular: a
  request the servo will not grant is reported as the grant, not the request.
- **EEPROM is never written.** A mistake there survives the reboot that should undo it.
- In the GUI: dry run is the default, live run needs confirmation and turns the
  header red, space bar stops, and closing the browser tab halts a live run within
  two seconds.

## Known limits

- **The simulated arm is a perfect one.** No gravity sag. Measured on real hardware:
  ~0.2 mm tucked, ~15 mm at full horizontal extension.
- **The grab-failure guard needs hardware.** It reads servos stalling against a real
  object, so dry runs report it as skipped rather than passed.
- **The table is a flat z-floor**, which is wrong for an edge mount where the arm
  reaches below the surface.
- **5 DoF.** Position, approach pitch, and roll are controllable; yawing the claw
  sideways independent of the base rotation is not.
- **Load is not force.** `Present_Load` is duty cycle, not newtons at the fingertips,
  and effort reporting needs hardware — a simulated arm has nothing to strain against.
- **The ringing frequency is tuned by hand**, not measured. Watch the arm settle and
  count the wobbles per second, with the payload you actually carry.
- **Effort is not sampled during a live run**, because it shares the serial bus with
  the position writes the motion is made of.

## Tests

```bash
uv run pytest -q
```

No hardware needed. Tests that need the URDF skip themselves if it is missing.
