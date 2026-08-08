# SO-101 Studio

A browser GUI for teaching the arm poses, assembling them into macros, and watching
a virtual arm run a macro before the real one does.

```bash
uv run python so101_studio
```

Opens at <http://127.0.0.1:8811>. **The arm is optional** — with nothing plugged in
you can still load poses, build and edit macros, pose the virtual arm with the joint
sliders, record new poses from it, and dry-run a whole macro with full collision
checking. Connect hardware from the UI when you want to run for real.

```bash
uv run python so101_studio --port /dev/cu.usbmodemXXXX   # pre-fill the port
uv run python so101_studio --table-z -0.24               # add a table plane
uv run python so101_studio --no-3d                       # skip meshcat
uv run python so101_studio --max-jerk 2000               # gentler, slower motion
uv run python so101_studio --shaper ei --shaper-hz 3     # cancel post-move ringing
uv run python so101_studio --grip-torque 35 --guard 4    # gentler, less trigger-happy grip
```

Everything above the port is editable live in the sidebar. The panels only appear if
the running server understands them — static files reload on refresh and the Python
does not, so a long-running server can be older than the page it just served.

## Requirements

```bash
uv sync
./scripts/fetch_model.sh   # URDF + meshes, ~15 MB, not committed
```

## What a macro can do

| step                          | does                                                              |
| ----------------------------- | ----------------------------------------------------------------- |
| `goto <pose>`                 | Travel to a taught pose over its own duration                     |
| `grip open / close / <angle>` | Move the jaws. **guard** halts the macro if they close on nothing. Closing only — an open has nothing to grab, so the guard is greyed out there |
| `wait <seconds>`              | Pause                                                             |

Plus a repeat count on the macro as a whole. Macros are stored in
`SO101/macros.json`; poses stay in `SO101/poses.json` in the exact format
`so101_poses.py` already uses, so both keep working on the same file.

## The sidebar panels

| panel | what it is for |
| --- | --- |
| **Motion** | Speed, acceleration and jerk ceilings, and whether to shape the profile at all. Jerk is the knob that trades settling time against ringing |
| **Input shaping** | Cancels the ringing left *after* a move, which a payload brings back by lowering the arm's natural frequency. The table shows what each shaper still cancels at 0.6×–1.6× the tuned frequency |
| **Effort** | What each servo says it is doing: load against its own overload threshold, temperature, and any fault by name |
| **Grip & torque** | How readily the jaws count as having found something, how firmly they hold, and the torque ceilings — including the one the servo actually granted |

A step's duration is a *request*. If honouring it would break a limit, the step is
stretched instead and the log says so.

## Reading effort

`Present_Load` is the servo's own effort measure, signed by push direction. **It is not
a calibrated force** — it is essentially duty cycle, with gearing, friction and the
arm's own weight mixed in.

What makes it worth reading is that it is the same quantity the servo's overload
protection compares against `Overload_Torque`, which is read from each servo on
connect. Every bar is scaled to *that* servo's real trip point, so a full bar means
that motor is about to latch and drop off the bus.

This matters more than it sounds, because the trip points are not uniform. lerobot's
own `SO101Follower.configure()` sets the gripper's `Overload_Torque` to 25 and its
`Max_Torque_Limit` to 500 on every connect — so the gripper latches at a quarter of
full load where the arm joints allow 80%, and cannot be given more than 50% torque no
matter what is asked for. The panel reads the granted ceiling back rather than echoing
the request.

Sampling is 2 Hz, and pauses during a live run: it shares the serial bus with the
position writes the motion is made of.

## Safety

Carried over from the CLI scripts, and tested:

- **Nothing moves until the whole macro validates.** Every interpolated waypoint of
  every repeat is collision-checked first; a fault in the last step stops the first
  step from ever being sent.
- **Contacts already present when you start are tolerated.** A parked arm rests links
  together by design; only new collisions abort.
- **Torque is held on exit**, never dropped. Engaging it adopts the current pose as
  the goal first, or a servo woken up would drive to a stale one.
- **`goto` holds the current jaw angle** rather than replaying the pose's recorded
  grip, which would drop whatever the arm is carrying.
- **Legs start and finish at rest.** Velocity, acceleration and jerk are all zero at
  both ends of every leg, which is what stops a servo answering a speed step by
  overshooting and ringing.
- **The profile is re-measured, not trusted.** Every generated leg is checked for
  overshoot, non-finite numbers, failing to arrive, leaving the joint limits, and
  exceeding the speed, acceleration or jerk ceilings — at planning time, so a fault in
  the maths stops the arm moving at all.
- **A stalled grip eases off.** Once the jaws stop on an object the jaw is commanded
  to where it actually reached, not the angle originally asked for. Leaving the gap
  makes the servo pull for as long as the arm is powered, which trips its overload
  protection and drops the motor off the bus.
- **The grab guard only applies to closing.** An opening grip has nothing to grab.
- **A pose just outside the model's joint limits is tolerated.** The URDF is tighter
  than the servos, and a real parked arm reads outside it; only nonsense endpoints
  abort.

Specific to the GUI:

- Dry run is the default. Live run needs a connected arm, asks for confirmation, and
  turns the whole header red while the arm moves.
- **Space bar stops a run.**
- If the browser tab closes mid-live-run, the arm halts within 2 seconds rather than
  running unwatched.

## Known limits

- **The grab-failure guard cannot be dry-run.** It reads servos stalling against a
  real object, so with no arm there is no signal. Those steps report
  `grab check skipped — needs hardware` instead of passing.
- **Gravity sag is not modelled.** The virtual arm is a perfect one. Measured on real
  hardware: ~0.2 mm tucked, ~15 mm at full horizontal extension.
- **The table is a flat z-floor**, so it is wrong for an edge mount where the arm
  reaches below the surface.
- **Effort needs hardware too.** A simulated arm has no weight, friction or payload to
  strain against, so it reports nothing rather than a convincing row of zeroes.
- **Load is not force.** No calibrated conversion to newtons at the fingertips.
- **Input shaping is tuned by hand.** The arm's ringing frequency is not measured —
  you watch it settle and count the wobbles per second, with the payload you carry.

## Tests

```bash
uv run pytest so101_studio/test_studio.py -v
```

No hardware needed. They skip themselves if the URDF is missing.

## Layout

| file        | job                                                        |
| ----------- | ---------------------------------------------------------- |
| `state.py`  | Poses, macro steps, JSON persistence                       |
| `arm.py`    | `ArmLink`: `RealArm` and `NoArm`; load, faults, torque      |
| `chain.py`  | placo FK, clearance, self-collision                        |
| `motion.py` | Jerk-limited time scaling, input shapers, profile checks   |
| `runner.py` | Plan and execute macros                                    |
| `viewer.py` | meshcat render                                             |
| `server.py` | App state + HTTP API                                       |
| `static/`   | The editor page                                            |

`motion.py` is deliberately not named `profile.py`: a module of that name on
`sys.path[0]` shadows the stdlib `profile` for the whole process, which silently killed
meshcat. There is a test that no module here shadows a stdlib name.
