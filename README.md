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
```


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
- **A stalled grip eases off.** Once the jaws stop on an object, the jaw is commanded
  to where it actually reached rather than the angle originally asked for. Leaving
  the gap in place makes the servo pull hard for as long as the arm is powered, which
  trips its overload protection and drops the motor off the bus.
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

## Tests

```bash
uv run pytest -q
```

No hardware needed. Tests that need the URDF skip themselves if it is missing.
