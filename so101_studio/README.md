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
```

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

## Safety

Carried over from the CLI scripts, and tested:

- **Nothing moves until the whole macro validates.** Every interpolated waypoint of
  every repeat is collision-checked first; a fault in the last step stops the first
  step from ever being sent.
- **Contacts already present when you start are tolerated.** A parked arm rests links
  together by design; only new collisions abort.
- **Torque is held on exit**, never dropped.
- **`goto` holds the current jaw angle** rather than replaying the pose's recorded
  grip, which would drop whatever the arm is carrying.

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

## Tests

```bash
uv run pytest so101_studio/test_studio.py -v
```

No hardware needed. They skip themselves if the URDF is missing.

## Layout

| file        | job                                  |
| ----------- | ------------------------------------ |
| `state.py`  | Poses, macro steps, JSON persistence |
| `arm.py`    | `ArmLink`: `RealArm` and `NoArm`     |
| `chain.py`  | placo FK, clearance, self-collision  |
| `runner.py` | Plan and execute macros              |
| `viewer.py` | meshcat render                       |
| `server.py` | App state + HTTP API                 |
| `static/`   | The editor page                      |
