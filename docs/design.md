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
| `runner.py` | macro execution as a step generator                     | state, chain |
| `viewer.py` | meshcat render of the URDF                              | pinocchio    |
| `server.py` | stdlib HTTP: `GET /state`, `POST /command`              | all          |
| `static/`   | editor page, meshcat in an iframe                       | —            |

Package at `so101_studio/`, launched as `python so101_studio`.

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

## Testing

`state.py` and `runner.py` run headless against `NoArm`, covering macro semantics,
repeat counts, preflight abort, and the watchdog without hardware. The viewer and
server layers are verified by driving them.
