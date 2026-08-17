# Motion Program Guided Trajectory Generation (`mpg/`)

Turns a **sketch + caption** into per-object, per-frame bounding boxes:

```
{ object_name: [[x, y, w, h], ...] }      # 20 frames, x/y = TOP-LEFT, canvas 256x256
```

written to `<name>_traj.txt` in exactly the format the existing OmniScribble
animation step (`animate_omniscribble.py`) already consumes. The external
interface is unchanged; only the reasoning behind the numbers is new.

---

## Why this exists

The original Step 3 asked Gemini to type all 20 frames of `[x,y,w,h]` directly.
Nothing checked the result, so in `data/physic/physic_traj.txt` the box slides to
`x=320` on a 256px canvas and the ball's path passes 34px through the ground.

This pipeline instead has the LLM plan **motion semantics** (a program of phases)
and lets numerical stages turn that plan into coordinates under geometric and
physical constraints.

---

## The eight stages

| # | Stage | Module | Responsibility |
|---|---|---|---|
| 1 | Scene Understanding | `mpg/scene.py` | objects, boxes, surfaces, support, depth order. No time, no physics |
| 2 | LLM Motion Program | `mpg/program.py` | ordered phases per object. **No coordinates** |
| 3 | Program Verification | `mpg/verify.py` | K candidates scored by 7 independent verifiers |
| 4 | Temporal Calibration | `mpg/temporal.py` | phases to frame windows; scene scale; gravity solved, not assumed |
| 5 | Geometry Grounding | `mpg/geometry.py` | spatial constraints only, frozen thereafter |
| 6 | Trajectory Init | `mpg/initialize.py` | first trajectory expressing intent |
| 7 | Optimization (MPPI) | `mpg/optimize.py` | sampling-based refinement, hard projections |
| 8 | Validation | `mpg/validate.py` | independent scoring; never repairs |

Design rules the code holds to: the LLM reasons, optimization does mathematics,
geometry supplies constraints, validation judges. **Nothing branches on an object's
name** — physics dispatches on `DynamicType` (PASSIVE / ACTIVE / CONSTRAINED) only.

---

## Setup

```bash
conda activate animate          # /raid/ltnghia01/vdkhoi/envs/animate
cd /raid/ltnghia01/thuhien/workspace/Animation-main
```

Already present in that env: torch 2.6+cu124, numpy, scipy, shapely, opencv,
pydantic, imageio, google-genai, pytest.

For live LLM calls put a key in `.env` at the repo root (git-ignored):

```
GEMINI_API_KEY=<your key>
```

Everything except Stages 2/3 works with **no key and no network**.

---

## Running

### One sketch, end to end

```bash
python -m mpg.runner --sketch physic \
  --caption "A ball rolls down the ramp, strikes the box and pushes it along the ground before both stop."
```

Add `--use_mock` to run fully offline from the cached LLM responses in
`mock-response/` (deterministic, free, no network).

Useful flags:

| flag | meaning |
|---|---|
| `--use_mock` | never call the API; read cached responses, else fall back to geometry |
| `--program FILE.json` | supply a Motion Program directly, skipping Stages 2/3 |
| `--stop_after N` | run only stages 1..N (e.g. `6` to skip optimization) |
| `--k 3` | number of candidate programs |
| `--seed 0` | determinism |
| `--no_write` | compute but write nothing |

### All scenes at once (the sweep)

```bash
python scripts/run_sweep.py --out outputs/mpg_run --use_mock
```

Runs every scene in `data/` that has a `_semantic.txt`, writes results to a
**separate output folder** (`data/` is never modified), renders a GIF per scene,
scores any legacy baseline with the same validator, and produces
`REPORT.md` + `sweep.json`.

Captions live in `scripts/captions.json` — edit them to change what the scenes
are asked to do.

### Render a GIF from an existing trajectory

```bash
python -m mpg.render_debug --sketch physic --out /tmp/physic.gif
```

---

## Output layout

```
outputs/mpg_run/
  REPORT.md                    scores, baseline comparison, motion programs
  sweep.json                   the same data, machine-readable
  <scene>/
    <scene>_traj.txt           THE DELIVERABLE - the external contract
    <scene>_mpg.gif            new result
    <scene>_baseline.gif       legacy result (only where a baseline exists)
    <scene>_compare.png        before/after contact sheet
    mpg/
      scene.json  program.json  geometry.json  timeline.json
      trajectory.json  validation.json  manifest.json
```

Every stage dumps its contract as JSON, so any stage can be inspected or replayed
in isolation.

---

## Results

Nine scenes, all accepted. Only `physic` has a legacy trajectory to compare
against; both were scored by the same validator.

| metric | legacy | new | change |
|---|---|---|---|
| final | 0.592 | **0.991** | +0.399 |
| boundary | 0.000 | **1.000** | +1.000 |
| geometry | 0.081 | **1.000** | +0.919 |
| smoothness | 0.755 | **0.912** | +0.157 |
| interaction ordering | 1.000 | 1.000 | same |
| accepted | **no** | **yes** | |

Concretely: the legacy box left the canvas (`x=320`) and the ball sank 11.6px
below where it was drawn resting; both are fixed, the objects keep their measured
sizes (29x26 and 34x34 rather than a uniform 50x50), and the box now stays still
until the ball actually reaches it.

See `outputs/mpg_run/physic/physic_compare.png` for the visual before/after.

---

## Tests

```bash
python -m pytest tests/ -q          # 83 tests, no network, no API key
```

The discriminating ones: the validator must **reject** the legacy trajectory
(`test_validate.py`), the optimizer must be idempotent on an already-good
trajectory and must not move a struck object before contact
(`test_optimize.py`), stroke-derived boxes must reproduce the reference
`_bbox.txt` files (`test_svg_geometry.py`), and the Motion Program schema must
have no field a coordinate could hide in (`test_program_verify.py`).

---

## Notes and current limits

- **LLM quota.** Stages 2/3 need Gemini. When the key is rate-limited (HTTP 429)
  the pipeline degrades to a geometry-derived program (unsupported object falls,
  object on a slope rolls, everything else rests) and still produces a valid
  trajectory. In the committed sweep only `physic` used a real LLM program; the
  other scenes used the geometry fallback. Re-run without `--use_mock` when quota
  is available and the responses will be cached for future offline runs.
- **Scene Understanding uses the existing `_semantic.txt`** stroke assignment.
  A GroundingDINO + SAM2 rung is specified but not installed; it is not needed
  while the semantic files are present.
- **Declare the scenery.** Support surfaces are fitted from strokes no dynamic
  object claims. If `_semantic.txt` names the ground (`surface`, `ground`,
  `table`, `ceiling`, `ramp`, `track`…), that stroke is claimed, no surface is
  fitted, nothing rests on anything, and **the whole scene free-falls as a
  block**. Add a `<sketch>_static.txt` next to it, one object name per line:

  ```
  surface
  ```

  Its strokes then feed surface fitting, and the object itself is pinned: exempt
  from gravity, immovable in collisions, and emitted as a constant row in
  `_traj.txt`. A scene with no `_static.txt` behaves exactly as before.
  `python scripts/propose_static.py --data <dir>` proposes candidates (add
  `--write` to create the files); Stage 1 prints a loud warning whenever a scene
  ends up with objects but no surfaces at all.
- **`physic4` is the weakest scene** (0.70): the person's box drifts below its
  support. Multi-surface scenes can have the optimizer and the validator resolve
  different supporting surfaces.
- Frame count is fixed at 20 (`--num_frames` exists but downstream expects 20).
