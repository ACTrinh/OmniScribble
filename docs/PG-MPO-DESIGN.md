# PG-MPO — Physics-Grounded Motion Program Optimization

**Design specification, v1. Nothing in this document is implemented yet.**

This document is the artefact requested before coding: architecture, dependency
graph, data flow, API, state representation, constraint representation,
interaction-graph representation, optimization objective, and failure-report
schema. It is written to be liftable into the Method section of the paper.

---

## 0. Scope, non-goals, and what carries over

### 0.1 What is wrong with the current system (`mpg/`), stated precisely

| # | Claim | Evidence in the code |
|---|---|---|
| 1 | The Motion Program is symbolic, not executable | `contracts.MotionPhase` carries `motion_type`, `target`, `relative_duration` — no precondition, no postcondition, no state effect. Nothing can *run* it; `initialize.GENERATORS` is a 22-entry dispatch table from verb to a hand-written closed-form curve (`_along_surface`, `_swing`, `_orbit`, …). The verb is a lookup key, not a semantics. |
| 2 | Optimization is over image-space observations | `optimize.optimize` builds `P ∈ R^{M×N×T×2}` of **pixel box centres** (`dynamics.compile_scene:67-74`) and MPPI perturbs those pixels directly. Box `w,h` are frozen constants (`cs.wh0`), so the decision variable is literally the observation. |
| 3 | Validation has no feedback path | `runner.run` calls `validate` after `optimize` and writes the report to disk (`runner.py:115-118`). `ValidationReport` is never read by any optimizer. The two modules do not even agree on their notion of support: `optimize` uses `dynamics._project_surface`, `validate` uses `perception.surfaces.find_support`, and MPG_README already records the resulting `physic4` disagreement. |
| 4 | Physics is scattered heuristics | Gravity `_solve_gravity` takes `max()` over witnesses (`temporal.py:129-131`); friction is `vel *= 0.98` when incline < 5° (`initialize.py:187-191`); restitution is a 1-D split (`_collision_split`); "airborne" is the frozenset `_AIRBORNE` in `dynamics.py:22`; contact tolerance is `0.05*unit + 3.0` in `validate.py`, `3.0` in `config.contact_eps_px`, `0.15*unit` in `dynamics._project_surface`. There is no single object one can point at and call "the physics". |
| 5 | Geometry and rendering are mixed | Every module works in pixels with y-down. `inside_canvas` — a *rendering* constraint — sits in the same list and the same cost term as `no_penetrate`, a *physical* one (`geometry.ground_constraints:45-53`, `optimize._Cost:63-67`). |

### 0.2 Non-goals

- Not a differentiable renderer or an image-space loss. No pixels enter the optimizer at any point.
- Not a general rigid-body engine. Planar (SE(2)), rigid, convex-polygon, quasi-static-to-ballistic regime only. This is stated as a modelling assumption, not hidden.
- Not a replacement for OmniScribble. The external contract `{name: [[x,y,w,h] × 20]}` is preserved exactly.

### 0.3 What carries over unchanged

Genuinely good, orthogonal, and reused as-is (imported, not copied):

- `mpg/perception/svg_geometry.py` — stroke sampling, line fitting, collinear clustering.
- `mpg/perception/surfaces.py` — surface extraction and classification.
- `mpg/llm/{client,cache,env}.py` — cached structured LLM calls (the cache is what makes runs reproducible offline).
- `mpg/io.py` — the external `_traj.txt` contract and its checker.
- `mpg/verify.py` — the K-candidate verifier bank. It verifies *semantics against the scene*, which is still needed; it is retargeted from `MotionProgram` to `MotionGraph`.

### 0.4 `mpg/` is kept, and becomes an experiment

`mpg/` is **not deleted**. PG-MPO lands in a sibling package `pgmpo/`. `mpg/` then
serves as the paper's principal ablation: *pixel-space MPPI with disconnected
validation*, run on the same scenes, scored by the same `constraint_verifier`.
This is the cheapest strong baseline available and it costs nothing to keep.

---

## 1. Software architecture

Seven layers. Every arrow points downward; the dependency graph is a DAG by
construction, and CI enforces it (§10.4).

```
 L6  orchestration        pipeline.py            runner.py
 L5  output               bbox_projection.py     renderer.py
 L4  reasoning loop       constraint_verifier.py constraint_optimizer.py  adaptive_replanner.py
 L3  physics              state_initializer.py   state_rollout.py   interaction_graph.py   physics_dynamics.py
 L2  compilation          constraint_compiler.py constraint_graph.py
 L1  semantics            motion_planner.py      motion_graph.py
 L0  perception           scene_graph.py
 L-  foundation           contracts.py  types.py  config.py  units.py      (data only, no algorithms)
```

Rules held throughout, checked by tests:

- **R1** No module branches on an object name or an object category. Dispatch is on
  *constraint kind* and on *measured geometry*. Grep-level test: no `== "ball"`,
  no `switch(category)`, and `types.ObjectCategory` is not importable from any of
  `physics_dynamics`, `state_rollout`, `constraint_compiler`, `constraint_optimizer`.
- **R2** Only two modules may call an LLM: `motion_planner` and `adaptive_replanner`.
  Enforced by a test that greps for `GeminiClient` imports.
- **R3** Only `bbox_projection` and `renderer` may use pixel coordinates.
  Enforced by a naming convention: every pixel-valued field ends in `_px`, and a
  test asserts no `_px` field is read in L2–L4.
- **R4** `physics_dynamics` imports nothing from L1 or above. It does not know what
  a "roll" is.

### 1.1 Module dossiers

Each module answers the four required questions.

---

#### `types.py`, `contracts.py`, `config.py`, `units.py` — foundation

**Why necessary.** Every stage boundary is a typed, serialisable contract, so any
stage can be replayed in isolation from a JSON file. This is already the best
property of `mpg/` and it is kept. `units.py` is new and holds the world-frame
definition and the nondimensionalisation (§5.1).

**How it differs.** `mpg/contracts.py` mixes semantics (`MotionPhase`), geometry
(`GeometryConstraint`), and output (`TrajectoryProposal`) in one 306-line file
where every spatial field is `_px`. PG-MPO splits by layer and every spatial
field is in world units except in `bbox_projection`.

**Theoretical motivation.** Contracts as *interfaces between measurement
operators*. A stage is reproducible iff its inputs are fully serialisable; making
that syntactically true is what makes the ablation study (§10.5) mechanical.

**Novelty contribution.** Enables the paper's per-stage ablation table: any stage
can be swapped for an oracle or a baseline by substituting one JSON file.

---

#### `scene_graph.py` — Stage 1

**Why necessary.** Everything downstream is grounded in what was actually drawn.
Physics needs mass and inertia; contact needs shape; the compiler needs support
surfaces and interaction candidates.

**How it differs from `mpg/scene.py`.** Three additions, one removal.
1. **Polygons.** `mpg/scene.py` produces only an AABB per object. PG-MPO computes
   a possibly-concave outline per object by α-shape, simplifies it with a bounded
   Douglas–Peucker tolerance, and decomposes it into convex parts by ear clipping
   + Hertel–Mehlhorn (P1b). Contact distance is the minimum exact convex–convex
   distance over part pairs (`geom.body_distance`), not the AABB gap and not the
   hull gap — so a concave figure contacts along its actual boundary.
2. **Mass and inertia from the polygon.** `m = ρ·A(P)`, `I = ρ·J(P)` about the
   centroid, both from the standard polygon moment integrals, with uniform areal
   density ρ = 1. This *removes* the `mass_proxy = area` heuristic
   (`geometry.py:43`) and, more importantly, removes any temptation to special-case
   discs vs. boxes: the inertia of a drawn circle comes out as `½mr²` because the
   polygon integral says so, not because someone wrote an `if`.
3. **Depth order becomes a partial order** with explicit evidence (occlusion from
   stroke overlap, support transitivity), rather than a total order induced by a
   sort key (`scene.py:112-116`).
**Static scenery.** Support surfaces are fitted from strokes no *dynamic* object
claims. Originally that meant the unclaimed strokes alone, which silently assumed
the ground was never a named object — an assumption every re-segmented dataset
breaks, with the whole scene free-falling as the symptom. `<sketch>_static.txt`
lifts the assumption into a declared input: one object name per line, read into
`SceneObject.static`. A static object's strokes feed surface fitting alongside the
unclaimed ones; it is excluded from interaction candidates (its filled outline is a
slab other bodies are drawn inside, so pairing it for non-penetration would eject
them); it is exempt from gravity, immovable in collisions and pinned to its drawn
pose; and it still receives a constant `_traj.txt` row, because the external
contract needs one per semantic object. `scripts/propose_static.py` proposes
candidates by running the surface fitter over each object's strokes in isolation.
Nothing branches on a name at any point — the declaration is data.

4. **Removed:** no temporal or physical field of any kind, per the spec. `scene.py`
   currently leaks `interactions` scored by a distance heuristic; PG-MPO keeps
   interaction *candidates* (which the spec requires) but they carry only geometry
   — gap, approach axis, shared support — and never a "likely to collide" score.

**Theoretical motivation.** Perception as a measurement operator producing a
sufficient statistic of the image for downstream physics. The sufficiency claim is
testable: if the polygon, the support surfaces and the camera are correct, the
sketch itself is never needed again.

**Novelty contribution.** "Physical properties are integrals of the drawn geometry"
is the sentence that lets the paper claim zero category-conditioned physics.

---

#### `motion_planner.py` — Stage 2 (LLM)

**Why necessary.** Only a language model can decide that "strikes the box and
pushes it" means *ball: roll → collide(box); box: rest → push*. That is semantics,
and it is the one thing the LLM is genuinely good at.

**How it differs from `mpg/program.py`.** The output type changes from a flat list
of phases to an **Executable Motion Graph** (§1.2 of the IR, below): each node
carries `precondition` and `postcondition` as *predicates over physical state*,
drawn from a closed vocabulary, plus a `velocity_profile` and an `interaction`
reference. The LLM chooses from enumerated predicate symbols; it never writes a
number with physical units. The existing K-sample + verifier-bank + repair loop
(`program.py:285-303`, `verify.py`) is retained wholesale — it is good work and it
is what makes the LLM stage reproducible.

**Theoretical motivation.** Semantic parsing into a typed IR with a checkable
well-formedness condition, rather than free-form generation. The LLM's output is
*validated*, not trusted: an ill-typed graph is rejected before any physics runs.

**Novelty contribution.** This is the sentence that distinguishes the paper from
"LLM writes trajectories": the LLM's entire output is a graph of symbols with a
formal execution semantics, and the paper can state exactly what the LLM is
allowed to say.

---

#### `motion_graph.py` — the IR

**Why necessary.** An IR needs an owner: well-formedness checking, execution
semantics, temporal solving, and graph edits (for replanning) must live in one
place with no LLM and no physics.

**How it differs.** `mpg/temporal.py:allocate_windows` distributes frames by
proportional rounding with `min_frames` clamps — a scheduling heuristic that
cannot detect a contradiction. PG-MPO replaces it with a **Simple Temporal Network**
(STN): node start/end times are variables, edges are difference constraints
(`t_j - t_i ∈ [l, u]`) coming from durations, orderings, and causal links. The STN
is solved by Bellman–Ford on the distance graph, which (a) yields the tightest
feasible interval per event for free, and (b) **returns a negative cycle as an
exact certificate of temporal contradiction** — no optimizer, no LLM, no
thresholds. That certificate is the first and cheapest of the three infeasibility
detectors in §9.

**Theoretical motivation.** Dechter–Meiri–Pearl temporal constraint networks;
the motion graph is a hybrid automaton whose guards are the postconditions and
whose mode invariants are the preconditions.

**Novelty contribution.** Timing stops being an allocation heuristic and becomes a
constraint-satisfaction problem with certificates. "Collision occurs before contact"
— the user's own example of a semantic conflict — is detected here as a negative
cycle, before a single state is rolled out.

---

#### `constraint_compiler.py` — Stage 3, the primary novelty

**Why necessary.** This is the module that makes the claim "physics knowledge has
a unified representation" true. Every physical rule in the system is a compilation
rule from a motion primitive to a set of constraints, in one table, and nowhere else.

**How it differs.** Today, physics is distributed across at least five files
(§0.1 row 4). PG-MPO has a single declarative registry:

```
ROLL   → [ ContinuousSupport(obj, surf, window),
           NonSliding(obj, surf, window),          # v_t = ω r, rolling without slip
           GravityLoad(obj, window),
           StayOnSegment(obj, surf, window) ]
JUMP   → [ Takeoff(obj, t_start), Airborne(obj, (t_start,t_land)), Landing(obj, t_land) ]
PUSH   → [ ContactMaintained(a, b, window),
           PreContactRest(b, before=t_contact),    # v_b = 0 before contact
           MomentumTransfer(a, b, t_contact) ]
COLLIDE→ [ DistanceThreshold(a, b, t_event), ContactEvent(a, b, t_event) ]
```

Deterministic, total, and pure: `compile(MotionGraph, SceneGraph) → ConstraintGraph`
is a function. No LLM, no optimization, no randomness. Given the same two inputs it
returns a byte-identical graph — a property asserted by a test.

**Theoretical motivation.** Compilation from a semantic IR to a constraint system,
in the sense of a program compiler lowering to an intermediate representation with
a well-defined target machine (here: the constrained dynamics of §5). Each rule is
a statement of physical knowledge that can be printed in the paper's appendix and
audited independently of any code path.

**Novelty contribution.** The headline claim. *Semantic motion is lowered to
executable physical constraints by a deterministic compiler.* The compiler's rule
table is the paper's contribution in a single figure, and its determinism is what
makes the whole pipeline reproducible despite containing an LLM.

---

#### `constraint_graph.py`

**Why necessary.** The compiled artefact needs structure, not just a list:
queries by object / by frame / by provenance, active-set maintenance, and
minimal-conflict extraction for the replanner.

**How it differs.** `GeometryConstraints` (`contracts.py:243`) is a flat list with
a single `for_object` accessor, and its constraints have no evaluator — they are
inert data that `dynamics.compile_scene` re-interprets by hand into `mode` arrays
and `contact_pairs` tuples. In PG-MPO a constraint **owns its residual function**
and, when one exists in closed form, **its projection operator**. The graph is a
temporal hypergraph (§7) and supports IIS extraction (§9.3).

**Theoretical motivation.** Constraint hypergraph; irreducible inconsistent
subsystem as the canonical explanation of infeasibility (Chinneck's deletion filter).

**Novelty contribution.** Explainability. When the system fails, it names the
minimal set of physical constraints that cannot hold together, and traces each
back to the primitive that produced it.

---

#### `physics_dynamics.py` — the dynamics model, independent of everything

**Why necessary.** One law, applied everywhere. This is the direct answer to
criticism 4.

**How it differs.** There is no verb dispatch and no per-motion closed form. There
is a single constrained equation of motion solved as a KKT system (§5.4). "Roll",
"swing", "orbit", "slide" and "ride" differ *only* in the Jacobian `J` assembled
from their active constraints. `initialize.py`'s 22 generator functions collapse to
zero. Collisions are impulse-resolved with restitution and Coulomb friction at
event times located by bisection inside the substep, not quantised to frames.

**Theoretical motivation.** Gauss's principle of least constraint: the realised
acceleration is the one closest, in the mass metric, to the unconstrained
acceleration among those satisfying the constraints. Equivalently the KKT system
of index-reduced constrained multibody dynamics. Rolling-without-slipping,
pendulum motion and orbital motion are *the same theorem* with different `J`.

**Novelty contribution.** Lets the paper say: the system contains exactly one
physical law and N compilation rules, where the rules are declarative and the law
is textbook. That is a much stronger claim than "we tuned a physics-inspired cost".

---

#### `interaction_graph.py`

**Why necessary.** Multi-object support without pairwise hardcoding. Objects must
evolve independently unless an edge connects them.

**How it differs.** `mpg/` handles pairs via `contact_pairs` — an
`O(n²)` list of tuples built in `dynamics._contact_pairs` and consumed by a Python
loop inside the MPPI cost (`optimize.py:70-77`). PG-MPO maintains a **time-varying
typed multigraph** `G_t` whose edges are created by the compiler (*planned*) and
detected during rollout (*realized*). Its connected components define the coupling
blocks of the KKT solve, so an object with no edges is integrated alone, exactly as
required.

**Theoretical motivation.** The interaction graph is the sparsity pattern of the
constraint Jacobian. Independent evolution is not a special case to be coded — it
is what block-diagonality means.

**Novelty contribution.** Planned-vs-realized graph comparison *is* the ordering
verifier: "did the collision edge appear at the frame the plan said, and did the
push edge appear only after it?" This replaces `validate._interaction_ordering`'s
hand-rolled gap scan with a graph isomorphism check over time.

---

#### `state_initializer.py` — Stage 4

**Why necessary.** The rollout needs `x(0)` for every object, and a bad initial
state is unrecoverable by any optimizer.

**How it differs.** `mpg/initialize.py` produces an entire 20-frame *trajectory* in
pixels. PG-MPO produces only `x(0)` — position, velocity, orientation, angular
velocity, contact mode, support reference, confidence — in world coordinates. The
initial state is *solved*, not assumed: position and orientation come from the
polygon; the contact mode comes from a support query; initial velocity comes from
the motion graph's first node precondition (a node requiring `moving` gets the
velocity implied by its own postcondition and the STN duration, solved by inverting
the ballistic/rolling relation), and is otherwise zero.

**Theoretical motivation.** Initialisation as inverse dynamics against the plan's
own boundary conditions.

**Novelty contribution.** Every initial state carries a **confidence** derived from
how over-determined it was by scene evidence, which then propagates through the
rollout (§5.6) and appears in the violation report. The system can say *how much*
of its answer was measured versus imposed.

---

#### `state_rollout.py` — Stage 5

**Why necessary.** Turns `(x(0), MotionGraph, ConstraintGraph, θ)` into a state
trajectory. This is the "forward model" that the optimizer calls and the verifier
inspects.

**How it differs.** In `mpg/`, the forward model does not exist as a separate thing:
"physics" is the `project()` call inside the MPPI sampler
(`optimize.py:105,122,130`). Here, rollout is a pure function, callable and testable
without any optimizer, and MPPI merely calls it. Integration runs at `dt = 1/k`
frames (k = 8 default) with event bisection, then samples at frame boundaries.

**Theoretical motivation.** Event-driven hybrid integration: piecewise-smooth flow
between guard crossings, impulsive reset maps at crossings.

**Novelty contribution.** Enforces the separation the paper claims — *MPPI is the
optimizer, not the physics engine* — as a compile-time fact rather than a promise:
`state_rollout` does not import `constraint_optimizer`, and `physics_dynamics` does
not import `torch`.

---

#### `constraint_verifier.py` — Stage 6

**Why necessary.** Optimization needs a structured, per-constraint, per-frame error
signal — not a scalar.

**How it differs.** `mpg/validate.py` computes 7 aggregate scores over *pixel boxes*
and squashes them to one `final_score` with `np.average`. PG-MPO evaluates each
compiled constraint's residual over its temporal support in *world units* and emits
a record per (constraint, frame) violation: status, frame, severity, residual,
provenance. There is no primary scalar. An aggregate is computed for reporting
only and is explicitly marked as derived.

**Theoretical motivation.** The verifier is the constraint-violation functional of
the optimization problem. Verification and optimization then share one definition of
"correct", which is precisely what is missing today (`_project_surface` vs.
`find_support`, §0.1 row 3). This single change eliminates the class of bug that
produced the `physic4` regression.

**Novelty contribution.** *Verification produces structured constraint violations,
which are the optimizer's input.* The loop closes, and the paper's Figure "violation
report → repair" becomes literal.

---

#### `constraint_optimizer.py` — Stage 7

**Why necessary.** Something must repair violations, and it must do so by minimising
constraint loss in state space.

**How it differs.** Three changes.
1. **Decision variable.** Not pixels, not states: a low-dimensional **control
   parameter vector** `θ ∈ R^d`, d ≈ 10–60, declared by the compiler (initial
   impulses, actuation-profile coefficients in a Bernstein basis, per-contact
   friction/restitution residuals within bounded priors, STN timing slack, and the
   scene's dimensionless gravity). Physical plausibility is then structural: any
   `θ` produces a dynamically consistent trajectory, because the rollout integrates
   real dynamics. In `mpg/`, most points in the search space are physically
   impossible and only the projection keeps them tolerable.
2. **Objective.** Augmented Lagrangian over the compiled constraints (§8), with
   per-constraint multipliers updated *from the violation report*. Satisfied
   constraints exert no force on the solution; violated ones have their penalty
   escalated. "Repair only what is violated" becomes an algorithm with a convergence
   theory, not a heuristic.
3. **Repair ladder.** Closed-form projection for constraints that admit one
   (feasibility restoration, alternating projections), MPPI for the rest.

**Theoretical motivation.** Method of multipliers (Bertsekas) for the outer loop;
model-predictive path integral control (Williams et al.) as the derivative-free
inner solver, which is appropriate because the rollout is non-smooth at contact
events; Dykstra's alternating projection for the restoration phase.

**Novelty contribution.** *Trajectory optimization is performed in state space under
compiled constraints, driven by a structured violation report.* Both halves of that
sentence are new relative to the current system.

---

#### `adaptive_replanner.py` — Stage 8

**Why necessary.** Some failures are not repairable by optimization at any budget,
because the constraint set is unsatisfiable. Grinding MPPI on those wastes compute
and produces confidently wrong animations.

**How it differs.** There is no equivalent today; failure is silent
(`runner._optimize_stage` catches every exception and keeps the initialization,
`runner.py:147-149`). PG-MPO triages deterministically:

| detector | cost | verdict | action |
|---|---|---|---|
| STN negative cycle | O(VE), exact | temporal contradiction | LLM patch |
| predicate conflict (pre/postcondition lattice) | O(E), exact | semantic contradiction | LLM patch |
| IIS over hard constraints (deletion filter) | k × optimizer budget | semantic contradiction | LLM patch |
| violations exist, no IIS, all projectable | cheap | geometric violation | projection only |
| violations exist, no IIS, otherwise | — | physical violation | optimization only |

The LLM receives the **Failure Report** (§9) and the affected sub-graph only, and
returns a **patch** — a list of graph edit operations — not a new program. Patches
are applied deterministically, re-verified, and accepted only if they improve the
report lexicographically on `(hard failures, total severity)`. Bounded to R = 2
rounds, so the loop provably terminates.

**Theoretical motivation.** Counterexample-guided refinement: the verifier's
certificate is the query given back to the generator. Minimal-conflict explanation
keeps the query small, which is what makes small, auditable LLM edits possible.

**Novelty contribution.** *Semantic contradictions trigger adaptive replanning,
physical violations do not.* The triage rule is deterministic and printable, so the
paper can report exactly how often each path fired across the 9 scenes.

---

#### `bbox_projection.py` — Stage 9

**Why necessary.** OmniScribble consumes `[x,y,w,h]` in pixels. Something must
convert, once, at the end.

**How it differs.** It is the *only* place where the camera, canvas scale, offset
and y-flip exist. In `mpg/` that transform is implicit and everywhere. Here it is a
single invertible affine operator applied to the final state trajectory, with a
declared inverse used by the initializer to lift the scene into world coordinates
— so the round-trip is testable to machine precision.

**Theoretical motivation.** Orthographic camera model; the projection is a fixed
linear map, hence the whole pipeline is scale- and translation-equivariant, a
property the paper can state and a test can assert.

**Novelty contribution.** *Bounding boxes are only the final projection.*

---

#### `renderer.py`

**Why necessary.** GIF/SVG output and the debug overlay for the paper's figures.

**How it differs.** Absorbs `mpg/render_debug.py` and `mpg/svgtogif.py`, and adds a
**constraint overlay**: violated constraints drawn on the frame they fail, colour-keyed
by severity. That figure is the paper's explainability evidence.

**Theoretical motivation.** None — it is presentation. Stated explicitly so no
physical meaning is ever attached to it.

**Novelty contribution.** Indirect: makes the violation report legible to a reader.

---

#### `pipeline.py` / `runner.py`

**Why necessary.** Orchestration, artefact dumping, CLI, and the outer repair loop.

**How it differs.** `mpg/runner.py` is a linear 8-step script. `pipeline.py` runs
a **fixed-point loop** with an explicit budget and a monotone acceptance criterion,
and dumps every intermediate contract. Stage skipping (`--stop_after`) and mock mode
are preserved.

---

## 2. Module dependency graph

```
                                   pipeline.py / runner.py
                                             │
        ┌──────────────┬─────────────────────┼──────────────────┬──────────────┐
        ▼              ▼                     ▼                  ▼              ▼
 scene_graph.py  motion_planner.py   constraint_optimizer.py  adaptive_    bbox_projection.py
        │              │                     │                 replanner.py        │
        │              ▼                     │                     │               ▼
        │       motion_graph.py ◄────────────┼─────────────────────┤          renderer.py
        │              │                     │                     │
        │              ▼                     │                     │
        │     constraint_compiler.py         │                     │
        │              │                     │                     │
        │              ▼                     │                     │
        │      constraint_graph.py ◄─────────┴─────────────────────┘
        │              │                     ▲
        │              │                     │
        │              ▼                     │
        │      state_initializer.py    constraint_verifier.py
        │              │                     ▲
        │              ▼                     │
        │       state_rollout.py ────────────┘
        │              │
        │              ├──────────────┐
        │              ▼              ▼
        │     physics_dynamics.py  interaction_graph.py
        │              │              │
        └──────────────┴──────────────┴────► contracts.py / types.py / units.py / config.py
                                              (leaves; import nothing from pgmpo)

 reused, unchanged:  mpg.perception.{svg_geometry,surfaces}   mpg.llm.{client,cache,env}   mpg.io
```

Textual adjacency, for the CI check:

| module | may import |
|---|---|
| `types`, `units` | — |
| `contracts` | `types`, `units` |
| `config` | `types` |
| `scene_graph` | `contracts`, `config`, `mpg.perception.*` |
| `motion_planner` | `contracts`, `config`, `motion_graph`, `mpg.llm.*`, `mpg.verify` |
| `motion_graph` | `contracts`, `types` |
| `constraint_compiler` | `contracts`, `motion_graph`, `constraint_graph`, `config` |
| `constraint_graph` | `contracts`, `types` |
| `physics_dynamics` | `contracts`, `types`, `units` |
| `interaction_graph` | `contracts`, `types` |
| `state_initializer` | `contracts`, `scene_graph`(types only), `motion_graph`, `constraint_graph`, `physics_dynamics` |
| `state_rollout` | `contracts`, `physics_dynamics`, `interaction_graph`, `constraint_graph`, `motion_graph` |
| `constraint_verifier` | `contracts`, `constraint_graph`, `interaction_graph` |
| `constraint_optimizer` | `state_rollout`, `constraint_verifier`, `constraint_graph`, `config` |
| `adaptive_replanner` | `constraint_verifier`, `constraint_graph`, `motion_graph`, `mpg.llm.*` |
| `bbox_projection` | `contracts`, `units` |
| `renderer` | `contracts`, `bbox_projection` |
| `pipeline` | everything |

No module appears in its own transitive closure. `physics_dynamics` cannot reach
`motion_graph`; `state_rollout` cannot reach `constraint_optimizer`.

---

## 3. Data flow

```
data/<sketch>/<sketch>.svg  +  <sketch>_semantic.txt  +  <sketch>_static.txt  +  caption
        │
        ▼  scene_graph.build()                              [deterministic]
SceneGraph                    objects{polygon, mass, inertia, support, depth}, surfaces, camera
        │
        ▼  motion_planner.plan()                            [LLM, K samples, cached]
MotionGraph (raw)             nodes{primitive, pre, post, profile}, edges{seq, causal, sync}
        │
        ▼  motion_graph.wellformed() + solve_stn()          [deterministic]
MotionGraph (typed, scheduled)  every node has a feasible [t_lo, t_hi]
        │                       └── negative cycle ⇒ FailureReport(temporal_contradiction) ──┐
        ▼  constraint_compiler.compile()                    [deterministic, pure]            │
ConstraintGraph               constraints{residual, projection?, scope, support, hardness}   │
        │                     + control-parameter schema Θ                                   │
        ▼  state_initializer.initialize()                                                    │
State x(0) per object         (p, v, θ, ω, mode, support, contacts, confidence)  world units │
        │                                                                                    │
        ▼  state_rollout.rollout(x0, Θ=θ)          ◄──────────────┐                          │
StateTrajectory X[0..T-1]     + realized InteractionGraph G_t     │                          │
        │                                                         │                          │
        ▼  constraint_verifier.verify(CG, X, G)                   │                          │
ViolationReport               per-constraint, per-frame, severity │                          │
        │                                                         │                          │
        ├── no violation ────────────────────────────────┐        │                          │
        │                                                 │        │                          │
        ▼  adaptive_replanner.triage()                    │        │                          │
   ┌────┴──────────────┬────────────────────┐             │        │                          │
geometric          physical            semantic ──────────┼────────┼──────────────────────────┤
   │                   │                    │             │        │                          │
   ▼                   ▼                    ▼             │        │                          ▼
projection    constraint_optimizer     FailureReport ──► motion_planner.patch()  [LLM]  ◄─────┘
   │            (AL + MPPI on θ)            │             │        │
   └───────────────────┴────────────────────┴─────────────┘        │
                       │  θ*                                       │
                       └───────────────────────────────────────────┘
        │
        ▼  bbox_projection.project()                       [affine, once]
{name: [[x,y,w,h] × 20]}   pixels, y-down, top-left origin
        │
        ├──► mpg.io.write_traj  →  <sketch>_traj.txt       ← EXTERNAL CONTRACT, unchanged
        └──► renderer  →  GIF / SVG / constraint overlay
```

Every box is dumped as JSON under `outputs/<run>/<scene>/pgmpo/`.

---

## 4. API specification

Signatures are normative. Types are pydantic models from `contracts.py`.

```python
# ---------- scene_graph.py -----------------------------------------------
def build(cfg: PGConfig,
          assignment: dict[str, list[int]] | None = None,
          caption: str = "") -> SceneGraph: ...
    """Deterministic. Reads <sketch>.svg. No temporal or physical fields."""

# ---------- motion_planner.py --------------------------------------------
def plan(cfg: PGConfig, scene: SceneGraph,
         client: LLMClient | None = None) -> tuple[MotionGraph, PlanReport]: ...
    """K candidates, verified and selected. Falls back to geometry_plan()."""

def geometry_plan(scene: SceneGraph) -> MotionGraph: ...
    """LLM-free fallback. Deterministic. Used when offline or quota-limited."""

def patch(cfg: PGConfig, scene: SceneGraph, graph: MotionGraph,
          report: FailureReport, client: LLMClient) -> list[GraphEdit]: ...
    """Returns edit ops for the primitives named in the report. Never a full graph."""

# ---------- motion_graph.py ----------------------------------------------
def wellformed(graph: MotionGraph, scene: SceneGraph) -> list[TypeError_]: ...
def solve_stn(graph: MotionGraph, num_frames: int) -> Schedule | TemporalConflict: ...
def apply_edits(graph: MotionGraph, edits: list[GraphEdit]) -> MotionGraph: ...
def execution_order(graph: MotionGraph) -> list[NodeId]: ...

# ---------- constraint_compiler.py ---------------------------------------
def compile(graph: MotionGraph, scene: SceneGraph, schedule: Schedule,
            cfg: PGConfig) -> ConstraintGraph: ...
    """Pure and total. Same inputs ⇒ byte-identical output. No LLM, no RNG."""

RULES: dict[PrimitiveType, ConstraintRule]      # the physics knowledge base
def register_rule(p: PrimitiveType) -> Callable[[ConstraintRule], ConstraintRule]: ...

# ---------- constraint_graph.py ------------------------------------------
class ConstraintGraph:
    constraints: list[Constraint]
    def for_object(self, obj: ObjectId) -> list[Constraint]: ...
    def at_frame(self, t: int) -> list[Constraint]: ...
    def active_set(self, X: StateTrajectory, t: int) -> list[Constraint]: ...
    def hard(self) -> list[Constraint]: ...
    def from_primitive(self, node: NodeId) -> list[Constraint]: ...
    def parameter_schema(self) -> ParameterSchema: ...   # Θ: names, bounds, priors

# ---------- physics_dynamics.py ------------------------------------------
def mass_matrix(bodies: list[BodyProperties]) -> np.ndarray: ...          # block diag
def assemble_jacobian(cs: list[Constraint], X: WorldState) -> tuple[np.ndarray, np.ndarray]:
    """Returns (J, jdot_qdot) for the currently active equality constraints."""
def constrained_accel(M, f, J, jdot_qdot) -> tuple[np.ndarray, np.ndarray]:
    """KKT solve. Returns (qddot, lambda). Gauss's principle of least constraint."""
def resolve_impulse(a: BodyState, b: BodyState, n: Vec2, r_a: Vec2, r_b: Vec2,
                    e: float, mu: float) -> tuple[Vec2, Vec2, float, float]: ...
def step(X: WorldState, forces: Forces, active: list[Constraint],
         dt: float) -> tuple[WorldState, StepTrace]: ...
    """Semi-implicit Euler + position projection. Pure. No torch. No verbs."""

# ---------- interaction_graph.py -----------------------------------------
def planned(graph: MotionGraph, cg: ConstraintGraph) -> InteractionGraph: ...
def detect(X: WorldState, scene: SceneGraph, cfg: PGConfig) -> InteractionGraph: ...
def coupling_blocks(g: InteractionGraph) -> list[list[ObjectId]]: ...
def compare(planned: InteractionGraphSeries,
            realized: InteractionGraphSeries) -> list[EdgeDiscrepancy]: ...

# ---------- state_initializer.py -----------------------------------------
def initialize(scene: SceneGraph, graph: MotionGraph, cg: ConstraintGraph,
               cfg: PGConfig) -> WorldState: ...
    """World coordinates. Every field solved or explicitly defaulted with confidence."""

# ---------- state_rollout.py ---------------------------------------------
def rollout(x0: WorldState, graph: MotionGraph, cg: ConstraintGraph,
            theta: Parameters, cfg: PGConfig) -> RolloutResult: ...
    """Pure function of (x0, graph, cg, theta). Deterministic. No optimizer import."""

def rollout_batch(x0, graph, cg, thetas: np.ndarray, cfg) -> list[RolloutResult]: ...
    """Vectorised over candidate parameters, for MPPI. Same semantics as rollout()."""

# ---------- constraint_verifier.py ---------------------------------------
def verify(cg: ConstraintGraph, X: StateTrajectory,
           G: InteractionGraphSeries, cfg: PGConfig) -> ViolationReport: ...
    """Machine-readable. No single score is the primary output."""

# ---------- constraint_optimizer.py --------------------------------------
def optimize(x0, graph, cg, theta0, cfg) -> OptimizeResult: ...
    """Augmented Lagrangian outer loop; MPPI inner loop; projection restoration."""
def project_states(X: StateTrajectory, violated: list[Constraint],
                   cfg: PGConfig) -> tuple[StateTrajectory, ProjectionTrace]: ...

# ---------- adaptive_replanner.py ----------------------------------------
def triage(report: ViolationReport, cg: ConstraintGraph,
           graph: MotionGraph) -> Verdict: ...            # deterministic
def failure_report(verdict: Verdict, cg: ConstraintGraph,
                   graph: MotionGraph, report: ViolationReport) -> FailureReport: ...
def extract_iis(cg: ConstraintGraph, oracle: FeasibilityOracle) -> list[ConstraintId]: ...

# ---------- bbox_projection.py -------------------------------------------
class Camera:                      # the only pixel-aware object in the system
    def to_world(self, p_px: np.ndarray) -> np.ndarray: ...
    def to_pixels(self, p_world: np.ndarray) -> np.ndarray: ...
def project(X: StateTrajectory, scene: SceneGraph,
            cam: Camera, cfg: PGConfig) -> dict[str, list[list[float]]]: ...
    """THE external contract: {name: [[x, y, w, h] × num_frames]}, y-down, top-left."""

# ---------- pipeline.py --------------------------------------------------
def run(cfg: PGConfig, graph: MotionGraph | None = None) -> Artifacts: ...
```

---

## 5. State representation

### 5.1 World frame and nondimensionalisation

The sketch carries no absolute scale, so an absolute metric frame would be
fictitious. PG-MPO works in a **similarity-normalised world frame**:

- Length unit `L` = median object extent in pixels (the existing `scene_unit_px`).
- Time unit `T` = one frame.
- World frame `W`: origin at the canvas bottom-left, **y up**, isotropic scale `1/L`.

Camera (orthographic, fixed per scene):

```
p_px = o + L · diag(1, −1) · p_world ,     o = (0, H_px)
p_world = diag(1, −1) · (p_px − o) / L
```

All physical quantities are then dimensionless. Gravity is the single dimensionless
scene parameter `ĝ = g·T²/L` — an inverse Froude number. It is **estimated, then
optimized**: each gravity-witnessing primitive `k` (a fall of height `d_k` over
`n_k` frames, a roll of distance `d_k` down incline `α_k`) yields
`ĝ_k = 2d_k / (n_k² sin α_k)`, and the initial estimate is the weighted
log-least-squares consensus

```
log ĝ₀ = ( Σ_k w_k log ĝ_k ) / ( Σ_k w_k ) ,     w_k = witness confidence
```

with the residual spread reported as `scale.confidence`. This replaces
`temporal._solve_gravity`'s `max(candidates)`. If the spread exceeds a tolerance the
witnesses are mutually inconsistent — a *temporal* contradiction, routed to §9.
`ĝ` then enters the optimizer's parameter vector with a log-normal prior centred on
`ĝ₀`, so the final value is chosen by the same objective as everything else.

### 5.2 Per-object state

Continuous part, per object `i`, world units:

```
ξ_i = ( p ∈ R²,  v ∈ R²,  φ ∈ R,  ω ∈ R )  ∈  R⁶        SE(2) pose + twist
```

Discrete part:

```
σ_i = ( mode,  support_ref,  contact_set )
  mode         ⊆ {FREE, SUPPORTED, PIVOTED, ORBITING, ATTACHED, ACTUATED}
  support_ref  SurfaceId | ObjectId | ⊥
  contact_set  set of (other, normal, is_impulsive)
```

`mode` is **derived, never authored**: it is the label of the currently active
constraint subset, computed by `constraint_graph.active_set`. There is no place
where a mode is assigned by name.

Constant body properties (from `scene_graph`, never optimized):

```
β_i = ( polygon P_i in body frame,  m_i = ρ·A(P_i),  I_i = ρ·J(P_i),  centroid offset )
```

Derived and recorded per step for explainability, **not integrated as state** —
this is deliberate: acceleration is a consequence of forces and constraints, and
storing it as an independent variable would allow states that no force can produce:

```
a_i(t), α_i(t), λ(t) (constraint forces), impulses, kinetic/potential energy
```

### 5.3 Global state and trajectory

```
X(t)  = ( {ξ_i(t)}, {σ_i(t)}, G_t )          G_t = interaction graph at t
X[0:T] = StateTrajectory                      T = num_frames = 20
```

Internally the rollout integrates at `dt = 1/k` frames (`k = 8`); `StateTrajectory`
stores frame samples plus the located event times at full sub-frame resolution.

### 5.4 Dynamics — one law

Stack generalised coordinates `q = (p₁, φ₁, p₂, φ₂, …) ∈ R^{3n}`, block-diagonal
mass `M = diag(m₁, m₁, I₁, …)`. Active equality constraints give `g(q) = 0` with
Jacobian `J = ∂g/∂q`. The realised acceleration is the KKT solution

```
⎡ M   Jᵀ ⎤ ⎡ q̈ ⎤   ⎡ f ⎤
⎢        ⎥ ⎢   ⎥ = ⎢   ⎥ ,     f = f_gravity + f_control + f_friction
⎣ J   0  ⎦ ⎣ λ ⎦   ⎣ −J̇q̇ − 2βJq̇ − β²g ⎦        (Baumgarte stabilisation β)
```

equivalently `q̈ = argmin ½‖q̈ − M⁻¹f‖²_M  s.t.  Jq̈ + J̇q̇ = 0` — Gauss's principle
of least constraint. Inequality constraints (non-penetration, stay-on-segment) are
handled by an active-set loop: a constraint enters when `g < 0 ∧ Jq̇ < 0`, leaves
when `λ < 0`.

Impulsive events (contact, collision, landing) are located inside a substep by
bisection on the guard `g_c(q) = 0`, then resolved with the Newton restitution law
and a Coulomb friction cone, including lever arms `r × n` so that spin emerges from
off-centre impacts rather than being scripted.

Rolling without slipping is not a special case: it is the constraint
`v_t − ω r = 0` contributing a row to `J`. Pendulum motion is `‖p − pivot‖ = ℓ`.
Orbit is `‖p − c‖ = r`. Same solver.

### 5.5 Control parameters `θ`

Declared by the compiler, bounded, low-dimensional:

| group | source | dim per instance | bounds |
|---|---|---|---|
| initial impulse | LAUNCH / first moving node | 2 | ‖·‖ ≤ v_max |
| actuation profile | ACTIVE primitive | 2 × n_b (n_b = 3, Bernstein) | ‖·‖ ≤ f_max |
| contact residual (e, μ) | each contact edge | 2 | prior ± 0.15 |
| timing slack | each STN event | 1 | inside the STN interval |
| gravity ĝ | scene | 1 | log-normal around ĝ₀ |

Typical `d` = 12–60 for the nine scenes. This is what MPPI searches.

### 5.6 Confidence

`c_i(t) ∈ [0,1]` measures *how much of this object's motion was produced by the
dynamics rather than imposed by projection*:

```
c_i(t) = c_i(0) · exp( − Σ_{τ ≤ t} ‖Δv_i^{proj}(τ)‖ / v_scale )
```

where `Δv^proj` is the velocity change attributable to feasibility restoration
(§7.3) rather than to a force or a resolved impulse. `c_i(0)` comes from how
over-determined the initial state was by scene evidence. A trajectory that only
looks right because it was repeatedly snapped into place reports low confidence,
and says so per object and per frame.

---

## 6. Constraint representation

### 6.1 The object

```python
class Constraint(BaseModel):
    id: ConstraintId
    kind: ConstraintKind                 # ContinuousSupport, NonSliding, ...
    scope: list[ObjectId]                # 1 for unary, 2 for binary, n for n-ary
    reference: SurfaceId | ObjectId | None
    support: TemporalSupport             # frames, or event-relative window
    relation: Literal["eq", "geq"]       # g(x) = 0  or  g(x) ≥ 0
    hardness: Literal["hard", "soft"]
    weight: float                        # w_c, prior importance
    tolerance: float                     # τ_c, world units — the scale of "a violation"
    params: dict[str, float | list[float]]
    provenance: Provenance               # node_id, rule_id, layer
    projectable: bool
```

with two behaviours resolved from a registry keyed by `kind` (never by object):

```python
def residual(c, X, t) -> float | np.ndarray       # g_c;  ≥ 0 means satisfied for "geq"
def jacobian(c, X, t) -> np.ndarray               # ∂g/∂q, for the KKT assembly
def project(c, X, t) -> WorldState | None         # closed-form, when projectable
```

`residual` is the *single* definition of correctness. `physics_dynamics` uses it to
enforce, `constraint_verifier` uses it to judge, `constraint_optimizer` uses it to
penalise. The three can no longer disagree — which is the structural fix for §0.1
row 3.

### 6.2 The vocabulary

Grouped by layer so the paper can present them as a knowledge base. Each carries
its residual in world units.

**Kinematic / geometric** (projectable, closed-form)
`ContinuousSupport(o, s)` `g = n·(p − p_s) − h_o(n)` = 0
`StayOnSegment(o, s)` `g = min(t, ℓ − t)` ≥ 0
`InsideCanvas(o)` `g = signed distance to the border` ≥ 0 — *provenance: `render`, the only image-space constraint in the system, tagged as such*
`Attach(a, b, δ)` `g = (p_a − p_b) − R(φ_b)δ` = 0
`Pivot(o, c, ℓ)` `g = ‖p − c‖ − ℓ` = 0
`Orbit(o, c, r)` `g = ‖p − c‖ − r` = 0
`NoPenetrate(a, b)` `g = d_GJK(P_a, P_b)` ≥ 0

**Dynamic**
`GravityLoad(o)` declares `f += (0, −ĝ m)` over its support
`NonSliding(o, s)` `g = v_t − ω r` = 0
`FrictionCone(o, s)` `g = μλ_n − |λ_t|` ≥ 0
`MomentumTransfer(a, b, t*)` `g = Δ(m_a v_a + m_b v_b)` = 0 across the event
`RestitutionLaw(a, b, t*)` `g = v_rel⁺·n + e v_rel⁻·n` = 0
`EnergyNonIncrease(o, w)` `g = E(t) − E(t+1)` ≥ 0 for passive objects

**Temporal / causal**
`EventOrder(e₁, e₂, Δ)` `g = t(e₂) − t(e₁) − Δ` ≥ 0
`PreContactRest(b, t*)` `g = ‖v_b(t)‖` = 0 for `t < t*`
`ContactMaintained(a, b, w)` `g = d_GJK − ε` ≤ 0 over `w`
`Airborne(o, w)` `g = gap to nearest surface` > 0 over `w`
`ReachAt(o, x*, t*)` `g = ‖p(t*) − x*‖` = 0

**Semantic (from postconditions)**
`Displacement(o, ≥ d)` `TargetVelocity(o, > 0, t)` `AtRest(o, w)`

### 6.3 The compiler rule table

A rule is a pure function `(node, scene, schedule) → list[Constraint]`, registered
against one primitive type. Two illustrative entries, in full:

```python
@register_rule(PrimitiveType.ROLL)
def _roll(node, scene, sched) -> list[Constraint]:
    s = scene.support_of(node.object)          # geometric query, no category
    w = sched.window(node.id)
    return [ ContinuousSupport(node.object, s, w, hard=True),
             NonSliding(node.object, s, w, hard=False),
             GravityLoad(node.object, w),
             StayOnSegment(node.object, s, w, hard=True) ]

@register_rule(PrimitiveType.PUSH)
def _push(node, scene, sched) -> list[Constraint]:
    b, t = node.interaction.target, sched.event(node.id, "contact")
    return [ PreContactRest(b, before=t, hard=True),
             ContactMaintained(node.object, b, sched.window(node.id), hard=False),
             MomentumTransfer(node.object, b, at=t, hard=True),
             RestitutionLaw(node.object, b, at=t, hard=False) ]
```

The whole table is ~20 such functions. That table **is** the physics knowledge of
the system, and it is the paper's central figure.

---

## 7. Interaction graph representation

### 7.1 Structure

A time-indexed typed multigraph `G_t = (V, E_t)`:

- `V` = objects ∪ surfaces (surfaces are immovable vertices with infinite mass).
- `E_t` = typed edges, each carrying geometry:

| type | created by | payload |
|---|---|---|
| `support` | resting contact | surface id, normal, gap |
| `contact` | persistent touching | normal, tangent, λ_n, λ_t |
| `collision` | guard crossing | normal, impulse, e, μ, event time |
| `push` | sustained contact with transfer | direction, transferred momentum |
| `attach` | rigid link | fixed offset δ |
| `pivot` | revolute joint | pivot point |

Two series exist and are compared:

- **planned** `Ĝ_t`, emitted by the compiler from the motion graph's interactions;
- **realized** `G_t`, detected during rollout by geometric predicates (GJK distance
  below `ε`, relative normal velocity sign, impulse magnitude).

### 7.2 Role in dynamics

`G_t`'s connected components are the **coupling blocks** of the KKT system. Objects
in different components are integrated independently, which is exactly the required
"each object evolves independently unless connected by an interaction" — not as a
coded special case, but as block-diagonality of `M` and `J`. There is no pairwise
`if a and b` anywhere; the `n`-body case is the same code as the 2-body case.

### 7.3 Role in verification

`interaction_graph.compare(Ĝ, G)` returns typed discrepancies —
`edge_missing`, `edge_spurious`, `edge_late(Δ frames)`, `edge_wrong_type` — which
map one-to-one onto violations of the temporal/causal constraints. This is the
principled replacement for `validate._interaction_ordering`'s hand-rolled gap scan,
and it is what makes "collision occurs before contact" detectable as a graph fact
rather than a numeric coincidence.

---

## 8. Optimization objective

### 8.1 Problem

Find control parameters `θ` such that the rollout satisfies the compiled constraints:

```
minimise    J_task(θ)
subject to  g_c(X(θ)) = 0        c ∈ C_eq
            g_c(X(θ)) ≥ 0        c ∈ C_ineq
where       X(θ) = rollout(x₀, MotionGraph, ConstraintGraph, θ)
```

Hard constraints are enforced *inside* the rollout (KKT + projection) and appear
here only as residual drift; soft constraints are enforced *here*.

### 8.2 Task cost (regularisers only — no pixels)

```
J_task(θ) = w_e ‖θ_ctrl‖²_W                     control effort
          + w_s Σ_i Σ_t ‖a_i(t)‖² Δt            acceleration (smoothness prior)
          + w_p ‖θ − θ₀‖²_Σ                     prior / intent preservation
          + w_g (log ĝ − log ĝ₀)² / σ_g²        gravity prior
```

Note what is *absent*: no term compares pixels, boxes, or renderings. "Intent
preservation" is a prior on the **parameters**, not on a pixel trajectory — this
replaces the DCT-on-pixel-displacement `intent` term in `optimize._Cost:57-61`.

### 8.3 Constraint loss — augmented Lagrangian

Per-constraint aggregated residual over its temporal support `S_c`, normalised by
its own tolerance so the terms are commensurable and dimensionless:

```
ĝ_c(θ) = ( 1/|S_c| Σ_{t∈S_c} ρ_hub( g_c(X(θ), t) / τ_c )² )^{1/2}      for "eq"
ĝ_c(θ) = ( 1/|S_c| Σ_{t∈S_c} max(0, −g_c(X(θ), t) / τ_c)² )^{1/2}      for "geq"
```

Augmented Lagrangian:

```
L(θ; λ, ρ) = J_task(θ)
           + Σ_{c ∈ C_eq}   [ λ_c ĝ_c + (ρ_c/2) ĝ_c² ]
           + Σ_{c ∈ C_ineq} (1/2ρ_c) [ max(0, λ_c + ρ_c ĝ_c)² − λ_c² ]
```

**The multiplier update is the feedback loop.** After each outer iteration, using
the ViolationReport `V`:

```
λ_c ← max(0, λ_c + ρ_c · ĝ_c(V))
ρ_c ← γ ρ_c    if ĝ_c(V) > η · ĝ_c^{prev}     (γ = 4, η = 0.75)
ρ_c ← ρ_c      otherwise
```

Constraints reported as satisfied have `ĝ_c = 0`, so their `λ` and `ρ` are unchanged
and they exert no pressure on the solution. **"Repair only the violated constraints"
is therefore not a heuristic — it is what the method of multipliers does**, with the
standard local convergence guarantee for bounded `ρ`.

### 8.4 Inner solver — MPPI on parameters

```
ε^{(m)} ~ N(0, Σ),  m = 1..M                 Σ from the parameter schema's bounds
L_m = L(θ + ε^{(m)}; λ, ρ)                   via rollout_batch
w_m = softmax( −(L_m − min L) / κ )
θ  ← θ + Σ_m w_m ε^{(m)}
```

Derivative-free is the right choice: the rollout is non-smooth at contact events, so
gradients are unreliable exactly where the interesting constraints live. `Σ` shrinks
geometrically with a patience-based stop, as in the current implementation.

### 8.5 Restoration phase — projection

For violated constraints with `projectable = True` and disjoint scopes, run
alternating projections on the state trajectory (Dykstra), bypassing MPPI entirely.
For convex sets this converges to the projection onto the intersection; for
`NoPenetrate` (non-convex) only local convergence is claimed, and the claim is
stated in the paper rather than glossed. Every projection records its `Δv`, which
reduces confidence (§5.6) — projections are never free.

### 8.6 Outer loop and termination

```
for r in 1..R_outer:                          # R_outer = 6
    X   ← rollout(θ)
    V   ← verify(X)
    verdict ← triage(V)
    if verdict is CLEAN:            break
    if verdict is GEOMETRIC:        X, θ ← restore(X, θ, V)
    elif verdict is PHYSICAL:       θ ← mppi(θ, λ, ρ);  update(λ, ρ, V)
    elif verdict is SEMANTIC:       goto replan            # ≤ 2 times total
    keep best V by lexicographic (n_hard_fail, Σ severity)
```

Monotone acceptance on a lexicographic key over a finite budget ⇒ termination is
guaranteed, and the returned result is never worse than the initialisation.

---

## 9. Failure report schema

### 9.1 Violation report (Stage 6 output — the optimizer's input)

```jsonc
{
  "sketch": "physic",
  "iteration": 2,
  "violations": [
    {
      "constraint_id": "c17",
      "constraint": "ContinuousSupport",
      "status": "fail",                    // pass | warn | fail
      "scope": ["ball"],
      "reference": "surf_1",
      "frames": [12, 13, 14],
      "worst_frame": 12,
      "severity": 0.73,                    // ψ(residual / tolerance) ∈ [0,1]
      "residual": 0.41,                    // world units (multiples of L)
      "residual_px_equivalent": 13.1,      // for humans only, never optimized
      "hardness": "hard",
      "projectable": true,
      "provenance": { "node": "ball#1", "primitive": "roll", "rule": "R_ROLL_1" }
    },
    {
      "constraint_id": "c31", "constraint": "CollisionOrder",
      "status": "pass", "scope": ["ball", "box"],
      "frames": [18], "severity": 0.0, "residual": 0.0,
      "hardness": "hard", "projectable": false,
      "provenance": { "node": "ball#2", "primitive": "collide", "rule": "R_COLLIDE_0" }
    }
  ],
  "interaction_discrepancies": [
    { "type": "edge_late", "edge": "collision(ball,box)",
      "planned_frame": 14, "realized_frame": 18, "delta": 4 }
  ],
  "confidence": { "ball": 0.94, "box": 0.71 },
  "derived_aggregate": { "hard_failures": 1, "total_severity": 0.73, "score": 0.62 }
}
```

`derived_aggregate` is explicitly named "derived" and is used only for reporting
tables. Nothing in the system makes a decision from it.

### 9.2 Verdict (triage output — deterministic)

```jsonc
{ "class": "semantic_conflict",           // clean | geometric | physical | semantic_conflict
  "detector": "iis",                       // stn_negative_cycle | predicate_conflict | iis | none
  "certificate": ["c31", "c34", "c12"],    // the minimal conflicting set / the cycle
  "affected_primitives": ["ball#2", "box#0"] }
```

### 9.3 Failure report (what the LLM receives)

Superset of the schema in the brief, with the certificate that makes it actionable:

```jsonc
{
  "failure_type": "semantic_conflict",
  "primitive": "push",
  "object": "box",
  "reason": "collision occurs before contact",
  "explanation": "PreContactRest(box, before=t=14) and MomentumTransfer(ball,box,at=t=11) cannot both hold: the plan gives box a push phase that starts 3 frames before the ball reaches it.",
  "certificate": {
    "kind": "iis",
    "constraints": [
      { "id": "c31", "constraint": "PreContactRest",  "from": "box#0"  },
      { "id": "c34", "constraint": "MomentumTransfer","from": "ball#2" }
    ]
  },
  "evidence": { "worst_frame": 11, "severity": 0.88, "residual": 0.52 },
  "suggestion": "delay collision",
  "allowed_edits": ["retime", "set_field", "insert_node", "delete_node"],
  "scope": { "editable_nodes": ["ball#2", "box#0"], "frozen_nodes": ["ball#0", "ball#1"] },
  "attempt": 1, "max_attempts": 2
}
```

The `scope` field is what keeps replanning surgical: the LLM may only edit the
primitives implicated by the certificate. Everything else is frozen, so a repair
cannot silently rewrite a part of the plan that was already verified.

### 9.4 Graph edit (what the LLM returns)

```jsonc
{ "edits": [
    { "op": "retime",     "node": "box#0", "field": "start", "value": "after:ball#2.contact" },
    { "op": "set_field",  "node": "ball#2", "field": "velocity_profile", "value": "decelerate" }
  ],
  "rationale": "the box may only begin moving once the ball has reached it" }
```

Applied by `motion_graph.apply_edits`, re-typechecked, re-scheduled, re-compiled.
An edit that fails well-formedness is rejected without ever reaching physics.

---

## 10. Implementation plan

### 10.1 Milestones (each independently testable and independently reviewable)

| M | Modules | Deliverable | Exit test |
|---|---|---|---|
| **P0** | `types`, `contracts`, `units`, `config` | schemas + world frame | round-trip world↔pixel to 1e-9; every model serialises |
| **P1** | `scene_graph`, `bbox_projection` | polygons, mass, inertia, camera | polygon areas match `_bbox.txt` extents; inertia of a drawn disc ≈ ½mr² within 5% |
| **P2** | `motion_graph` (IR + STN) | schedule + temporal certificates | a hand-built contradictory graph yields the expected negative cycle |
| **P3** | `motion_planner` | LLM → typed graph, K-sample + verify | offline mock run reproduces a committed graph byte-for-byte |
| **P4** | `constraint_compiler`, `constraint_graph` | the rule table | `compile()` is byte-identical across 100 runs; every primitive has a rule |
| **P5** | `physics_dynamics` | KKT + impulses | free fall matches `½ĝt²`; pendulum conserves energy < 1%; rolling disc satisfies `v = ωr` |
| **P6** | `state_initializer`, `interaction_graph`, `state_rollout` | forward model | a ball released on a ramp reaches the box; no optimizer imported (asserted) |
| **P7** | `constraint_verifier` | violation report | rejects `tests/fixtures/physic_traj_legacy.txt` with the *named* constraints it breaks |
| **P8** | `constraint_optimizer` | AL + MPPI + restoration | idempotent on a feasible trajectory; monotone decrease of total severity |
| **P9** | `adaptive_replanner` | triage + IIS + patch | a planted semantic conflict is classified `semantic`, not `physical` |
| **P10** | `renderer`, `pipeline`, sweep | 9 scenes end to end, REPORT.md | all 9 accepted; PG-MPO ≥ MPG on every constraint class |

Nothing is merged without its unit tests, type annotations, and docstrings.

### 10.2 Backward compatibility

- `<sketch>_traj.txt` format, `mpg.io.write_traj`, and the 20-frame/256×256 contract
  are unchanged. `tests/test_end_to_end_physic.py`'s contract assertions must pass
  against PG-MPO output.
- CLI: `python -m pgmpo.runner --sketch physic --caption "..."`, same flags
  (`--use_mock`, `--stop_after`, `--seed`, `--k`, `--no_write`).
- `mpg/` keeps working and keeps its 83 tests green throughout.
- **One behavioural change to flag now:** with orientation in the state, the AABB of
  a rotated object is not constant, so `w,h` may vary across frames. This would break
  `test_boxes_keep_their_measured_size`. Default is therefore
  `projection.oriented_bbox = False` (project the unrotated footprint, preserving
  today's behaviour); setting it `True` opts into rotation-aware boxes. Your call
  which becomes the default for the paper — I'd keep `False` for the OmniScribble
  path and report `True` in an ablation.

### 10.3 Reproducibility

Determinism holds everywhere except the LLM call, which is cached by content hash
in `mock-response/`. A run manifest records: git SHA, config hash, seeds, LLM model
and cache keys, `ĝ₀` and its confidence, per-iteration verdicts, and every
intermediate contract. `--use_mock` reproduces any committed run offline with no
network and no key.

### 10.4 Architecture tests (they encode the design rules)

`tests/test_architecture.py` asserts: the import DAG matches §2; `physics_dynamics`
imports no `torch` and no L1+ module; only `motion_planner` and `adaptive_replanner`
reference an LLM client; no `_px` field is read outside L5; no source file matches
`== ["']ball|== ["']bird|switch.*category`; `constraint_compiler.compile` is
byte-stable across repeated invocation.

### 10.5 Evaluation the design makes possible

Per-constraint-class violation rates across the 9 scenes, for: (a) the legacy
Gemini-writes-boxes baseline, (b) `mpg/` pixel-space MPPI, (c) PG-MPO, plus
ablations that are one-line config changes given this architecture — no constraint
compiler (heuristic penalties), no feedback loop (verify once at the end), no
replanning (optimization only), no state space (optimize pixels). Each ablation
disables exactly one contribution claimed in §1, which is what makes the ablation
table an argument rather than a listing.

---

## 11. Resolved decisions

The five open questions were resolved before implementation (session of
2026-07-23/24). The build follows these settings.

1. **Package name and location** — `pgmpo/` as a sibling of `mpg/`. `mpg/` is
   kept working as the paper's pixel-space MPPI baseline (83 tests green).
2. **Oriented bounding boxes** — default `oriented_bbox = False`. The drawn
   footprint is rigidly translated, so per-object `w,h` stay constant and the
   OmniScribble contract is untouched. `True` is exposed as a one-line ablation
   (`--oriented_bbox`), reported but not the default.
3. **Rotation in the state** — included from P5. State is `ξ = (p, v, φ, ω) ∈ R⁶`;
   rolling is the constraint `v_t = ω r` and spin emerges from off-centre impacts.
   Because projection keeps boxes fixed-size (decision 2), the OmniScribble numbers
   are unaffected while the physics is real.
4. **Primitive vocabulary** — collapsed to **13** primitives
   (`pgmpo/types.py:PrimitiveType`), with a legacy-verb alias table
   (`PRIMITIVE_ALIASES`). `roll`/`slide` differ only by whether `NON_SLIDING` is
   compiled; `carry` is an attach edge. The distinction lives in the constraint
   graph, not the label.
5. **Concave objects** — **convex decomposition**, not hull-only. This became a
   new milestone **P1b**: α-shape outline → Douglas–Peucker simplification → ear
   clipping → Hertel–Mehlhorn merge (`pgmpo/geom.py`). Mass and inertia integrate
   the (possibly concave) outline exactly; contact runs over the convex parts
   (`geom.body_distance`). Across the nine scenes each body yields ≤ 7 parts and a
   drawn disc still integrates to `I = ½mr²` within 3%.

### 11.1 Refinements discovered during implementation

- **`physics_dynamics` is a strict leaf.** The design's `assemble_jacobian(cs, X)`
  would have required the dynamics to import the constraint graph, breaking the
  DAG. Resolved by keeping `physics_dynamics` on numpy arrays and `BodyState`
  only (KKT solve, impulse law, integration); Jacobian *assembly* from active
  constraints lives in `state_rollout`, which legitimately imports both. The
  per-constraint residual/Jacobian/projection stay in `constraint_graph`, keyed
  by kind.
- **Jacobian scattering.** `constraint_graph.jacobian` receives the coordinate
  `order` and scatters a constraint's body-local `[∂g/∂x, ∂g/∂y, ∂g/∂φ]` into the
  global `3n` row, so a residual's derivative is written once in body-local terms
  and still assembles into a multi-body system. Analytic Jacobians are registered
  for the holonomic kinds (support, segment, pivot, orbit, attach); for these the
  Jacobian is configuration-constant, so `J̇q̇ = 0` and no drift term is spuriously
  manufactured by finite-differencing a piecewise-linear support function.
- **Non-penetration is a persistent guard.** The `COLLIDE` rule gives
  `NO_PENETRATE` full-clip temporal support (only momentum/restitution are anchored
  to the event instant), so two bodies never overlap whichever frame they actually
  meet on — the impulse fires from the interaction graph, not from a scheduled frame.
- **Nonholonomic rolling** is enforced as a per-substep velocity projection onto
  `v_t = ω r` rather than as a KKT row, which is the standard index-2 handling.
  The projection is taken in the **mass metric** `diag(m, m, I)`, not the
  Euclidean one: this is what gives the textbook `a = g sinα /(1 + I/mr²)` (2/3
  for a disc). A Euclidean projection retains only `1/(1+r²)` of the tangential
  acceleration and leaves the ball crawling.

### 11.3 Rollout physics refinements (from visual review of `physic`)

Reviewing the rendered `physic` animation surfaced four dynamics issues in the
forward model, each with a principled fix and a regression test:

1. **Gravity witness on flat ground.** `g = 2d/(n² sinα)` divides by `sin α`, so a
   "slide" on near-level ground (`α ≈ 1°`) reported `ĝ ≈ 84` and poisoned the
   scene estimate. Only genuinely inclined surfaces (incline above
   `ground_incline_max_deg`) now witness gravity, and a push-/collision-driven
   phase — whose motion comes from an impact, not from falling — is excluded via
   its incoming causal edge.
2. **Support handoff / floor.** Support is compiled only for a primitive's named
   surface, so a ball rolling off its ramp had no ground beneath it and fell
   straight through. A geometric unilateral floor now catches any body over any
   ground-like surface, independent of the plan's windows.
3. **Grounded bodies must not hop.** A side impact gave a resting box an upward
   velocity it kept, because the plan's support window did not cover the impact
   frame. Ground contact is now **bilateral** for a body in sustained contact
   (`v_n = 0`, both directions), so a struck box slides along the ground; only a
   body whose active primitive legitimately leaves the surface (`AIRBORNE`) keeps
   unilateral contact.
4. **Gravity is persistent.** `GRAVITY_LOAD` gated on the active window let a box
   float after an out-of-window impact. Gravity now acts on every passive body
   (any body a rule ever loads) at every substep — it is a force, not a phase.

Friction is dispatched on constraint kind, not category: a body with an active
`NON_SLIDING` (rolling) constraint dissipates nothing, a body with `FRICTION_CONE`
(sliding) is braked by `mu·g·dt`. On `physic` the ball now rolls down, reaches the
box, and pushes it ~2 units along the ground with no vertical hop — verified both
in the rendered GIF and by five regression tests.

### 11.4 Rollout physics refinements (from visual review of all scenes)

Rendering the real objects for every scene surfaced a further class of issues.
The common thread: the forward model was correct for gravity-driven motion on a
slope but silent about *driven* motion, *flight*, *carriers*, and *pivots*.

1. **Initial velocity from boundary conditions.** The initializer seeded every
   moving body with a token `motion_threshold` and hoped the dynamics would take
   over — true on a ramp, false on flat ground. It now *inverts the plan's own
   boundary conditions* by velocity profile: a `constant` drive (a car, an
   aeroplane) is given the cruise speed that crosses its available runway within
   its window; a `ballistic` `fly`/`launch` is aimed at its look-ahead
   interaction target (a thrown ball at the wall it will bounce off) with the
   projectile term when gravity acts; an `accelerate` roll keeps the small seed
   gravity builds on. Without this the car in `physic3` and the aeroplane in
   `physic7` never moved and the throw in `physic4` fell at the thrower's feet.
2. **A wall is not a floor.** The geometric floor-catch skipped only surfaces
   whose normal pointed *down*; a near-vertical wall (normal `(-1, 0.04)`, a
   positive but tiny `n_y`) was mistaken for a ramp and "lifted" a projectile
   flying past it back onto its plane. It now requires the normal to face
   substantially upward (`n_y ≥ cos 80°`), so walls no longer catch fliers.
3. **Level flight.** A `fly` body is gravity-exempt (self-propelled), but the
   ATTACH reaction from a heavy carried load still dragged it down through the
   KKT. A flyer now holds its altitude *within its fly window*, modelling the
   lift that keeps it level; once its flight ends it is free to fall (a thrown
   ball descends after reaching the wall).
4. **Carry semantics.** `carry` now sets the link **offset** to the drawn
   separation (the carried body rides where it was drawn, not collapsed onto the
   carrier), holds from the *start* of the clip through the carry window (a
   carried-then-released body rides from frame 0), and the ATTACH projection
   moves the *lighter* body onto the heavier one (an aeroplane is not dragged
   onto its bomb).
5. **Pivots, derived from geometry.** `swing` compiled a degenerate zero-radius
   pivot (centre defaulting to the body's own position) that destabilised the
   KKT. The pivot is now read from the scene: the overhead anchor a **pendulum**
   hangs from (Newton's cradle balls swing on their frame's top bar) or the
   fulcrum a **lever** pivots on. A pendulum gets a real circle constraint and a
   swing kick capped at ~50° amplitude so it does not whirl over the top. A lever
   (near-zero radius on a large plank — numerically stiff, and un-tippable by a
   point mass) is instead held as an **anchor-only** pivot: kept out of the KKT,
   pinned by projection, and treated as immovable in collisions so a struck
   seesaw stays put and the striker rebounds. Static scenery (a body `AT_REST`
   for the whole clip — a wall, a standing figure) is likewise immovable in
   collisions. An implicit ground at the lowest surface level catches any body
   the drawn scene left unsupported, so nothing accelerates off-screen.

After these fixes seven of nine scenes are physically faithful to their captions
(`physic`, `physic2`, `physic3`, `physic4`, `physic5`, `physic7`, `physic9`);
`physic6` (a seesaw whose objects rest *on the movable plank*) and `newton` (the
cradle's through-body momentum transfer) remain honest limitations — they need
object-on-object support and true rigid-body rotation, both beyond the point-mass
core — but no longer explode: the seesaw is stable and the pendulums swing.

### 11.5 Round-two refinements (from a second visual review)

A close second review found five more errors, each fixed by dispatching on
*measured geometry* (`SceneObject.elongation`, `[0,1]`, 0 round → 1 elongated),
never on a category. The threshold `round_elongation_max = 0.5` separates round
bodies (roll, are knocked) from elongated ones (translate, are scenery).

1. **A vehicle translates level, it does not tumble.** `roll` emitted a
   `NON_SLIDING` (`v_t = ω r`) row for every body; on an elongated car that
   spun the whole body and the support projection lifted its centre (orientation
   ran 0→134°, `y` climbed ~0.6). `NON_SLIDING` and the initial spin are now
   emitted only for a *round* body; an elongated one keeps its orientation fixed
   (a "no-tumble" set) and slides level. A driven (`constant`-profile) body also
   holds its cruise velocity so a slight adverse incline cannot stall or reverse
   it — the engine, modelled minimally.
2. **A carried body that is later released drops mid-flight.** The STN schedules
   the carry-then-fall release at the very end, leaving the fall one frame. The
   attachment now lets go at `carry_release_frac` (~45%) of the clip when a fall
   follows the carry, so a bomb rides the aeroplane then descends toward the car;
   a body carried to the end (a ball on a skateboard) still rides throughout.
3. **Resting objects are knocked; only wall-like scenery is immovable.** The
   collision anchor now also requires the static body to be *elongated*, so the
   two resting balls in `physic5` receive momentum while a wall stays put.
4. **A lever is a frozen obstacle, and the impulse acts linearly.** An
   anchor-only lever fought its own support projection and drifted; it is now
   pinned in full (a frozen pose), so falling objects land on the plank instead
   of where it used to be. And the impulse contact point — which a deep overlap
   placed ~1.6 units to the side of a small body, dumping the impulse into spin —
   is snapped to the smaller body's surface along the normal, so the hit stops
   the body rather than spinning it.
5. **An implicit-ground / off-screen catch** keeps any unsupported body on frame.

Care items surfaced too: an external tool augments the `_semantic.txt` files with
a `surface` object entry. Stage 1 fitted surfaces from *unclaimed* strokes only,
so a semantic map that names the ground left the scene with no surfaces at all —
nothing rested on anything, `geometry_plan` gave every object `FALL`, and the whole
drawing free-fell as a block. This is now resolved by declaration rather than by
hiding the entry: `<sketch>_static.txt` names the immovable scenery, its strokes
feed surface fitting alongside the unclaimed ones, and it is pinned out of the
dynamics. Nothing branches on a name — the file is an input. See
"Static scenery" below. The render path
(`animate.py`) is read-only and the renderer script now backs up and restores the
semantic as insurance. `physic8` (a rope-and-pulley system) renders best-effort:
string tension is outside the constraint vocabulary, so the weight falls but the
blocks do not track it — an honest limitation, like the seesaw's tip and the
cradle's momentum chain.

### 11.2 Milestone status

**All milestones P0–P10 complete and green (~600 tests).** The full pipeline
runs end to end: scene graph + convex decomposition → LLM Executable Motion Graph
→ STN schedule → constraint compiler → forward model → **verify → triage →
optimize / project / replan** → projection to the external `_traj.txt` contract.

- **P7 verifier** emits a structured per-constraint `ViolationReport` (no primary
  scalar); its residuals come from `constraint_graph`, the same function the
  dynamics enforce, so verification and optimization cannot disagree.
- **P8 optimizer** minimises an augmented Lagrangian over the compiled
  constraints by projection + MPPI on the control parameters `θ`; the multiplier
  update from the report is the feedback loop, and monotone lexicographic
  acceptance guarantees it never regresses. On `physic` it cuts total severity
  2.22 → 1.88 with zero hard failures. An 11× rollout speedup (broad-phase
  contact cutoff + vectorised distance + constant-Jacobian shortcut) makes MPPI
  affordable.
- **P9 replanner** triages deterministically: STN negative cycle / predicate
  conflict / failing semantic constraint → LLM patch; projectable geometry →
  projection; else → optimizer. Only a semantic conflict reaches the LLM, as a
  scoped `FailureReport`; patches are re-type-checked and accepted only if they
  improve the report.
- **P10 sweep** (`scripts/pgmpo_sweep.py`, `docs/PGMPO-REPORT.md`): all 9 scenes
  run end to end and satisfy the OmniScribble contract; 6/9 have zero hard
  failures from the forward model alone. The 3 with hard failures (carry, seesaw
  pivot, Newton's cradle) are the swing/pivot/carry-heavy scenes — reported per
  constraint class, which is the paper's evaluation artifact. `renderer.py`
  produces the constraint-violation overlay, the explainability figure.
