"""Stage-boundary contracts for PG-MPO.

Every arrow in the pipeline diagram is one of these models. They are pure data:
serialisable, validated, and free of behaviour, so that any stage can be
replayed from a JSON file without running the stages before it. That property
is what makes the ablation study mechanical (design section 10.5).

Spatial fields are in **world units** unless the name ends in ``_px``. Only
:mod:`pgmpo.scene_graph` (which lifts) and :mod:`pgmpo.bbox_projection` (which
projects) are permitted to read a ``_px`` field.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .types import (
    ContactMode,
    ConstraintKind,
    ConstraintLayer,
    DetectorKind,
    EdgeKind,
    EditOp,
    Hardness,
    InteractionEdgeType,
    InteractionKind,
    Predicate,
    PrimitiveType,
    Relation,
    Status,
    SurfaceKind,
    VelocityProfile,
    VerdictClass,
)
from .units import Camera, GravityEstimate

Vec2 = Annotated[list[float], Field(min_length=2, max_length=2)]
PixelBox = Annotated[list[float], Field(min_length=4, max_length=4)]
MotionPlan = dict[str, list[list[float]]]
"""The external contract: ``{object_name: [[x, y, w, h], ...]}``, pixels."""


class _Model(BaseModel):
    """Base: unknown fields are an error, assignment is validated."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ==========================================================================
# Layer 0 — scene
# ==========================================================================


class BodyProperties(_Model):
    """Physical properties, computed as integrals of the drawn geometry.

    Nothing here is looked up from a category table. ``mass`` and ``inertia``
    are the area and polar second moment of :attr:`polygon` times a uniform
    areal density, which is why a drawn disc and a drawn crate get correct and
    *different* inertias without a single conditional on what they depict. Both
    integrals are exact for any simple polygon, so a concave body needs no
    special treatment.
    """

    polygon: list[Vec2]
    """Outline in the **body frame**, centred on the centroid, CCW. May be
    concave: it is the shape that was drawn, not its convex hull."""

    parts: list[list[Vec2]] = Field(default_factory=list)
    """Convex decomposition of :attr:`polygon`, same frame, each CCW.

    Contact queries run over these (``geom.body_distance``), so a concave body
    contacts along its actual boundary rather than across its hull. Defaults to
    the outline itself, which is correct whenever the outline is convex."""

    mass: float = Field(gt=0.0)
    inertia: float = Field(ge=0.0)
    """Moment of inertia about the centroid."""

    area: float = Field(gt=0.0)
    radius: float = Field(gt=0.0)
    """Circumradius of the polygon; the scale used for tolerances."""

    def poly_array(self) -> np.ndarray:
        """The body-frame outline as an ``(n, 2)`` array."""
        return np.asarray(self.polygon, dtype=np.float64)

    def parts_arrays(self) -> list[np.ndarray]:
        """The body-frame convex parts, falling back to the outline."""
        if not self.parts:
            return [self.poly_array()]
        return [np.asarray(q, dtype=np.float64) for q in self.parts]


class SceneObject(_Model):
    """One movable object, lifted into world coordinates.

    Deliberately carries no temporal and no dynamic field: Stage 1 performs no
    temporal reasoning and no physics (design section, Stage 1).
    """

    name: str
    position: Vec2
    """Centroid in world coordinates."""

    orientation: float = 0.0
    """Angle relative to the drawn pose. Zero by construction at Stage 1: the
    body frame *is* the pose the object was drawn in, so no spurious rotation is
    introduced by the lift. Rotation accumulates only through the dynamics."""

    body: BodyProperties
    stroke_ids: list[int] = Field(default_factory=list)
    depth_rank: int = 0
    elongation: float = 0.0
    bbox_px: PixelBox = Field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    """As drawn. Retained for the projection round-trip and for reporting only."""

    source: Literal["semantic", "connected_components", "detector"] = "semantic"


class Surface(_Model):
    """An immovable support surface: ground, ramp or wall.

    Surfaces are vertices of the interaction graph with infinite mass, so
    object-surface and object-object contact are the same code path.
    """

    id: str
    p0: Vec2
    p1: Vec2
    normal: Vec2
    """Unit normal pointing away from the supported side."""

    downhill: Vec2
    """Unit tangent pointing down-slope."""

    length: float = Field(gt=0.0)
    incline: float = 0.0
    """Angle to the horizontal in radians, in ``[0, pi/2]``."""

    kind: SurfaceKind = SurfaceKind.UNKNOWN
    stroke_ids: list[int] = Field(default_factory=list)

    def endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.p0, dtype=np.float64),
            np.asarray(self.p1, dtype=np.float64),
        )


class SupportRelation(_Model):
    """Geometric evidence that an object rests on, or hovers above, a surface."""

    object: str
    surface: str
    resting: bool
    gap: float
    """Signed clearance in world units; negative means interpenetration as drawn."""

    evidence: Literal["geometry"] = "geometry"


class InteractionCandidate(_Model):
    """A pair that *could* interact, by geometry alone.

    Carries no likelihood and no verb: deciding what happens is Stage 2's job.
    """

    a: str
    b: str
    gap: float
    approach_axis: Vec2
    shares_support: str | None = None


class DepthEdge(_Model):
    """``front`` occludes ``behind``. A partial order, with its evidence."""

    front: str
    behind: str
    evidence: Literal["overlap", "support", "size"] = "overlap"


class SceneGraph(_Model):
    """Stage 1 output. World coordinates, no time, no physics."""

    sketch: str
    camera: Camera
    objects: dict[str, SceneObject] = Field(default_factory=dict)
    surfaces: list[Surface] = Field(default_factory=list)
    supports: list[SupportRelation] = Field(default_factory=list)
    interactions: list[InteractionCandidate] = Field(default_factory=list)
    depth: list[DepthEdge] = Field(default_factory=list)
    caption: str = ""
    provenance: dict[str, str] = Field(default_factory=dict)

    def surface(self, sid: str) -> Surface | None:
        """Look up a surface by id."""
        return next((s for s in self.surfaces if s.id == sid), None)

    def support_of(self, name: str) -> Surface | None:
        """The surface an object rests on, or ``None`` if it is unsupported."""
        rel = next(
            (r for r in self.supports if r.object == name and r.resting), None
        )
        return self.surface(rel.surface) if rel else None


# ==========================================================================
# Layer 1 — executable motion graph
# ==========================================================================


class MotionNode(_Model):
    """One motion primitive: a node of the Executable Motion Graph.

    The preconditions and postconditions are what make the graph *executable*:
    they are predicates over :class:`WorldState`, evaluable by
    ``pgmpo.motion_graph``, and they become the guards of the hybrid automaton
    that :mod:`pgmpo.state_rollout` integrates.
    """

    id: str
    """``"<object>#<index>"``. Stable across edits, used by every provenance link."""

    object: str
    index: int
    primitive: PrimitiveType
    target: str | None = None
    interaction: InteractionKind = InteractionKind.NONE
    velocity_profile: VelocityProfile = VelocityProfile.BALLISTIC
    precondition: list[Predicate] = Field(default_factory=list)
    postcondition: list[Predicate] = Field(default_factory=list)
    relative_duration: float = Field(default=1.0, gt=0.0)
    priority: int = Field(default=2, ge=1, le=3)
    rationale: str = ""

    @staticmethod
    def make_id(obj: str, index: int) -> str:
        return f"{obj}#{index}"


class MotionEdge(_Model):
    """A typed relation between two primitives.

    ``min_delay``/``max_delay`` are frame counts and become difference
    constraints in the Simple Temporal Network solved by
    ``pgmpo.motion_graph.solve_stn``.
    """

    id: str
    kind: EdgeKind
    src: str
    dst: str
    min_delay: float = 0.0
    max_delay: float | None = None
    relation: Literal[
        "follows", "triggers", "enables", "blocks", "transfers_momentum", "attaches"
    ] = "follows"


class MotionGraph(_Model):
    """Stage 2 output: the IR. Semantics only, never a coordinate."""

    sketch: str = ""
    caption: str = ""
    nodes: list[MotionNode] = Field(default_factory=list)
    edges: list[MotionEdge] = Field(default_factory=list)
    sample_id: int = 0
    temperature: float = 0.0
    seed: int | None = None
    model: str = ""
    notes: str = ""

    def node(self, node_id: str) -> MotionNode | None:
        return next((n for n in self.nodes if n.id == node_id), None)

    def nodes_of(self, obj: str) -> list[MotionNode]:
        """Primitives of one object, in plan order."""
        return sorted((n for n in self.nodes if n.object == obj), key=lambda n: n.index)

    @property
    def objects(self) -> list[str]:
        seen: list[str] = []
        for n in self.nodes:
            if n.object not in seen:
                seen.append(n.object)
        return seen


class GraphError(_Model):
    """One reason a Motion Graph is ill-typed or self-contradictory.

    Produced by ``pgmpo.motion_graph.wellformed`` and ``predicate_conflicts``.
    A candidate carrying any of these is rejected *before* physics runs, so the
    LLM's output is validated rather than trusted, and no downstream stage ever
    has to defend itself against a malformed plan.
    """

    code: str
    """Stable machine-readable tag, e.g. ``missing_target``."""

    message: str
    node: str | None = None
    edge: str | None = None
    severity: Literal["error", "warning"] = "error"


class NodeWindow(_Model):
    """Frames assigned to one primitive, plus the slack the STN permits."""

    node: str
    t0: int
    t1: int
    t_lo: float
    """Earliest feasible start, from the STN."""

    t_hi: float
    """Latest feasible start, from the STN."""

    min_frames: int = 1


class ScheduledEvent(_Model):
    """A named instant, with the feasible interval the STN allows it."""

    id: str
    node: str
    kind: InteractionEdgeType
    objects: list[str] = Field(default_factory=list)
    t_nominal: float
    t_lo: float
    t_hi: float


class Schedule(_Model):
    """Stage 2b output: the solved Simple Temporal Network."""

    sketch: str = ""
    num_frames: int = 20
    windows: list[NodeWindow] = Field(default_factory=list)
    events: list[ScheduledEvent] = Field(default_factory=list)
    gravity: GravityEstimate | None = None

    def window(self, node_id: str) -> NodeWindow | None:
        return next((w for w in self.windows if w.node == node_id), None)

    def event(self, node_id: str) -> ScheduledEvent | None:
        return next((e for e in self.events if e.node == node_id), None)


class TemporalConflict(_Model):
    """Exact certificate that the schedule is unsatisfiable.

    Produced by Bellman-Ford as a negative cycle in the STN distance graph. No
    thresholds and no optimizer are involved, so a temporal contradiction is
    detected before any physics runs.
    """

    cycle: list[str] = Field(default_factory=list)
    """Edge ids forming the negative cycle."""

    nodes: list[str] = Field(default_factory=list)
    weight: float = 0.0
    explanation: str = ""


class VerifierScore(_Model):
    """One verifier's opinion of one candidate graph.

    The bank is deliberately made of small independent judges rather than one
    scorer: a candidate that is well-typed but physically silly and one that is
    plausible but ill-typed fail for different, nameable reasons.
    """

    name: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = 1.0
    findings: list[str] = Field(default_factory=list)


class PlanCandidate(_Model):
    """A sampled Motion Graph together with why it was or was not chosen."""

    sample_id: int
    temperature: float = 0.0
    seed: int | None = None
    score: float = 0.0
    scores: list[VerifierScore] = Field(default_factory=list)
    errors: list[GraphError] = Field(default_factory=list)
    admissible: bool = True
    """False when the graph is ill-typed, temporally contradictory, or both.

    Inadmissible candidates are never selected regardless of their score: a
    graph that cannot be executed is not a worse plan, it is not a plan."""


class PlanReport(_Model):
    """Stage 2 provenance: what was sampled, how it scored, and what won."""

    sketch: str = ""
    source: Literal["llm", "geometry", "supplied"] = "llm"
    chosen: int = 0
    agreement: float = 0.0
    """Fraction of structure the candidates agreed on; a self-consistency proxy."""

    candidates: list[PlanCandidate] = Field(default_factory=list)
    notes: str = ""


class GraphEdit(_Model):
    """One replanning operation. Anything not in :class:`~pgmpo.types.EditOp` is rejected."""

    op: EditOp
    node: str | None = None
    edge: str | None = None
    field: str | None = None
    value: str | float | int | None = None
    payload: dict = Field(default_factory=dict)


class EditBatch(_Model):
    """What the LLM returns during adaptive replanning."""

    edits: list[GraphEdit] = Field(default_factory=list)
    rationale: str = ""


# ==========================================================================
# Layer 2 — constraints
# ==========================================================================


class Provenance(_Model):
    """Which primitive and which compiler rule produced a constraint.

    Every constraint is traceable to a semantic decision, which is what lets a
    failure report name the primitive the user should think about rather than a
    number the user cannot interpret.
    """

    node: str | None = None
    primitive: PrimitiveType | None = None
    rule: str = ""
    layer: ConstraintLayer = ConstraintLayer.KINEMATIC


class TemporalSupport(_Model):
    """Frames over which a constraint is asserted.

    Either a window (``t0..t1`` inclusive) or a single event instant, which may
    be sub-frame because events are located by bisection.
    """

    t0: int = 0
    t1: int = 0
    at_event: str | None = None
    instant: float | None = None

    def frames(self, num_frames: int) -> list[int]:
        """Frame indices this constraint applies to, clipped to the clip."""
        if self.instant is not None:
            t = int(round(self.instant))
            return [max(0, min(num_frames - 1, t))]
        lo = max(0, min(num_frames - 1, self.t0))
        hi = max(0, min(num_frames - 1, self.t1))
        return list(range(lo, hi + 1))


class Constraint(_Model):
    """One compiled physical constraint.

    The residual convention is uniform: for :attr:`Relation.EQ` the constraint
    holds when ``g == 0``; for :attr:`Relation.GEQ` when ``g >= 0``. The same
    ``g`` is used by the dynamics to enforce, by the verifier to judge, and by
    the optimizer to penalise — so those three can no longer disagree, which is
    the structural fix for the disconnected-validation criticism.
    """

    id: str
    kind: ConstraintKind
    scope: list[str] = Field(default_factory=list)
    """Objects this constraint acts on, in a kind-specific order."""

    reference: str | None = None
    """Surface id or second object, when the kind needs one."""

    support: TemporalSupport = Field(default_factory=TemporalSupport)
    relation: Relation = Relation.EQ
    hardness: Hardness = Hardness.SOFT
    weight: float = 1.0
    tolerance: float = Field(default=0.05, gt=0.0)
    """World-unit scale at which a residual counts as a full violation."""

    params: dict[str, float | list[float] | str] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)
    projectable: bool = False
    """True when a closed-form projection onto this constraint's set exists."""


# ==========================================================================
# Layer 3 — physical state
# ==========================================================================


class ContactRecord(_Model):
    """One realised contact on an object at one instant."""

    other: str
    normal: Vec2
    distance: float
    impulsive: bool = False
    normal_force: float = 0.0
    tangent_force: float = 0.0


class BodyState(_Model):
    """The physical state of one object at one instant, in world coordinates.

    The continuous part is ``(position, velocity, orientation,
    angular_velocity)`` in ``SE(2)``. Acceleration is deliberately **not** part
    of the state: it is a consequence of forces and constraints, and admitting
    it as a free variable would allow states that no force can produce. It is
    recorded because it is useful to look at.
    """

    object: str
    position: Vec2
    velocity: Vec2 = Field(default_factory=lambda: [0.0, 0.0])
    orientation: float = 0.0
    angular_velocity: float = 0.0

    mode: ContactMode = ContactMode.FREE
    support_ref: str | None = None
    contacts: list[ContactRecord] = Field(default_factory=list)

    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    """How much of this motion the dynamics produced, versus projection imposed."""

    acceleration: Vec2 = Field(default_factory=lambda: [0.0, 0.0])
    angular_acceleration: float = 0.0

    def q(self) -> np.ndarray:
        """Generalised coordinates ``(x, y, phi)``."""
        return np.array(
            [self.position[0], self.position[1], self.orientation], dtype=np.float64
        )

    def qdot(self) -> np.ndarray:
        """Generalised velocities ``(vx, vy, omega)``."""
        return np.array(
            [self.velocity[0], self.velocity[1], self.angular_velocity],
            dtype=np.float64,
        )


class PhysicsEvent(_Model):
    """A guard crossing located inside a substep by bisection."""

    id: str
    kind: InteractionEdgeType
    objects: list[str] = Field(default_factory=list)
    time: float
    """Sub-frame time, in frames."""

    normal: Vec2 = Field(default_factory=lambda: [0.0, 0.0])
    impulse: float = 0.0
    restitution: float = 0.0
    friction: float = 0.0


class WorldState(_Model):
    """The complete physical state of the scene at one instant."""

    time: float = 0.0
    bodies: dict[str, BodyState] = Field(default_factory=dict)
    gravity: float = 0.0
    """Dimensionless ``g_hat`` in force at this instant."""


class StateTrajectory(_Model):
    """Stage 5 output. World coordinates throughout; not a pixel in sight."""

    sketch: str = ""
    num_frames: int = 20
    substeps: int = 8
    frames: list[WorldState] = Field(default_factory=list)
    events: list[PhysicsEvent] = Field(default_factory=list)
    stage: Literal["init", "rolled", "projected", "optimized"] = "rolled"
    meta: dict[str, float] = Field(default_factory=dict)

    @property
    def objects(self) -> list[str]:
        return list(self.frames[0].bodies) if self.frames else []

    def positions(self, name: str) -> np.ndarray:
        """``(T, 2)`` world positions of one object across the clip."""
        return np.array(
            [f.bodies[name].position for f in self.frames if name in f.bodies],
            dtype=np.float64,
        )

    def body(self, name: str, t: int) -> BodyState | None:
        if 0 <= t < len(self.frames):
            return self.frames[t].bodies.get(name)
        return None


class StepTrace(_Model):
    """Diagnostics from one integration substep, for explainability."""

    time: float = 0.0
    active: list[str] = Field(default_factory=list)
    """Constraint ids in the active set."""

    multipliers: dict[str, float] = Field(default_factory=dict)
    projection_dv: dict[str, float] = Field(default_factory=dict)
    """Velocity change imposed by projection, per object. Reduces confidence."""


class RolloutResult(_Model):
    """What :func:`pgmpo.state_rollout.rollout` returns."""

    trajectory: StateTrajectory
    interactions: "InteractionGraphSeries"
    traces: list[StepTrace] = Field(default_factory=list)
    ok: bool = True
    error: str = ""


# ==========================================================================
# Layer 3b — interaction graph
# ==========================================================================


class InteractionEdge(_Model):
    """A typed coupling between two vertices at one instant."""

    id: str
    type: InteractionEdgeType
    a: str
    b: str
    """Object name or surface id; surfaces are infinite-mass vertices."""

    normal: Vec2 = Field(default_factory=lambda: [0.0, 0.0])
    distance: float = 0.0
    impulse: float = 0.0
    momentum: float = 0.0


class InteractionGraph(_Model):
    """``G_t``: the coupling structure of the scene at one frame.

    Connected components of this graph are the blocks of the constrained
    dynamics. Objects in different components are integrated independently —
    which is what "each object evolves independently unless connected by an
    interaction" means, expressed as block-diagonality rather than as a special
    case in the code.
    """

    time: float = 0.0
    vertices: list[str] = Field(default_factory=list)
    edges: list[InteractionEdge] = Field(default_factory=list)

    def neighbours(self, v: str) -> list[str]:
        out: list[str] = []
        for e in self.edges:
            if e.a == v:
                out.append(e.b)
            elif e.b == v:
                out.append(e.a)
        return out


class InteractionGraphSeries(_Model):
    """``G_t`` over the clip, either planned or realised."""

    origin: Literal["planned", "realized"] = "realized"
    graphs: list[InteractionGraph] = Field(default_factory=list)

    def at(self, t: int) -> InteractionGraph:
        if 0 <= t < len(self.graphs):
            return self.graphs[t]
        return InteractionGraph(time=float(t))

    def first_frame_with(self, edge_type: InteractionEdgeType, a: str, b: str) -> int | None:
        """Frame at which an edge of this type between ``a`` and ``b`` first appears."""
        pair = {a, b}
        for t, g in enumerate(self.graphs):
            if any(e.type is edge_type and {e.a, e.b} == pair for e in g.edges):
                return t
        return None


class EdgeDiscrepancy(_Model):
    """A difference between the planned and the realised interaction graph."""

    type: Literal["edge_missing", "edge_spurious", "edge_late", "edge_wrong_type"]
    edge: str
    a: str
    b: str
    planned_frame: int | None = None
    realized_frame: int | None = None
    delta: int = 0


# ==========================================================================
# Layer 4 — verification
# ==========================================================================


class ConstraintViolation(_Model):
    """One constraint's verdict over its temporal support.

    Emitted per constraint, not per metric, and never collapsed into a score by
    this layer. The optimizer consumes :attr:`severity` directly as its
    augmented-Lagrangian residual.
    """

    constraint_id: str
    constraint: ConstraintKind
    status: Status
    scope: list[str] = Field(default_factory=list)
    reference: str | None = None
    frames: list[int] = Field(default_factory=list)
    worst_frame: int = 0
    severity: float = 0.0
    """``psi(residual / tolerance)`` in ``[0, 1]``. The optimizer's input."""

    residual: float = 0.0
    """Aggregated residual in world units."""

    residual_px_equivalent: float = 0.0
    """For humans only. Never read by any optimizer."""

    hardness: Hardness = Hardness.SOFT
    projectable: bool = False
    provenance: Provenance = Field(default_factory=Provenance)


class ViolationReport(_Model):
    """Stage 6 output. Machine-readable, structured, and *not* a score."""

    sketch: str = ""
    iteration: int = 0
    violations: list[ConstraintViolation] = Field(default_factory=list)
    interaction_discrepancies: list[EdgeDiscrepancy] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)
    derived_aggregate: dict[str, float] = Field(default_factory=dict)
    """Reporting only. Explicitly named 'derived' so no decision depends on it."""

    def failing(self) -> list[ConstraintViolation]:
        return [v for v in self.violations if v.status is Status.FAIL]

    def hard_failures(self) -> list[ConstraintViolation]:
        return [v for v in self.failing() if v.hardness is Hardness.HARD]

    def total_severity(self) -> float:
        return float(sum(v.severity for v in self.violations))

    def key(self) -> tuple[int, float]:
        """Lexicographic acceptance key: fewer hard failures first, then severity."""
        return (len(self.hard_failures()), self.total_severity())


# ==========================================================================
# Layer 5 — replanning
# ==========================================================================


class Verdict(_Model):
    """Deterministic triage outcome (design section 9.2)."""

    verdict: VerdictClass
    detector: DetectorKind = DetectorKind.NONE
    certificate: list[str] = Field(default_factory=list)
    """Constraint ids (IIS) or edge ids (negative cycle) that cannot co-hold."""

    affected_primitives: list[str] = Field(default_factory=list)
    explanation: str = ""


class CertificateBlock(_Model):
    """The machine-readable core of a failure report."""

    kind: DetectorKind
    constraints: list[dict[str, str]] = Field(default_factory=list)


class FailureReport(_Model):
    """What the LLM receives when, and only when, semantics are contradictory.

    :attr:`scope` is what keeps replanning surgical: only the primitives
    implicated by the certificate may be edited, so a repair cannot silently
    rewrite a part of the plan that already verified.
    """

    failure_type: VerdictClass
    primitive: PrimitiveType | None = None
    node: str | None = None
    object: str | None = None
    reason: str = ""
    explanation: str = ""
    certificate: CertificateBlock
    evidence: dict[str, float] = Field(default_factory=dict)
    suggestion: str = ""
    allowed_edits: list[EditOp] = Field(default_factory=list)
    scope: dict[str, list[str]] = Field(default_factory=dict)
    attempt: int = 1
    max_attempts: int = 2


# ==========================================================================
# Layer 6 — optimization parameters
# ==========================================================================


class ParameterSpec(_Model):
    """One block of the control-parameter vector the compiler exposes.

    The optimizer searches these, never the state and never a pixel. Any value
    inside the bounds yields a dynamically consistent trajectory, because the
    rollout integrates real dynamics — which is exactly the property the
    pixel-space formulation lacks.
    """

    name: str
    group: Literal["impulse", "profile", "contact", "timing", "scene"]
    node: str | None = None
    size: int = Field(gt=0)
    lower: list[float]
    upper: list[float]
    prior: list[float]
    sigma: list[float]
    """Sampling scale for MPPI, and the width of the Gaussian prior."""


class ParameterSchema(_Model):
    """The full search space, assembled by the constraint compiler."""

    specs: list[ParameterSpec] = Field(default_factory=list)

    @property
    def dim(self) -> int:
        return sum(s.size for s in self.specs)

    def offsets(self) -> dict[str, int]:
        """Start index of each block in the packed vector."""
        out: dict[str, int] = {}
        k = 0
        for s in self.specs:
            out[s.name] = k
            k += s.size
        return out

    def prior_vector(self) -> np.ndarray:
        return (
            np.concatenate([np.asarray(s.prior, dtype=np.float64) for s in self.specs])
            if self.specs
            else np.zeros(0)
        )

    def sigma_vector(self) -> np.ndarray:
        return (
            np.concatenate([np.asarray(s.sigma, dtype=np.float64) for s in self.specs])
            if self.specs
            else np.zeros(0)
        )

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.specs:
            return np.zeros(0), np.zeros(0)
        lo = np.concatenate([np.asarray(s.lower, dtype=np.float64) for s in self.specs])
        hi = np.concatenate([np.asarray(s.upper, dtype=np.float64) for s in self.specs])
        return lo, hi

    def unpack(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        """Split a packed vector into named blocks."""
        theta = np.asarray(theta, dtype=np.float64).ravel()
        out: dict[str, np.ndarray] = {}
        k = 0
        for s in self.specs:
            out[s.name] = theta[k : k + s.size]
            k += s.size
        return out


class OptimizeResult(_Model):
    """Stage 7 output."""

    theta: list[float] = Field(default_factory=list)
    trajectory: StateTrajectory
    report: ViolationReport
    iterations: int = 0
    history: list[float] = Field(default_factory=list)
    multipliers: dict[str, float] = Field(default_factory=dict)
    penalties: dict[str, float] = Field(default_factory=dict)
    converged: bool = False


RolloutResult.model_rebuild()
