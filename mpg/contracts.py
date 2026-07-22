"""Stage-boundary contracts — the single source of truth for the pipeline.

Every stage consumes one contract and produces another. No stage reaches into a
previous stage's internals, so each is testable in isolation against a frozen
JSON fixture of its input.

**Why pydantic here when the rest of the lab uses dataclasses.** These models do
double duty as the JSON schemas handed to Gemini's ``response_schema``. Binding
the LLM to the same class the pipeline consumes removes an entire bug class: the
existing code scrapes JSON out of prose with regexes and hand-aliases keys
(``utils/llm.py::parse_traj_output``, ``_normalize_decomp_output``), which fails
silently and falls back to static boxes. Everywhere outside this file and the LLM
boundary, plain dataclasses remain the house style.

Units, stated once and enforced everywhere:

* ``PixelBox = [x, y, w, h]`` with **x, y = TOP-LEFT corner**, in 256x256 image
  space, y pointing down. This is the external contract (``utils.py::read_traj``
  recovers the centre by *adding* w/2) and is used for all file I/O.
* Internally, after Stage 4, position is the object **centre**
  ``c = (x + w/2, y + h/2)``, and size is carried as ``s = log(sqrt(w*h))`` and
  ``a = log(w/h)`` so w, h stay positive by construction and the optimizer has no
  way to express a negative box.
* Distances normalize by ``SceneScale.unit_px``. Angles are degrees;
  ``incline_deg`` is unsigned in [0, 90]. Time is a frame index with ``dt = 1``.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .types import (
    ConstraintKind,
    DynamicType,
    EventKind,
    ExpectedOutcome,
    MotionVerb,
    ObjectCategory,
    Severity,
    SurfaceKind,
    VerdictLevel,
)

CANVAS: tuple[float, float] = (256.0, 256.0)
NUM_FRAMES: int = 20

Vec2 = Annotated[list[float], Field(min_length=2, max_length=2)]
PixelBox = Annotated[list[float], Field(min_length=4, max_length=4)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- #
# Box helpers — the top-left/centre conversion lives in exactly one place.
# --------------------------------------------------------------------------- #
def box_centre(box: list[float]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def box_from_centre(cx: float, cy: float, w: float, h: float) -> list[float]:
    return [cx - w / 2.0, cy - h / 2.0, w, h]


def box_gap(a: list[float], b: list[float]) -> float:
    """Signed separation between two axis-aligned boxes, in pixels.

    Positive = a clear gap; zero or negative = overlapping, with the magnitude
    being the penetration depth along the least-penetrated axis.

    Defined once and shared by Stage 1 (interaction candidates), Stage 7 (contact
    cost and the causal projection) and Stage 8 (event re-detection). They must
    agree about what "touching" means, or the validator can contradict the
    optimizer about an event that did or did not happen.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(bx - (ax + aw), ax - (bx + bw))
    dy = max(by - (ay + ah), ay - (by + bh))
    if dx > 0.0 and dy > 0.0:
        return (dx * dx + dy * dy) ** 0.5
    return max(dx, dy)


# --------------------------------------------------------------------------- #
# Stage 1 — Scene Understanding
# --------------------------------------------------------------------------- #
class GeometricPrimitive(_Model):
    kind: Literal["segment", "circle", "polyline", "blob"]
    points: list[Vec2]
    radius: float | None = None
    incline_deg: float | None = None
    length_px: float = 0.0
    residual_px: float = 0.0
    stroke_ids: list[int] = Field(default_factory=list)


class SceneObject(_Model):
    name: str
    category: ObjectCategory = ObjectCategory.UNKNOWN
    bbox_px: PixelBox
    centroid_px: Vec2
    stroke_ids: list[int] = Field(default_factory=list)
    principal_axis_deg: float = 0.0
    elongation: float = 0.0
    area_px2: float = 0.0
    depth_rank: int = 0
    attributes: dict[str, str] = Field(default_factory=dict)
    detector_confidence: float | None = None
    source: Literal["detector", "svg_only", "llm", "manual"] = "svg_only"


class SupportSurface(_Model):
    id: str
    p0_px: Vec2
    p1_px: Vec2
    length_px: float
    incline_deg: float
    normal_px: Vec2
    downhill_px: Vec2
    kind: SurfaceKind = SurfaceKind.UNKNOWN
    stroke_ids: list[int] = Field(default_factory=list)
    is_object: str | None = None


class SceneRelation(_Model):
    type: Literal[
        "supports", "rests_on", "adjacent_to", "above", "below",
        "left_of", "right_of", "attached_to", "encloses", "aligned_with",
    ]
    src: str
    dst: str
    evidence: Literal["geometry", "detector", "llm"] = "geometry"
    score: float = 1.0
    params: dict[str, float] = Field(default_factory=dict)


class InteractionCandidate(_Model):
    a: str
    b: str
    gap_px: float
    approach_axis_px: Vec2
    shares_support: str | None = None
    score: float = 0.0


class SceneGraph(_Model):
    sketch: str
    canvas_px: Vec2 = Field(default_factory=lambda: list(CANVAS))
    objects: dict[str, SceneObject] = Field(default_factory=dict)
    surfaces: list[SupportSurface] = Field(default_factory=list)
    primitives: list[GeometricPrimitive] = Field(default_factory=list)
    relations: list[SceneRelation] = Field(default_factory=list)
    interactions: list[InteractionCandidate] = Field(default_factory=list)
    depth_order: list[str] = Field(default_factory=list)
    caption: str = ""
    per_object_text: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Stage 2 — Motion Program
#
# Note what is absent: there is no field anywhere in this section that can hold a
# coordinate or a frame number, except `relative_duration`, which is a unitless
# weight. The schema itself is the primary defence against the LLM reverting to
# emitting coordinates.
# --------------------------------------------------------------------------- #
class MotionPhase(_Model):
    index: int
    motion_type: MotionVerb
    dynamic_type: DynamicType
    target: str | None = None
    expected_outcome: ExpectedOutcome = ExpectedOutcome.NONE
    relative_duration: float = Field(default=1.0, gt=0.0)
    priority: int = Field(default=2, ge=1, le=3)
    required_constraints: list[ConstraintKind] = Field(default_factory=list)
    rationale: str = ""


class CausalLink(_Model):
    cause_object: str
    cause_phase: int
    effect_object: str
    effect_phase: int
    relation: Literal["triggers", "enables", "blocks", "transfers_momentum", "attaches"]


class ObjectProgram(_Model):
    object: str
    phases: list[MotionPhase] = Field(default_factory=list)


class MotionProgram(_Model):
    sketch: str = ""
    caption: str = ""
    programs: dict[str, ObjectProgram] = Field(default_factory=dict)
    causal_links: list[CausalLink] = Field(default_factory=list)
    sample_id: int = 0
    temperature: float = 0.0
    seed: int | None = None
    model: str = ""


# --------------------------------------------------------------------------- #
# Stage 3 — Verification
# --------------------------------------------------------------------------- #
class RepairOp(_Model):
    op: Literal[
        "insert_phase", "delete_phase", "reorder_phase",
        "set_field", "add_link", "drop_link",
    ]
    object: str
    phase_index: int | None = None
    payload: dict = Field(default_factory=dict)


class Finding(_Model):
    verifier: str
    level: VerdictLevel
    code: str
    message: str
    object: str | None = None
    phase_index: int | None = None
    suggested_repair: RepairOp | None = None


class VerifierScore(_Model):
    verifier: str
    score: float
    weight: float
    findings: list[Finding] = Field(default_factory=list)
    cost_ms: float = 0.0


class CandidateReport(_Model):
    sample_id: int
    program: MotionProgram
    scores: list[VerifierScore] = Field(default_factory=list)
    aggregate: float = 0.0
    repaired: bool = False
    repair_log: list[RepairOp] = Field(default_factory=list)


class VerificationReport(_Model):
    sketch: str
    k: int
    candidates: list[CandidateReport] = Field(default_factory=list)
    selected_sample_id: int = 0
    selection_margin: float = 0.0
    agreement: float = 1.0
    low_consensus: bool = False
    findings_summary: dict[str, int] = Field(default_factory=dict)

    @property
    def program(self) -> MotionProgram:
        for c in self.candidates:
            if c.sample_id == self.selected_sample_id:
                return c.program
        raise ValueError(f"selected sample {self.selected_sample_id} not in candidates")


# --------------------------------------------------------------------------- #
# Stage 4 — Temporal Calibration
# --------------------------------------------------------------------------- #
class SceneScale(_Model):
    """Normalization, not measurement.

    ``unit_px`` exists so weights and thresholds transfer between a sketch drawn
    small and one drawn large. ``gravity_px_per_frame2`` is *solved for* from the
    drop the program actually has to cover, never assumed — pixel space has no
    metric, so a hard-coded g would be meaningless.
    """

    unit_px: float
    basis: Literal["median_object_extent", "support_span", "canvas"] = "median_object_extent"
    gravity_px_per_frame2: float = 0.0
    confidence: float = 1.0


class PhaseWindow(_Model):
    object: str
    phase_index: int
    t_start: float
    t_end: float
    t0: int
    t1: int
    min_frames: int = 1
    fixed: bool = False


class EventAnchor(_Model):
    id: str
    kind: EventKind
    objects: list[str] = Field(default_factory=list)
    t_nominal: float = 0.0
    t_sigma: float = 1.5
    position_px: Vec2 | None = None
    position_sigma_px: float | None = None
    hardness: Literal["soft", "hard"] = "soft"
    source: Literal["geometry", "program", "llm", "detected"] = "program"


class Timeline(_Model):
    sketch: str
    num_frames: int = NUM_FRAMES
    scale: SceneScale
    windows: list[PhaseWindow] = Field(default_factory=list)
    anchors: list[EventAnchor] = Field(default_factory=list)
    dynamics_class: dict[str, DynamicType] = Field(default_factory=dict)
    breakpoints: dict[str, list[int]] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Stage 5 — Geometry Grounding
# --------------------------------------------------------------------------- #
class GeometryConstraint(_Model):
    id: str
    kind: ConstraintKind
    objects: list[str]
    window: tuple[int, int] | None = None
    hardness: Literal["soft", "hard"] = "soft"
    weight: float = 1.0
    params: dict[str, float | list[float] | str] = Field(default_factory=dict)
    provenance: Literal["surface", "program", "anchor", "universal"] = "universal"
    source_phase: str | None = None


class GeometryConstraints(_Model):
    sketch: str
    constraints: list[GeometryConstraint] = Field(default_factory=list)
    footprints_px: dict[str, Vec2] = Field(default_factory=dict)
    mass_proxy: dict[str, float] = Field(default_factory=dict)

    def for_object(self, name: str) -> list[GeometryConstraint]:
        return [c for c in self.constraints if name in c.objects]


# --------------------------------------------------------------------------- #
# Stages 6/7 — Trajectory
# --------------------------------------------------------------------------- #
class SegmentSpec(_Model):
    object: str
    phase_index: int
    t0: int
    t1: int
    degree: int
    ctrl_px: list[Vec2]
    ctrl_logscale: list[float]
    ctrl_logaspect: list[float]


class TrajectoryProposal(_Model):
    sketch: str
    num_frames: int = NUM_FRAMES
    segments: list[SegmentSpec] = Field(default_factory=list)
    boxes_px: dict[str, list[PixelBox]] = Field(default_factory=dict)
    breakpoints: dict[str, list[int]] = Field(default_factory=dict)
    stage: Literal["init", "optimized"] = "init"
    meta: dict[str, float] = Field(default_factory=dict)

    def to_motion_plan(self) -> dict[str, list[list[float]]]:
        """The external in-memory contract: {name: [[x, y, w, h], ...]}."""
        return {k: [list(b) for b in v] for k, v in self.boxes_px.items()}


# --------------------------------------------------------------------------- #
# Stage 8 — Validation
# --------------------------------------------------------------------------- #
class Diagnostic(_Model):
    code: str
    severity: Severity
    message: str
    object: str | None = None
    frames: tuple[int, int] | None = None
    observed: float | None = None
    expected: float | None = None


class MetricScore(_Model):
    name: str
    score: float
    raw: float
    unit: str = ""
    threshold: float = 0.0
    required: bool = False
    passed: bool = True
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class ValidationReport(_Model):
    sketch: str
    metrics: list[MetricScore] = Field(default_factory=list)
    final_score: float = 0.0
    accepted: bool = False
    detected_events: list[EventAnchor] = Field(default_factory=list)
    notes: str = ""

    def metric(self, name: str) -> MetricScore | None:
        for m in self.metrics:
            if m.name == name:
                return m
        return None
