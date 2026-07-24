"""Stage 2 — the LLM plans semantics, and nothing else.

The planner's entire output is an :class:`~pgmpo.contracts.MotionGraph`: a graph
of symbols drawn from the closed vocabularies in :mod:`pgmpo.types`, with
preconditions and postconditions that are predicates over physical state. It
never emits a coordinate, a frame number, a velocity or a size. Everything
numeric downstream is derived by the deterministic stages.

Three properties make this reproducible despite containing a language model.

**The vocabulary is closed and enforced at the API boundary.** The response
schema is built from the enums themselves, so a symbol outside the vocabulary is
a schema violation rather than something to sanitise later.

**Candidates are validated, not trusted.** Each of the K samples is type-checked
by :mod:`pgmpo.motion_graph` and scheduled by its temporal network; anything
ill-typed or temporally contradictory is marked inadmissible and can never be
selected, whatever it scores.

**Every call is cached by content hash.** A run replays offline from
``mock-response/`` with no key and no network, which is what makes the whole
pipeline reproducible.

When no model is reachable, :func:`geometry_plan` produces a deterministic plan
from the scene's geometry alone, so the pipeline always has something to run.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mpg.llm.cache import ResponseCache
from mpg.llm.client import GeminiClient

from . import motion_graph
from .config import MOCK_RESPONSE_DIR, PGConfig
from .contracts import (
    EditBatch,
    FailureReport,
    GraphEdit,
    MotionEdge,
    MotionGraph,
    MotionNode,
    PlanCandidate,
    PlanReport,
    SceneGraph,
    Schedule,
    VerifierScore,
)
from .types import (
    REQUIRES_TARGET,
    SELF_PROPELLED,
    EdgeKind,
    EditOp,
    InteractionKind,
    Predicate,
    PrimitiveType,
    SurfaceKind,
    VelocityProfile,
)

__all__ = ["plan", "geometry_plan", "patch", "verify_and_select", "describe_scene"]


# ==========================================================================
# the response schema — the closed vocabulary, as a type
# ==========================================================================


class _LLMPrimitive(BaseModel):
    """One motion primitive. Every field is a symbol; none is a measurement."""

    primitive: PrimitiveType
    target: str = Field(default="", description="object this acts on, or empty")
    interaction: InteractionKind = InteractionKind.NONE
    velocity_profile: VelocityProfile = VelocityProfile.BALLISTIC
    precondition: list[Predicate] = Field(default_factory=list)
    postcondition: list[Predicate] = Field(default_factory=list)
    relative_duration: float = Field(
        default=1.0, description="unitless share of the clip, > 0"
    )
    priority: int = Field(default=2, description="1 essential .. 3 flourish")
    rationale: str = Field(default="", description="one sentence of physical reasoning")


class _LLMObjectPlan(BaseModel):
    object: str
    primitives: list[_LLMPrimitive]


class _LLMCausalLink(BaseModel):
    """One object's primitive causing another's, by 0-based position."""

    cause_object: str
    cause_index: int
    effect_object: str
    effect_index: int
    relation: str = "triggers"


class _LLMGraph(BaseModel):
    objects: list[_LLMObjectPlan]
    causal_links: list[_LLMCausalLink] = Field(default_factory=list)
    notes: str = ""


class _LLMEdits(BaseModel):
    edits: list[dict] = Field(default_factory=list)
    rationale: str = ""


_SYSTEM = """\
You plan the SEMANTICS of a short sketch animation. You decide what each object \
does and why, as a graph of motion primitives. You NEVER output coordinates, \
pixel values, frame numbers, sizes, speeds or angles — a deterministic physics \
compiler turns your plan into numbers.

For each object give an ordered list of primitives. Each carries:

- primitive: what kind of motion it is.
- target: the object it acts on, for collide / push / carry / orbit only.
- interaction: must match the primitive — collide->collide, push->push,
  carry->carry, orbit->orbit, everything else -> none.
- velocity_profile: the qualitative shape of its speed. Use `ballistic` whenever
  gravity alone drives the motion; only a self-propelled object may accelerate
  on its own.
- precondition: what must already be true of the object's physical state.
- postcondition: what is true once the primitive completes.
- relative_duration: a positive weight for its share of the clip.
- priority: 1 essential, 3 a minor flourish.

Add causal_links wherever one object's primitive causes another's — a ball's
collide transferring momentum into a box's slide, for example.

Rules you must respect:
- Nothing passive starts moving on its own. A resting object moves only because
  of gravity, a slope, or an incoming causal link.
- Preconditions and postconditions must chain: a primitive ending `airborne`
  cannot be followed by one beginning `supported` without a landing between.
- If A targets B, then B must have a primitive that responds to it.
- Prefer the simplest plan that accounts for the caption and the scene.
"""


# ==========================================================================
# scene description
# ==========================================================================


def describe_scene(scene: SceneGraph) -> str:
    """Render a scene graph as prose for the planner.

    Qualitative on purpose. The planner is told where things are relative to one
    another and what could touch what, never a coordinate — so it cannot begin
    reasoning numerically, and the description is stable under a change of
    canvas resolution.

    Args:
        scene: Stage 1 output.

    Returns:
        A deterministic plain-text description.
    """
    x0, y0, x1, y1 = scene.camera.canvas_world
    width, height = x1 - x0, y1 - y0
    lines: list[str] = ["Objects:"]

    order = sorted(scene.objects, key=lambda n: scene.objects[n].depth_rank)
    areas = [o.body.area for o in scene.objects.values()] or [1.0]
    big = max(areas)

    for name in order:
        obj = scene.objects[name]
        fx = (obj.position[0] - x0) / max(width, 1e-9)
        fy = (obj.position[1] - y0) / max(height, 1e-9)
        horizontal = "left" if fx < 0.34 else "right" if fx > 0.66 else "centre"
        vertical = "low" if fy < 0.34 else "high" if fy > 0.66 else "mid-height"
        size = (
            "large" if obj.body.area > 0.5 * big
            else "small" if obj.body.area < 0.15 * big
            else "medium"
        )
        shape = "elongated" if obj.elongation > 0.75 else "compact"
        detail = "" if len(obj.body.parts) <= 1 else ", with a concave outline"
        lines.append(f"  - {name}: {size} {shape} object, {vertical} on the {horizontal}{detail}.")

    if scene.surfaces:
        lines += ["", "Surfaces (immovable):"]
        for s in scene.surfaces:
            if s.kind is SurfaceKind.GROUND:
                lines.append(f"  - {s.id}: flat ground.")
            elif s.kind is SurfaceKind.RAMP:
                deg = s.incline * 180.0 / 3.141592653589793
                lines.append(f"  - {s.id}: a ramp inclined about {deg:.0f} degrees.")
            elif s.kind is SurfaceKind.WALL:
                lines.append(f"  - {s.id}: a near-vertical wall.")

    resting = [r for r in scene.supports if r.resting]
    if resting:
        lines += ["", "Support:"]
        lines += [f"  - {r.object} rests on {r.surface}." for r in resting]

    if scene.interactions:
        lines += ["", "Which objects could meet (nearest first):"]
        for c in scene.interactions[:6]:
            if c.gap <= 0.05:
                lines.append(f"  - {c.a} and {c.b} are already touching.")
            else:
                near = " and they share a support surface" if c.shares_support else ""
                lines.append(f"  - {c.a} and {c.b} are close{near}.")
    return "\n".join(lines)


# ==========================================================================
# planning
# ==========================================================================


def plan(
    cfg: PGConfig, scene: SceneGraph, client: GeminiClient | None = None
) -> tuple[MotionGraph, PlanReport]:
    """Produce an Executable Motion Graph for a scene.

    Samples K candidates at the configured temperatures and seeds, type-checks
    and schedules each, scores the admissible ones with the verifier bank, and
    returns the winner. Falls back to :func:`geometry_plan` when no candidate is
    admissible or no model is reachable, so the pipeline always proceeds.

    Args:
        cfg: Supplies the model, K, temperatures, seeds and mock mode.
        scene: Stage 1 output; grounds names and geometry.
        client: Override for the cached Gemini client, mainly for tests.

    Returns:
        ``(graph, report)``. The report records every candidate and its scores,
        so a run's plan can be audited without re-running the model.
    """
    if client is None:
        client = GeminiClient(
            cfg, ResponseCache(MOCK_RESPONSE_DIR, cfg.sketch, read_only=cfg.use_mock)
        )

    candidates = _sample(cfg, scene, client)
    if not candidates:
        fallback = geometry_plan(scene)
        return fallback, PlanReport(
            sketch=cfg.sketch,
            source="geometry",
            notes="no candidate returned; used the geometry fallback",
        )
    return verify_and_select(cfg, scene, candidates)


def _sample(
    cfg: PGConfig, scene: SceneGraph, client: GeminiClient
) -> list[MotionGraph]:
    """Draw K candidate graphs, each cached by content hash."""
    user = (
        f'The animation to produce, in the author\'s words:\n  "'
        f'{scene.caption or "Animate the scene naturally."}"\n\n'
        f"Your plan must account for everything this caption describes.\n\n"
        f"{describe_scene(scene)}\n\n"
        "Now plan the motion: the ordered primitives for each object, with "
        "causal_links wherever one object's action drives another's. "
        "Semantics only — never a coordinate, a frame or a speed."
    )

    temps = list(cfg.program_temperatures[: cfg.k_candidates])
    seeds = list(cfg.program_seeds[: cfg.k_candidates])
    while len(temps) < cfg.k_candidates:
        temps.append(0.7)
        seeds.append(100 + len(seeds))

    out: list[MotionGraph] = []
    for i, (temp, seed) in enumerate(zip(temps, seeds)):
        raw = client.structured(
            "motion_graph", _SYSTEM, user, _LLMGraph,
            temperature=temp, seed=seed, fallback=None,
        )
        if raw is None:
            continue
        out.append(_normalize(raw, scene, cfg, i, temp, seed))
    return out


def _normalize(
    raw: _LLMGraph,
    scene: SceneGraph,
    cfg: PGConfig,
    sample_id: int,
    temperature: float,
    seed: int,
) -> MotionGraph:
    """Turn a raw LLM response into a typed graph.

    Drops references the scene cannot ground, clamps the one free scalar the
    planner may set, and *derives* the sequence edges rather than asking for
    them: phases of one object are inherently consecutive, so making the model
    restate that would only create a chance to contradict itself.
    """
    names = set(scene.objects)
    nodes: list[MotionNode] = []
    edges: list[MotionEdge] = []

    for entry in raw.objects:
        if entry.object not in names:
            continue
        for item in entry.primitives:
            index = len([n for n in nodes if n.object == entry.object])
            target = (item.target or "").strip()
            if target not in names or target == entry.object:
                target = ""
            if item.primitive in REQUIRES_TARGET and not target:
                continue  # ill-typed; drop rather than invent a target

            nodes.append(
                MotionNode(
                    id=MotionNode.make_id(entry.object, index),
                    object=entry.object,
                    index=index,
                    primitive=item.primitive,
                    target=target or None,
                    interaction=item.interaction,
                    velocity_profile=item.velocity_profile,
                    precondition=_unique(item.precondition),
                    postcondition=_unique(item.postcondition),
                    relative_duration=float(min(max(item.relative_duration, 0.05), 10.0)),
                    priority=int(min(max(item.priority, 1), 3)),
                    rationale=item.rationale[:240],
                )
            )

    for name in sorted(names):
        chain = [n for n in nodes if n.object == name]
        if not chain:
            nodes.append(
                MotionNode(
                    id=MotionNode.make_id(name, 0),
                    object=name,
                    index=0,
                    primitive=PrimitiveType.REST,
                    postcondition=[Predicate.AT_REST],
                    rationale="unmentioned by the plan; holds position",
                )
            )
            continue
        for a, b in zip(chain, chain[1:]):
            edges.append(
                MotionEdge(
                    id=f"{a.id}->{b.id}:sequence", kind=EdgeKind.SEQUENCE,
                    src=a.id, dst=b.id, relation="follows",
                )
            )

    known = {n.id for n in nodes}
    for link in raw.causal_links:
        src = MotionNode.make_id(link.cause_object, link.cause_index)
        dst = MotionNode.make_id(link.effect_object, link.effect_index)
        if src not in known or dst not in known or src == dst:
            continue
        relation = (
            link.relation
            if link.relation
            in ("triggers", "enables", "blocks", "transfers_momentum", "attaches")
            else "triggers"
        )
        edge_id = f"{src}->{dst}:causal"
        if all(e.id != edge_id for e in edges):
            edges.append(
                MotionEdge(
                    id=edge_id, kind=EdgeKind.CAUSAL, src=src, dst=dst, relation=relation
                )
            )

    return MotionGraph(
        sketch=cfg.sketch,
        caption=scene.caption,
        nodes=nodes,
        edges=edges,
        sample_id=sample_id,
        temperature=temperature,
        seed=seed,
        model=cfg.model,
        notes=raw.notes[:240],
    )


def _unique(preds: list[Predicate]) -> list[Predicate]:
    """Deduplicate predicates while preserving the planner's order."""
    seen: set[Predicate] = set()
    return [p for p in preds if not (p in seen or seen.add(p))]


# ==========================================================================
# the verifier bank
# ==========================================================================


def verify_and_select(
    cfg: PGConfig, scene: SceneGraph, candidates: list[MotionGraph]
) -> tuple[MotionGraph, PlanReport]:
    """Score candidates with independent verifiers and pick the best admissible one.

    Admissibility is a gate, not a score: a graph that fails type-checking or
    whose temporal network is contradictory cannot be executed at all, so it is
    excluded regardless of how plausible it reads. Among admissible candidates
    the weighted mean of the bank decides, ties broken by sample order so the
    choice is deterministic.

    Args:
        cfg: Supplies scheduling parameters used by the temporal verifier.
        scene: Grounds the scene-consistency checks.
        candidates: The sampled graphs, in sample order.

    Returns:
        ``(winner, report)``. If nothing is admissible the geometry fallback is
        returned and the report says so.
    """
    agreement = _agreement(candidates)
    records: list[PlanCandidate] = []

    for graph in candidates:
        errors = motion_graph.wellformed(graph, scene)
        conflicts = motion_graph.predicate_conflicts(graph)
        schedule = motion_graph.solve_stn(graph, scene, cfg)
        fatal = [e for e in errors if e.severity == "error"]

        scores = [
            VerifierScore(
                name="typing",
                score=0.0 if fatal else 1.0,
                weight=2.0,
                findings=[e.message for e in errors[:6]],
            ),
            VerifierScore(
                name="predicates",
                score=1.0 if not conflicts else 0.0,
                weight=2.0,
                findings=[c.message for c in conflicts[:6]],
            ),
            VerifierScore(
                name="temporal",
                score=1.0 if isinstance(schedule, Schedule) else 0.0,
                weight=2.0,
                findings=[] if isinstance(schedule, Schedule) else [schedule.explanation],
            ),
            _verify_causal_sufficiency(graph),
            _verify_scene_grounding(graph, scene),
            _verify_caption_coverage(graph),
            VerifierScore(name="agreement", score=agreement, weight=0.5),
        ]

        total_w = sum(s.weight for s in scores) or 1.0
        records.append(
            PlanCandidate(
                sample_id=graph.sample_id,
                temperature=graph.temperature,
                seed=graph.seed,
                score=sum(s.score * s.weight for s in scores) / total_w,
                scores=scores,
                errors=errors + conflicts,
                admissible=not fatal and not conflicts and isinstance(schedule, Schedule),
            )
        )

    admissible = [r for r in records if r.admissible]
    if not admissible:
        return geometry_plan(scene), PlanReport(
            sketch=cfg.sketch,
            source="geometry",
            agreement=agreement,
            candidates=records,
            notes="no candidate was executable; used the geometry fallback",
        )

    best = max(admissible, key=lambda r: (r.score, -r.sample_id))
    winner = next(g for g in candidates if g.sample_id == best.sample_id)
    return winner, PlanReport(
        sketch=cfg.sketch,
        source="llm",
        chosen=best.sample_id,
        agreement=agreement,
        candidates=records,
    )


def _verify_causal_sufficiency(graph: MotionGraph) -> VerifierScore:
    """Nothing passive may start moving without something to move it.

    A primitive that ends with the object moving must be explained: it is
    gravity-driven, self-propelled, or it has an incoming causal edge. The check
    is on the *primitive's* relation to gravity and causality, never on what the
    object is — a ball and a bird are treated identically and differ only in the
    primitives the planner chose for them.
    """
    gravity_driven = {
        PrimitiveType.FALL, PrimitiveType.ROLL, PrimitiveType.SLIDE,
        PrimitiveType.BOUNCE, PrimitiveType.SWING, PrimitiveType.ORBIT,
    }
    caused = {e.dst for e in graph.edges if e.kind is EdgeKind.CAUSAL}
    findings: list[str] = []
    checked = 0

    for node in graph.nodes:
        starts_moving = (
            Predicate.MOVING in node.postcondition
            or Predicate.HAS_MOMENTUM in node.postcondition
        )
        if not starts_moving:
            continue
        checked += 1
        if (
            node.primitive in gravity_driven
            or node.primitive in SELF_PROPELLED
            or node.primitive in REQUIRES_TARGET
            or node.id in caused
        ):
            continue
        findings.append(f"{node.id} starts moving with nothing to move it")

    score = 1.0 if not checked else 1.0 - len(findings) / checked
    return VerifierScore(name="causal_sufficiency", score=max(0.0, score), weight=1.5,
                         findings=findings[:6])


def _verify_scene_grounding(graph: MotionGraph, scene: SceneGraph) -> VerifierScore:
    """Interactions should name pairs the drawing actually places near each other."""
    pairs = {frozenset({c.a, c.b}) for c in scene.interactions}
    findings: list[str] = []
    checked = 0

    for node in graph.nodes:
        if not node.target:
            continue
        checked += 1
        if frozenset({node.object, node.target}) not in pairs:
            findings.append(
                f"{node.id} targets {node.target}, which the scene does not place near it"
            )

    score = 1.0 if not checked else 1.0 - len(findings) / checked
    return VerifierScore(name="scene_grounding", score=max(0.0, score), weight=1.0,
                         findings=findings[:6])


_CAPTION_HINTS: dict[PrimitiveType, tuple[str, ...]] = {
    PrimitiveType.ROLL: ("roll", "rolls", "rolling"),
    PrimitiveType.FALL: ("fall", "falls", "falling", "drop", "drops"),
    PrimitiveType.SLIDE: ("slide", "slides", "sliding"),
    PrimitiveType.COLLIDE: ("hit", "hits", "strike", "strikes", "collide", "collides"),
    PrimitiveType.PUSH: ("push", "pushes", "pushing", "shove"),
    PrimitiveType.BOUNCE: ("bounce", "bounces", "bouncing", "land", "lands"),
    PrimitiveType.SWING: ("swing", "swings", "swinging", "sway"),
    PrimitiveType.FLY: ("fly", "flies", "flying", "flutter", "hover"),
    PrimitiveType.LAUNCH: ("jump", "jumps", "launch", "throw", "throws", "kick", "kicks"),
    PrimitiveType.STOP: ("stop", "stops", "halt", "rest"),
    PrimitiveType.CARRY: ("carry", "carries", "ride", "rides"),
    PrimitiveType.ORBIT: ("orbit", "orbits", "circle", "circles"),
}


def _verify_caption_coverage(graph: MotionGraph) -> VerifierScore:
    """Every action the caption names should appear as a primitive."""
    words = set(graph.caption.lower().replace(",", " ").replace(".", " ").split())
    implied = {p for p, hints in _CAPTION_HINTS.items() if words & set(hints)}
    if not implied:
        return VerifierScore(name="caption_coverage", score=1.0, weight=1.0)

    present = {n.primitive for n in graph.nodes}
    missing = sorted(p.value for p in implied - present)
    return VerifierScore(
        name="caption_coverage",
        score=len(implied & present) / len(implied),
        weight=1.5,
        findings=[f"the caption implies {m}, which the plan omits" for m in missing],
    )


def _agreement(candidates: list[MotionGraph]) -> float:
    """Fraction of structure shared by all candidates; a self-consistency proxy."""
    if len(candidates) < 2:
        return 1.0
    signatures = [
        {(n.object, n.index, n.primitive, n.target) for n in g.nodes} for g in candidates
    ]
    common = set.intersection(*signatures)
    union = set.union(*signatures)
    return len(common) / len(union) if union else 1.0


# ==========================================================================
# the LLM-free fallback
# ==========================================================================


def geometry_plan(scene: SceneGraph) -> MotionGraph:
    """Plan from geometry alone, with no language model.

    Deterministic and total: an object with no support falls, an object resting
    on an incline rolls, everything else stays put. The rule is stated in terms
    of *measured* support and incline, never a category, so it produces the same
    kind of plan for a ball and for a crate and lets the physics distinguish
    them.

    This is what makes offline and quota-limited runs possible, and it is the
    ablation the paper uses to isolate the language model's contribution.

    Args:
        scene: Stage 1 output.

    Returns:
        A well-typed Motion Graph.
    """
    nodes: list[MotionNode] = []
    edges: list[MotionEdge] = []

    for name in sorted(scene.objects):
        surface = scene.support_of(name)
        if surface is None:
            primitive = PrimitiveType.FALL
            pre, post = [Predicate.AIRBORNE], [Predicate.MOVING]
            profile = VelocityProfile.BALLISTIC
            why = "nothing supports it, so gravity acts"
        elif surface.incline > 1e-2:
            primitive = PrimitiveType.ROLL
            pre, post = [Predicate.SUPPORTED], [Predicate.MOVING]
            profile = VelocityProfile.ACCELERATE
            why = f"it rests on {surface.id}, which is inclined"
        else:
            primitive = PrimitiveType.REST
            pre, post = [Predicate.SUPPORTED], [Predicate.AT_REST]
            profile = VelocityProfile.CONSTANT
            why = f"it rests on {surface.id}, which is level"

        nodes.append(
            MotionNode(
                id=MotionNode.make_id(name, 0),
                object=name,
                index=0,
                primitive=primitive,
                velocity_profile=profile,
                precondition=pre,
                postcondition=post,
                rationale=why,
            )
        )

    return MotionGraph(
        sketch=scene.sketch,
        caption=scene.caption,
        nodes=nodes,
        edges=edges,
        model="geometry",
        notes="geometry fallback: no language model was used",
    )


# ==========================================================================
# surgical replanning (used by Stage 8)
# ==========================================================================


def patch(
    cfg: PGConfig,
    scene: SceneGraph,
    graph: MotionGraph,
    report: FailureReport,
    client: GeminiClient | None = None,
) -> EditBatch:
    """Ask the planner to repair only the primitives a failure implicates.

    The model receives the failure certificate and the editable scope, and
    returns *edit operations* rather than a new plan. Everything outside
    ``report.scope["editable_nodes"]`` is dropped before the edits are applied,
    so a repair cannot silently rewrite a part of the plan that already
    verified. This is counterexample-guided refinement: the verifier's
    certificate is the query handed back to the generator.

    Args:
        cfg: Supplies the model and mock mode.
        scene: Used to describe the scene the repair must stay consistent with.
        graph: The plan being repaired.
        report: The failure certificate from Stage 8.
        client: Override for the cached Gemini client.

    Returns:
        The accepted edits. Empty when no model is reachable or nothing the
        model proposed was in scope — in which case the caller keeps the plan it
        already has.
    """
    if client is None:
        client = GeminiClient(
            cfg, ResponseCache(MOCK_RESPONSE_DIR, cfg.sketch, read_only=cfg.use_mock)
        )

    editable = set(report.scope.get("editable_nodes", []))
    allowed = set(report.allowed_edits) or set(EditOp)

    user = (
        f"{describe_scene(scene)}\n\n"
        f"The current plan is:\n{_render_plan(graph)}\n\n"
        f"It fails: {report.reason}\n{report.explanation}\n\n"
        f"You may edit only these primitives: {sorted(editable) or 'none'}.\n"
        f"Permitted operations: {sorted(op.value for op in allowed)}.\n"
        f"Suggestion: {report.suggestion or 'resolve the contradiction'}\n\n"
        "Return the minimal list of edits that removes the contradiction. "
        "Each edit is an object with `op`, `node`, and either `field`+`value` "
        "or a `payload`. Do not restate the whole plan."
    )

    raw = client.structured(
        "graph_patch", _SYSTEM, user, _LLMEdits,
        temperature=0.3, seed=7, fallback=None,
    )
    if raw is None:
        return EditBatch(rationale="no model response; the plan is unchanged")

    edits: list[GraphEdit] = []
    for item in raw.edits:
        try:
            edit = GraphEdit.model_validate(item)
        except Exception:
            continue
        if edit.op not in allowed:
            continue
        if edit.node is not None and edit.node not in editable:
            continue  # out of scope: the certificate did not implicate it
        edits.append(edit)

    return EditBatch(edits=edits, rationale=raw.rationale[:240])


def _render_plan(graph: MotionGraph) -> str:
    """One line per object, showing its primitives in order."""
    lines: list[str] = []
    for obj in graph.objects:
        chain = " -> ".join(
            f"{n.primitive.value}({n.target})" if n.target else n.primitive.value
            for n in graph.nodes_of(obj)
        )
        lines.append(f"  {obj}: {chain}")
    for edge in graph.edges:
        if edge.kind is EdgeKind.CAUSAL:
            lines.append(f"  causal: {edge.src} {edge.relation} {edge.dst}")
    return "\n".join(lines)
