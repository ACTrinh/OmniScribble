from __future__ import annotations

from pydantic import BaseModel, Field

from .config import MPGConfig
from .contracts import (
    CausalLink,
    MotionPhase,
    MotionProgram,
    ObjectProgram,
    SceneGraph,
    box_centre,
)
from .llm.cache import ResponseCache
from .llm.client import GeminiClient
from .types import (
    DynamicType,
    ExpectedOutcome,
    MotionVerb,
    coerce_verb,
)

class _LLMPhase(BaseModel):
    motion_type: MotionVerb
    dynamic_type: DynamicType
    target: str = Field(default="", description="object name this phase acts on, or empty")
    expected_outcome: ExpectedOutcome = ExpectedOutcome.NONE
    relative_duration: float = Field(default=1.0, description="unitless share of the clip, >0")
    priority: int = Field(default=2, description="1 must hold .. 3 nice to have")
    rationale: str = Field(default="", description="one sentence of physical reasoning")

class _LLMObjectProgram(BaseModel):
    object: str
    phases: list[_LLMPhase]

class _LLMCausalLink(BaseModel):
    cause_object: str
    cause_phase: int
    effect_object: str
    effect_phase: int
    relation: str = "triggers"

class _LLMProgram(BaseModel):
    programs: list[_LLMObjectProgram]
    causal_links: list[_LLMCausalLink] = Field(default_factory=list)
    notes: str = ""

class _CriticVerdict(BaseModel):
    overall_score: float = Field(default=1.0, description="0 (broken) to 1 (physically sound)")
    is_plausible: bool = True
    problems: list[str] = Field(default_factory=list)
    missing_actions: list[str] = Field(default_factory=list)

class _VLMConsistency(BaseModel):
    overall: float = Field(default=1.0, description="0 to 1: does the sketch support this plan")
    unsupported: list[str] = Field(default_factory=list)

class _CaptionConsistency(BaseModel):
    score: float = Field(default=1.0, description="0 to 1: does the motion match the caption")
    matches: bool = True
    mismatches: list[str] = Field(default_factory=list)

_SYSTEM = """\
You are a motion program compiler for a sketch animation system. You reason about \
what each object DOES over a short clip, as an ordered list of motion phases. You \
NEVER output coordinates, pixel values, frame numbers, or sizes — only motion \
semantics. Another system turns your program into coordinates.

For every object, output an ordered list of phases. Each phase has:
- motion_type: the kind of motion (roll, fall, collide, push, swing, orbit, fly, hover, rest, stop, ...).
- dynamic_type: where the motion comes from. This is the most important field:
    PASSIVE     — no self-power; it only moves because of gravity, a collision, or momentum it already has.
    ACTIVE      — self-propelled; it can steer toward a goal on its own (a creature, a vehicle under power).
    CONSTRAINED — confined to a track: a surface it rolls/slides along, a pivot it swings about, an orbit.
- target: the object this phase acts on or moves toward, if any.
- expected_outcome: what the phase achieves (contact, rest, landing, displacement, cycle_complete, ...).
- relative_duration: a positive weight for how much of the clip this phase takes (they need not sum to 1).
- priority: 1 if the phase is essential to the scene, 3 if it is a minor flourish.
- rationale: one sentence of physical reasoning.

Add causal_links when one object's phase causes another's (e.g. a ball's collide phase \
transfers momentum to a box's push phase), referencing phases by their position (0-based).

Rules:
- Every PASSIVE phase that is not 'rest' must be explained by gravity, a slope, or an incoming causal link.
- If object A's phase targets object B, B must have a phase that responds, or be declared to rest.
- An object at rest on a support cannot start moving on its own; something must act on it.
- Prefer the simplest program that matches the caption and the scene.
"""

def _render_scene(scene: SceneGraph) -> str:

    W, H = scene.canvas_px
    lines: list[str] = [f"Canvas: {int(W)}x{int(H)}.", ""]

    lines.append("Objects:")
    for name in scene.depth_order or list(scene.objects):
        o = scene.objects[name]
        cx, cy = box_centre(o.bbox_px)
        h_pos = "left" if cx < W / 3 else "right" if cx > 2 * W / 3 else "centre"
        v_pos = "top" if cy < H / 3 else "bottom" if cy > 2 * H / 3 else "middle"
        size = "large" if o.area_px2 > 0.15 * W * H else "small" if o.area_px2 < 0.02 * W * H else "medium"
        shape = "elongated" if o.elongation > 0.75 else "compact"
        lines.append(f"  - {name}: {size} {shape} object in the {v_pos}-{h_pos}.")

    if scene.surfaces:
        lines.append("")
        lines.append("Surfaces (support geometry, cannot move):")
        for s in scene.surfaces:
            if s.kind.value == "ground":
                lines.append(f"  - {s.id}: flat ground.")
            elif s.kind.value == "ramp":
                lead = _ramp_leads_to(scene, s)
                tail = f", leading down toward {lead}" if lead else ""
                lines.append(f"  - {s.id}: a ramp inclined about {s.incline_deg:.0f} degrees{tail}.")
            elif s.kind.value in ("wall", "rail"):
                lines.append(f"  - {s.id}: a near-vertical {s.kind.value}.")

    rests = [r for r in scene.relations if r.type == "rests_on"]
    if rests:
        lines.append("")
        lines.append("Support:")
        for r in rests:
            lines.append(f"  - {r.src} rests on {r.dst}.")

    if scene.interactions:
        lines.append("")
        lines.append("Objects and where they could meet (nearest first):")
        for c in scene.interactions[:6]:
            if c.gap_px <= 3:
                lines.append(f"  - {c.a} and {c.b}: already touching.")
            else:
                path = " along the surface between them" if c.shares_support else ""
                lines.append(f"  - {c.a} and {c.b}: {c.gap_px:.0f}px apart{path}.")
    return "\n".join(lines)

def _ramp_leads_to(scene: SceneGraph, ramp) -> str | None:

    import numpy as np

    foot = np.array(ramp.p0_px if ramp.p0_px[1] > ramp.p1_px[1] else ramp.p1_px)
    best, best_d = None, float("inf")
    for name, o in scene.objects.items():
        c = np.array(box_centre(o.bbox_px))
        d = float(np.linalg.norm(c - foot))
        if d < best_d:
            best, best_d = name, d

    return best if best is not None and best_d < 0.4 * float(np.hypot(*scene.canvas_px)) else None

def _normalize(llm: _LLMProgram, scene: SceneGraph, cfg: MPGConfig,
               sample_id: int, temperature: float, seed: int) -> MotionProgram:

    names = set(scene.objects)
    programs: dict[str, ObjectProgram] = {}

    for op in llm.programs:
        if op.object not in names:
            continue
        phases: list[MotionPhase] = []
        for p in op.phases:
            verb = p.motion_type if isinstance(p.motion_type, MotionVerb) else coerce_verb(str(p.motion_type))
            if verb is None:
                continue
            target = p.target.strip() if p.target else ""
            if target and target not in names:
                target = ""
            phases.append(MotionPhase(
                index=len(phases),
                motion_type=verb,
                dynamic_type=p.dynamic_type,
                target=target or None,
                expected_outcome=p.expected_outcome,
                relative_duration=float(min(max(p.relative_duration, 0.05), 10.0)),
                priority=int(min(max(p.priority, 1), 3)),
                rationale=p.rationale[:240],
            ))
        if not phases:
            phases = [MotionPhase(index=0, motion_type=MotionVerb.REST,
                                  dynamic_type=DynamicType.PASSIVE)]
        programs[op.object] = ObjectProgram(object=op.object, phases=phases)

    for name in names:
        programs.setdefault(name, ObjectProgram(
            object=name,
            phases=[MotionPhase(index=0, motion_type=MotionVerb.REST,
                                dynamic_type=DynamicType.PASSIVE)],
        ))

    links: list[CausalLink] = []
    for link in llm.causal_links:
        if link.cause_object in programs and link.effect_object in programs:
            n_cause = len(programs[link.cause_object].phases)
            n_effect = len(programs[link.effect_object].phases)
            if 0 <= link.cause_phase < n_cause and 0 <= link.effect_phase < n_effect:
                rel = link.relation if link.relation in (
                    "triggers", "enables", "blocks", "transfers_momentum", "attaches"
                ) else "triggers"
                links.append(CausalLink(
                    cause_object=link.cause_object, cause_phase=link.cause_phase,
                    effect_object=link.effect_object, effect_phase=link.effect_phase,
                    relation=rel))

    return MotionProgram(
        sketch=scene.sketch, caption=scene.caption, programs=programs,
        causal_links=links, sample_id=sample_id, temperature=temperature,
        seed=seed, model=cfg.model,
    )

def sample_programs(cfg: MPGConfig, scene: SceneGraph, client: GeminiClient) -> list[MotionProgram]:

    user = (
        f"The animation to produce, in the author's words:\n"
        f'  "{scene.caption or "Animate the scene naturally."}"\n\n'
        f"Your program must realize everything this caption describes — every action it "
        f"mentions becomes one or more phases, in order.\n\n"
        f"{_render_scene(scene)}\n\n"
        "Now write the motion program: the full ordered sequence of phases for each object, "
        "with causal_links wherever one object's action drives another's. Motion semantics "
        "only, never coordinates or frame numbers."
    )
    temps = cfg.program_temperatures[: cfg.k_candidates]
    seeds = cfg.program_seeds[: cfg.k_candidates]
    if len(temps) < cfg.k_candidates:
        temps = temps + (0.7,) * (cfg.k_candidates - len(temps))
        seeds = seeds + tuple(range(100, 100 + cfg.k_candidates - len(seeds)))

    out: list[MotionProgram] = []
    for i, (temp, seed) in enumerate(zip(temps, seeds)):
        llm = client.structured(
            "program", _SYSTEM, user, _LLMProgram,
            temperature=temp, seed=seed,
            fallback=_geometry_fallback_llm(scene),
        )
        if llm is None:
            continue
        out.append(_normalize(llm, scene, cfg, i, temp, seed))
    if not out:
        out.append(_normalize(_geometry_fallback_llm(scene), scene, cfg, 0, 0.0, 0))
    return out

def _geometry_fallback_llm(scene: SceneGraph) -> _LLMProgram:

    resting = {r.src: r.dst for r in scene.relations if r.type == "rests_on"}
    ramps = {s.id for s in scene.surfaces if s.kind.value == "ramp"}
    programs: list[_LLMObjectProgram] = []
    for name, o in scene.objects.items():
        if name not in resting:
            verb, dyn, out = MotionVerb.FALL, DynamicType.PASSIVE, ExpectedOutcome.LANDING
        elif resting[name] in ramps:
            verb, dyn, out = MotionVerb.ROLL, DynamicType.CONSTRAINED, ExpectedOutcome.DISPLACEMENT
        else:
            verb, dyn, out = MotionVerb.REST, DynamicType.PASSIVE, ExpectedOutcome.NONE
        programs.append(_LLMObjectProgram(
            object=name,
            phases=[_LLMPhase(motion_type=verb, dynamic_type=dyn, expected_outcome=out,
                              relative_duration=1.0, priority=1,
                              rationale="geometry fallback")],
        ))
    return _LLMProgram(programs=programs, causal_links=[], notes="geometry fallback")

def _repair_program(cfg: MPGConfig, scene: SceneGraph, program: MotionProgram,
                    missing: list[str], client: GeminiClient) -> MotionProgram | None:
    current = "\n".join(
        f"  {name}: " + " -> ".join(
            f"{p.motion_type.value}({p.target})" if p.target else p.motion_type.value
            for p in op.phases)
        for name, op in program.programs.items()
    )
    user = (
        f'The animation to produce:\n  "{scene.caption}"\n\n'
        f"{_render_scene(scene)}\n\n"
        f"A first draft of the program was:\n{current}\n\n"
        f"This draft omits actions the caption calls for: {', '.join(missing)}. "
        f"Revise the program so every action the caption describes becomes a phase, in order, "
        f"with causal_links where one object's action drives another's. Keep what is already "
        f"correct; add what is missing. Motion semantics only, never coordinates."
    )
    llm = client.structured("program_repair", _SYSTEM, user, _LLMProgram,
                            temperature=0.4, seed=7, fallback=None)
    if llm is None:
        return None
    return _normalize(llm, scene, cfg, sample_id=99, temperature=0.4, seed=7)

def synthesize_program(cfg: MPGConfig, scene: SceneGraph) -> MotionProgram:
    from .config import MOCK_RESPONSE_DIR
    from .verify import _verbs_in_text, verify_and_select

    cache = ResponseCache(MOCK_RESPONSE_DIR, cfg.sketch, read_only=cfg.use_mock)
    client = GeminiClient(cfg, cache)
    candidates = sample_programs(cfg, scene, client)
    report = verify_and_select(cfg, scene, candidates, client)
    best = report.program

    implied = _verbs_in_text(scene.caption)
    present = {p.motion_type for op in best.programs.values() for p in op.phases}
    missing = sorted(v.value for v in implied - present)
    if missing and not cfg.use_mock:
        repaired = _repair_program(cfg, scene, best, missing, client)
        if repaired is not None:
            report = verify_and_select(cfg, scene, candidates + [repaired], client)
            best = report.program
    return best
