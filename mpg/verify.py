from __future__ import annotations

from typing import Callable

from .config import MPGConfig
from .contracts import (
    CandidateReport,
    Finding,
    MotionProgram,
    SceneGraph,
    VerificationReport,
    VerifierScore,
    box_centre,
    box_gap,
)
import re

from .types import DynamicType, MotionVerb, VerdictLevel, coerce_verb

Verifier = Callable[[MotionProgram, SceneGraph, MPGConfig, object], VerifierScore]
VERIFIERS: dict[str, Verifier] = {}

def register(name: str):
    def deco(fn: Verifier) -> Verifier:
        VERIFIERS[name] = fn
        return fn
    return deco

def _finding(verifier, level, code, message, **kw) -> Finding:
    return Finding(verifier=verifier, level=level, code=code, message=message, **kw)

@register("structural")
def _structural(program, scene, cfg, client) -> VerifierScore:
    findings: list[Finding] = []
    for name, prog in program.programs.items():
        if not prog.phases:
            findings.append(_finding("structural", VerdictLevel.FAIL, "empty_program",
                                     f"{name} has no phases", object=name))
        for p in prog.phases:
            if p.target == name:
                findings.append(_finding("structural", VerdictLevel.WARN, "self_target",
                                         f"{name} phase {p.index} targets itself", object=name,
                                         phase_index=p.index))

    edges = {(l.cause_object, l.effect_object) for l in program.causal_links}
    if _has_cycle(edges):
        findings.append(_finding("structural", VerdictLevel.FAIL, "causal_cycle",
                                 "causal links form a cycle"))

    fails = sum(1 for f in findings if f.level is VerdictLevel.FAIL)
    warns = sum(1 for f in findings if f.level is VerdictLevel.WARN)
    score = max(0.0, 1.0 - 0.5 * fails - 0.15 * warns)
    return VerifierScore(verifier="structural", score=score,
                         weight=cfg.verifier_weights.get("structural", 0.2), findings=findings)

def _has_cycle(edges: set[tuple[str, str]]) -> bool:
    adj: dict[str, list[str]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
    WHITE, GREY, BLACK = 0, 1, 2
    color: dict[str, int] = {}

    def dfs(u: str) -> bool:
        color[u] = GREY
        for v in adj.get(u, []):
            if color.get(v, WHITE) == GREY:
                return True
            if color.get(v, WHITE) == WHITE and dfs(v):
                return True
        color[u] = BLACK
        return False

    return any(color.get(n, WHITE) == WHITE and dfs(n) for n in list(adj))

@register("scene_graph_consistency")
def _scene_graph(program, scene, cfg, client) -> VerifierScore:
    findings: list[Finding] = []
    checks = 0
    import math
    diag = math.hypot(*scene.canvas_px)

    for name, prog in program.programs.items():
        for p in prog.phases:
            if not p.target or p.target not in scene.objects:
                continue
            checks += 1
            gap = box_gap(scene.objects[name].bbox_px, scene.objects[p.target].bbox_px)

            if gap > 0.35 * diag and not _has_approach(prog, p, name):
                findings.append(_finding(
                    "scene_graph_consistency", VerdictLevel.WARN, "unreachable_target",
                    f"{name} phase {p.index} targets {p.target} {gap:.0f}px away "
                    "with no approach", object=name, phase_index=p.index))
    penalty = 0.2 * sum(1 for f in findings)
    return VerifierScore(verifier="scene_graph_consistency", score=max(0.0, 1.0 - penalty),
                         weight=cfg.verifier_weights.get("scene_graph_consistency", 0.15),
                         findings=findings)

def _has_approach(prog, target_phase, name) -> bool:
    approach = {MotionVerb.ROLL, MotionVerb.SLIDE, MotionVerb.FLY, MotionVerb.APPROACH,
                MotionVerb.FALL, MotionVerb.LAUNCH, MotionVerb.PUSH}
    return any(p.motion_type in approach for p in prog.phases if p.index <= target_phase.index)

@register("physics_plausibility")
def _physics(program, scene, cfg, client) -> VerifierScore:
    findings: list[Finding] = []
    resting = {r.src: r.dst for r in scene.relations if r.type == "rests_on"}
    ramps = {s.id for s in scene.surfaces if s.kind.value == "ramp"}
    incoming = {l.effect_object for l in program.causal_links}

    for name, prog in program.programs.items():
        for p in prog.phases:
            if p.dynamic_type is not DynamicType.PASSIVE:
                continue
            if p.motion_type in (MotionVerb.REST, MotionVerb.STOP, MotionVerb.COLLIDE):
                continue

            on_slope = resting.get(name) in ramps
            unsupported = name not in resting
            licensed = on_slope or unsupported or (name in incoming) or (
                p.motion_type in (MotionVerb.FALL, MotionVerb.LAUNCH, MotionVerb.BOUNCE))
            if not licensed:
                findings.append(_finding(
                    "physics_plausibility", VerdictLevel.FAIL, "unlicensed_passive_motion",
                    f"{name} moves passively ({p.motion_type.value}) but rests on a "
                    "flat surface with nothing acting on it", object=name, phase_index=p.index))
    penalty = 0.4 * sum(1 for f in findings if f.level is VerdictLevel.FAIL)
    return VerifierScore(verifier="physics_plausibility", score=max(0.0, 1.0 - penalty),
                         weight=cfg.verifier_weights.get("physics_plausibility", 0.15),
                         findings=findings)

@register("caption_coverage")
def _caption_coverage(program, scene, cfg, client) -> VerifierScore:
    implied = _verbs_in_text(scene.caption)
    present = {p.motion_type for prog in program.programs.values() for p in prog.phases}
    findings: list[Finding] = []
    if not implied:
        return VerifierScore(verifier="caption_coverage", score=1.0,
                             weight=cfg.verifier_weights.get("caption_coverage", 0.2),
                             findings=findings)
    covered = implied & present
    missing = implied - present
    score = len(covered) / len(implied)
    for verb in sorted(v.value for v in missing):
        findings.append(_finding("caption_coverage", VerdictLevel.WARN, "uncovered_action",
                                 f"the caption implies '{verb}' but no phase performs it"))
    return VerifierScore(verifier="caption_coverage", score=score,
                         weight=cfg.verifier_weights.get("caption_coverage", 0.2),
                         findings=findings)

def _verbs_in_text(text: str) -> set[MotionVerb]:
    verbs: set[MotionVerb] = set()
    for token in re.findall(r"[A-Za-z]+", text or ""):
        for form in _morph(token):
            v = coerce_verb(form)
            if v is not None and v is not MotionVerb.REST:
                verbs.add(v)
                break
    return verbs

def _morph(token: str) -> list[str]:
    t = token.lower()
    forms = [t]
    if t.endswith("ies") and len(t) > 4:
        forms.append(t[:-3] + "y")
    if t.endswith("es") and len(t) > 3:
        forms.append(t[:-2])
    if t.endswith("s") and len(t) > 2:
        forms.append(t[:-1])
    if t.endswith("ing") and len(t) > 5:
        forms.append(t[:-3])
        forms.append(t[:-3] + "e")
    if t.endswith("ed") and len(t) > 4:
        forms.append(t[:-2])
        forms.append(t[:-1])
    return forms

@register("temporal_consistency")
def _temporal(program, scene, cfg, client) -> VerifierScore:
    findings: list[Finding] = []
    for link in program.causal_links:
        effect = program.programs.get(link.effect_object)
        if effect is None:
            continue

        responders = [p for p in effect.phases if p.index >= link.effect_phase
                      and p.motion_type not in (MotionVerb.REST,)]
        if not responders:
            findings.append(_finding(
                "temporal_consistency", VerdictLevel.WARN, "no_response",
                f"{link.effect_object} does not respond to {link.cause_object}'s action",
                object=link.effect_object))
    penalty = 0.15 * sum(1 for f in findings)
    return VerifierScore(verifier="temporal_consistency", score=max(0.0, 1.0 - penalty),
                         weight=cfg.verifier_weights.get("temporal_consistency", 0.10),
                         findings=findings)

def _program_prose(program: MotionProgram) -> str:
    lines = []
    for name, prog in program.programs.items():
        steps = []
        for p in prog.phases:
            tgt = f" the {p.target}" if p.target else ""
            steps.append(f"{p.motion_type.value}{tgt}")
        lines.append(f"  {name}: " + " then ".join(steps))
    return "\n".join(lines)

def _neutral(name: str, cfg: MPGConfig) -> VerifierScore:
    return VerifierScore(verifier=name, score=1.0,
                         weight=cfg.verifier_weights.get(name, 0.15), findings=[])

@register("llm_critic")
def _llm_critic(program, scene, cfg, client) -> VerifierScore:
    if client is None or cfg.use_mock:
        return _neutral("llm_critic", cfg)
    from .program import _CriticVerdict

    system = (
        "You are a strict physics critic for a sketch animation plan. You are shown a "
        "scene and a proposed program of object motions. Find every physical or logical "
        "flaw: motion with no cause, an effect before its cause, an object passing through "
        "another, an action the scene cannot support. Be adversarial; assume the plan is "
        "wrong until it convinces you."
    )
    user = (
        f'Caption: "{scene.caption}"\n\n'
        f"{_scene_facts(scene)}\n\n"
        f"Proposed program:\n{_program_prose(program)}\n\n"
        "Judge it."
    )
    verdict = client.structured("critic", system, user, _CriticVerdict,
                                temperature=0.0, seed=13, fallback=None)
    if verdict is None:
        return _neutral("llm_critic", cfg)
    findings = [
        _finding("llm_critic", VerdictLevel.WARN, "critic_problem", msg)
        for msg in list(verdict.problems)[:6]
    ]
    return VerifierScore(verifier="llm_critic", score=float(min(max(verdict.overall_score, 0.0), 1.0)),
                         weight=cfg.verifier_weights.get("llm_critic", 0.15), findings=findings)

@register("vlm_consistency")
def _vlm_consistency(program, scene, cfg, client) -> VerifierScore:
    if client is None or cfg.use_mock or not scene.sketch:
        return _neutral("vlm_consistency", cfg)
    from .config import MPGConfig as _C
    from .program import _VLMConsistency

    image = None
    sketch_png = _C().data_dir / scene.sketch / f"{scene.sketch}.png"
    if sketch_png.exists():
        image = str(sketch_png)
    if image is None:
        return _neutral("vlm_consistency", cfg)

    system = (
        "You are shown a sketch and a plan describing how each drawn object will move. "
        "For the plan as a whole, judge whether the motions are consistent with what is "
        "actually visible in the sketch: the objects named exist, and the described "
        "interactions are geometrically possible given where they are drawn."
    )
    user = (
        f'Caption: "{scene.caption}"\n\nProposed program:\n{_program_prose(program)}\n\n'
        "Rate overall visual consistency from 0 to 1 and list anything the sketch does not support."
    )
    verdict = client.structured("vlm", system, user, _VLMConsistency,
                                image_path=image, temperature=0.0, seed=17, fallback=None)
    if verdict is None:
        return _neutral("vlm_consistency", cfg)
    findings = [
        _finding("vlm_consistency", VerdictLevel.WARN, "unsupported_by_sketch", msg)
        for msg in list(verdict.unsupported)[:6]
    ]
    return VerifierScore(verifier="vlm_consistency", score=float(min(max(verdict.overall, 0.0), 1.0)),
                         weight=cfg.verifier_weights.get("vlm_consistency", 0.10), findings=findings)

def _scene_facts(scene: SceneGraph) -> str:
    obj = ", ".join(scene.objects)
    surf = "; ".join(f"{s.id} ({s.kind.value}, {s.incline_deg:.0f} deg)" for s in scene.surfaces)
    rest = "; ".join(f"{r.src} on {r.dst}" for r in scene.relations if r.type == "rests_on")
    return f"Objects: {obj}.\nSurfaces: {surf or 'none'}.\nSupport: {rest or 'none'}."

def _structural_signature(program: MotionProgram) -> set[tuple]:
    return {
        (name, p.motion_type.value, p.dynamic_type.value)
        for name, prog in program.programs.items()
        for p in prog.phases
    }

def _agreement(programs: list[MotionProgram]) -> float:
    sigs = [_structural_signature(p) for p in programs]
    if len(sigs) < 2:
        return 1.0
    scores = []
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            union = sigs[i] | sigs[j]
            scores.append(len(sigs[i] & sigs[j]) / len(union) if union else 1.0)
    return sum(scores) / len(scores) if scores else 1.0

def verify_and_select(
    cfg: MPGConfig,
    scene: SceneGraph,
    candidates: list[MotionProgram],
    client: object | None = None,
) -> VerificationReport:

    active = [v for v in cfg.verifiers if v in VERIFIERS]
    reports: list[CandidateReport] = []

    for cand in candidates:
        scores = [VERIFIERS[v](cand, scene, cfg, client) for v in active]
        total_w = sum(s.weight for s in scores) or 1.0
        aggregate = sum(s.score * s.weight for s in scores) / total_w

        if any(f.level is VerdictLevel.FAIL for s in scores if s.verifier == "structural"
               for f in s.findings):
            aggregate *= 0.5
        reports.append(CandidateReport(sample_id=cand.sample_id, program=cand,
                                       scores=scores, aggregate=round(aggregate, 4)))

    reports.sort(key=lambda r: (-r.aggregate, r.sample_id))
    best = reports[0]
    runner_up = reports[1].aggregate if len(reports) > 1 else best.aggregate

    summary: dict[str, int] = {}
    for r in reports:
        for s in r.scores:
            for f in s.findings:
                summary[f.code] = summary.get(f.code, 0) + 1

    agreement = _agreement(candidates)
    return VerificationReport(
        sketch=scene.sketch, k=len(candidates), candidates=reports,
        selected_sample_id=best.sample_id,
        selection_margin=round(best.aggregate - runner_up, 4),
        agreement=round(agreement, 3),
        low_consensus=agreement < cfg.low_consensus_threshold,
        findings_summary=summary,
    )

def _all_phases(program: MotionProgram) -> list:
    return [p for prog in program.programs.values() for p in prog.phases]
