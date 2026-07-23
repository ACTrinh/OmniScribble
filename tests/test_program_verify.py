from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio
from mpg.config import MPGConfig
from mpg.contracts import (
    CausalLink,
    MotionPhase,
    MotionProgram,
    ObjectProgram,
    SceneGraph,
    SceneObject,
    SceneRelation,
    SupportSurface,
)
from mpg.scene import build_scene_graph
from mpg.types import DynamicType, MotionVerb
from mpg.verify import _verbs_in_text, verify_and_select

def _scene():
    return SceneGraph(
        sketch="physic",
        objects={
            "ball": SceneObject(name="ball", bbox_px=[49, 43, 29, 26], centroid_px=[63, 56]),
            "box": SceneObject(name="box", bbox_px=[152, 148, 34, 34], centroid_px=[169, 165]),
        },
        surfaces=[
            SupportSurface(id="surf_0", p0_px=[1, 2], p1_px=[144, 181], length_px=229,
                           incline_deg=51.5, normal_px=[0.78, -0.62], downhill_px=[0.62, 0.78],
                           kind="ramp"),
            SupportSurface(id="surf_1", p0_px=[146, 181], p1_px=[253, 179], length_px=107,
                           incline_deg=1.0, normal_px=[0, -1], downhill_px=[1, 0], kind="ground"),
        ],
        relations=[
            SceneRelation(type="rests_on", src="ball", dst="surf_0"),
            SceneRelation(type="rests_on", src="box", dst="surf_1"),
        ],
        caption="A ball rolls down the ramp, strikes the box and pushes it before both stop.",
    )

def _full_program(sample_id=0):
    return MotionProgram(
        sketch="physic",
        caption=_scene().caption,
        programs={
            "ball": ObjectProgram(object="ball", phases=[
                MotionPhase(index=0, motion_type=MotionVerb.ROLL, dynamic_type=DynamicType.CONSTRAINED),
                MotionPhase(index=1, motion_type=MotionVerb.COLLIDE, dynamic_type=DynamicType.PASSIVE, target="box"),
                MotionPhase(index=2, motion_type=MotionVerb.PUSH, dynamic_type=DynamicType.CONSTRAINED, target="box"),
                MotionPhase(index=3, motion_type=MotionVerb.STOP, dynamic_type=DynamicType.PASSIVE),
            ]),
            "box": ObjectProgram(object="box", phases=[
                MotionPhase(index=0, motion_type=MotionVerb.REST, dynamic_type=DynamicType.PASSIVE),
                MotionPhase(index=1, motion_type=MotionVerb.PUSH, dynamic_type=DynamicType.CONSTRAINED),
                MotionPhase(index=2, motion_type=MotionVerb.STOP, dynamic_type=DynamicType.PASSIVE),
            ]),
        },
        causal_links=[CausalLink(cause_object="ball", cause_phase=1, effect_object="box",
                                 effect_phase=1, relation="transfers_momentum")],
        sample_id=sample_id,
    )

def _truncated_program(sample_id=1):
    return MotionProgram(
        sketch="physic",
        caption=_scene().caption,
        programs={
            "ball": ObjectProgram(object="ball", phases=[
                MotionPhase(index=0, motion_type=MotionVerb.ROLL, dynamic_type=DynamicType.CONSTRAINED)]),
            "box": ObjectProgram(object="box", phases=[
                MotionPhase(index=0, motion_type=MotionVerb.REST, dynamic_type=DynamicType.PASSIVE)]),
        },
        sample_id=sample_id,
    )

@pytest.mark.parametrize("caption,expected", [
    ("A ball rolls down and strikes the box, pushing it, then stops.",
     {MotionVerb.ROLL, MotionVerb.COLLIDE, MotionVerb.PUSH, MotionVerb.STOP}),
    ("The butterfly flutters toward the flower and hovers.",
     {MotionVerb.FLY, MotionVerb.HOVER}),
    ("The pendulum swings back and forth.", {MotionVerb.SWING}),
])
def test_caption_verb_extraction_handles_inflections(caption, expected):
    assert _verbs_in_text(caption) == expected

def test_full_program_beats_truncated_on_caption_coverage():
    cfg = MPGConfig(sketch="physic", use_mock=True)
    scene = _scene()
    rep = verify_and_select(cfg, scene, [_truncated_program(0), _full_program(1)])
    assert rep.selected_sample_id == 1
    assert rep.program.programs["ball"].phases[-1].motion_type is MotionVerb.STOP
    assert rep.selection_margin > 0

def test_unlicensed_passive_motion_is_penalized():
    cfg = MPGConfig(sketch="physic", use_mock=True)
    scene = _scene()
    bad = MotionProgram(
        sketch="physic", caption=scene.caption,
        programs={
            "ball": ObjectProgram(object="ball", phases=[
                MotionPhase(index=0, motion_type=MotionVerb.ROLL, dynamic_type=DynamicType.CONSTRAINED)]),
            "box": ObjectProgram(object="box", phases=[
                MotionPhase(index=0, motion_type=MotionVerb.SLIDE, dynamic_type=DynamicType.PASSIVE)]),
        },
        sample_id=0,
    )
    rep = verify_and_select(cfg, scene, [bad])
    physics = next(s for s in rep.candidates[0].scores if s.verifier == "physics_plausibility")
    assert physics.score < 1.0
    assert any(f.code == "unlicensed_passive_motion" for f in physics.findings)

def test_causal_cycle_is_flagged():
    cfg = MPGConfig(sketch="physic", use_mock=True)
    scene = _scene()
    prog = _full_program()
    prog.causal_links.append(CausalLink(cause_object="box", cause_phase=1, effect_object="ball",
                                        effect_phase=0, relation="triggers"))
    rep = verify_and_select(cfg, scene, [prog])
    structural = next(s for s in rep.candidates[0].scores if s.verifier == "structural")
    assert any(f.code == "causal_cycle" for f in structural.findings)

def test_synthesize_offline_uses_geometry_fallback():
    sem = mio.parse_semantic((BASE / "data" / "physic" / "physic_semantic.txt").read_text())
    cfg = MPGConfig(sketch="physic", use_mock=True)
    scene = build_scene_graph(cfg, sem, caption="a ball rolls down a ramp")
    from mpg.program import synthesize_program

    prog = synthesize_program(cfg, scene)
    assert set(prog.programs) == {"ball", "box"}
    assert prog.programs["ball"].phases[0].motion_type is MotionVerb.ROLL
    assert prog.programs["box"].phases[0].motion_type is MotionVerb.REST

def test_program_schema_forbids_coordinates_structurally():
    from mpg.program import _LLMPhase

    props = _LLMPhase.model_json_schema()["properties"]
    numeric = {k for k, v in props.items()
               if v.get("type") in ("number", "integer")}
    assert numeric <= {"relative_duration", "priority"}

def test_llm_verifiers_are_neutral_offline():
    from mpg.verify import _llm_critic, _vlm_consistency

    cfg = MPGConfig(sketch="physic", use_mock=True)
    scene = _scene()
    prog = _full_program()
    for fn, name in [(_llm_critic, "llm_critic"), (_vlm_consistency, "vlm_consistency")]:
        s = fn(prog, scene, cfg, client=None)
        assert s.score == 1.0 and not s.findings, name

def test_all_six_verifiers_registered():
    from mpg.verify import VERIFIERS

    assert {"structural", "scene_graph_consistency", "physics_plausibility",
            "temporal_consistency", "caption_coverage", "llm_critic",
            "vlm_consistency"} <= set(VERIFIERS)

def test_caption_consistency_metric_present_and_neutral_offline():
    from mpg.contracts import TrajectoryProposal
    from mpg.runner import run

    cfg = MPGConfig(sketch="physic", stop_after=8, write=False, mppi_device="cpu",
                    mppi_samples=64, mppi_iters=12, use_mock=True,
                    caption="a ball rolls down a ramp")
    prog = _full_program()
    prog.caption = "a ball rolls down a ramp"
    art = run(cfg, program=prog)
    m = art.validation.metric("caption_consistency")
    assert m is not None and m.score == 1.0

def test_trajectory_description_is_readable():
    from mpg.validate import _describe_trajectory

    plan = {
        "ball": [[float(i) * 5, float(i) * 5, 20, 20] for i in range(20)],
        "box": [[150.0, 150.0, 30, 30]] * 20,
    }
    text = _describe_trajectory(plan, unit=30.0)
    assert "ball" in text and "box" in text
    assert "down-right" in text and "still" in text
