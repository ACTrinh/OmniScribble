from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio
from mpg.config import MPGConfig
from mpg.contracts import MotionProgram, TrajectoryProposal
from mpg.runner import run
from mpg.validate import validate

def _cfg(**kw):
    # use_mock keeps validation offline and deterministic. Without it the `art`
    # fixture validates through a live LLM client (runner._validate_stage builds
    # one whenever use_mock is False) while the tests below re-validate without
    # one, so the caption-consistency metric falls back to neutral and the
    # weighted final_score moves between two runs over identical boxes.
    base = dict(sketch="physic", write=False, mppi_device="cpu",
               mppi_samples=96, mppi_iters=20, seed=0, use_mock=True)
    base.update(kw)
    return MPGConfig(**base)

@pytest.fixture(scope="module")
def program():
    return MotionProgram.model_validate_json(
        (BASE / "tests" / "fixtures" / "physic_program.json").read_text()
    )

@pytest.fixture(scope="module")
def art(program):
    return run(_cfg(stop_after=8), program=program)

def test_new_trajectory_is_accepted(art):
    rep = art.validation
    assert rep is not None
    assert rep.accepted, f"final={rep.final_score}, notes={rep.notes}"
    for m in rep.metrics:
        if m.required:
            assert m.passed, f"required metric {m.name} failed: {m.raw}{m.unit}"

def test_legacy_trajectory_is_rejected(art):
    legacy = mio.read_traj_file(BASE / "tests" / "fixtures" / "physic_traj_legacy.txt")
    prop = TrajectoryProposal(
        sketch="physic",
        boxes_px={k: [list(b) for b in v] for k, v in legacy.items()},
        stage="init",
    )
    rep = validate(_cfg(), art.scene, art.program, art.timeline, art.geometry, prop)

    assert not rep.accepted
    assert not rep.metric("boundary").passed, "box reaches x=320 on a 256 canvas"
    assert not rep.metric("geometry").passed, "ball sinks through the ground"
    assert rep.final_score < art.validation.final_score

def test_diagnostics_are_specific_and_interpretable(art):
    legacy = mio.read_traj_file(BASE / "tests" / "fixtures" / "physic_traj_legacy.txt")
    prop = TrajectoryProposal(
        sketch="physic",
        boxes_px={k: [list(b) for b in v] for k, v in legacy.items()},
        stage="init",
    )
    rep = validate(_cfg(), art.scene, art.program, art.timeline, art.geometry, prop)

    boundary = rep.metric("boundary")
    assert boundary.diagnostics
    assert boundary.raw > 30.0 and boundary.unit == "px"
    assert any("canvas" in d.message for d in boundary.diagnostics)

    geometry = rep.metric("geometry")
    assert any("sinks" in d.message for d in geometry.diagnostics)
    assert geometry.raw > 5.0 and geometry.unit == "px"

def test_validator_is_independent_of_the_optimizer(art):
    plan = art.motion_plan
    prop = TrajectoryProposal(
        sketch="physic", boxes_px={k: [list(b) for b in v] for k, v in plan.items()},
        stage="optimized",
    )
    rep = validate(_cfg(), art.scene, art.program, art.timeline, art.geometry, prop)
    assert rep.final_score == pytest.approx(art.validation.final_score, abs=1e-6)

def test_validator_never_mutates_the_trajectory(art):
    before = art.motion_plan
    snapshot = {k: [list(b) for b in v] for k, v in before.items()}
    prop = TrajectoryProposal(
        sketch="physic", boxes_px={k: [list(b) for b in v] for k, v in before.items()},
        stage="optimized",
    )
    validate(_cfg(), art.scene, art.program, art.timeline, art.geometry, prop)
    assert {k: [list(b) for b in v] for k, v in prop.boxes_px.items()} == snapshot

def test_report_re_detects_the_contact_event(art):
    events = art.validation.detected_events
    contacts = [e for e in events if e.kind.value == "contact"]
    assert contacts, "the ball->box contact should be re-detected from the trajectory"
    assert 4 <= contacts[0].t_nominal <= 12
