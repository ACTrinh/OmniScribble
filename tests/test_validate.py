"""M4 gate: validation accepts the new trajectory and rejects the legacy one.

The discriminating test of a validator is not that it likes good output but that
it *rejects* known-bad output for the right, interpretable reasons. The legacy
`physic_traj.txt` is that known-bad case.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio  # noqa: E402
from mpg.config import MPGConfig  # noqa: E402
from mpg.contracts import MotionProgram, TrajectoryProposal  # noqa: E402
from mpg.runner import run  # noqa: E402
from mpg.validate import validate  # noqa: E402


def _cfg(**kw):
    base = dict(sketch="physic", write=False, mppi_device="cpu",
               mppi_samples=96, mppi_iters=20, seed=0)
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
    """The whole point: a validator that scores the legacy file well is broken."""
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
    # The measurement is reported in pixels, not as a bare pass/fail.
    assert boundary.raw > 30.0 and boundary.unit == "px"
    assert any("canvas" in d.message for d in boundary.diagnostics)

    geometry = rep.metric("geometry")
    assert any("into its support" in d.message for d in geometry.diagnostics)


def test_validator_is_independent_of_the_optimizer(art):
    """Re-validating from the written trajectory alone reproduces the score.

    Validation must depend only on the trajectory, program and geometry -- never
    on optimizer state -- so it can contradict the optimizer when it is wrong.
    """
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
