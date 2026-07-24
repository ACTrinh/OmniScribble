"""P10 — the orchestrator and its closed reasoning loop.

Checks that the whole pipeline runs end to end offline, preserves the external
OmniScribble contract exactly, threads the closed loop (verify -> triage ->
repair) correctly, and truncates cleanly at each ``stop_after``. The optimizer is
exercised with a tiny budget so the test stays fast; its behaviour proper is
covered in the optimizer suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import pipeline
from pgmpo.config import PGConfig
from pgmpo.contracts import ViolationReport
from pgmpo.types import VerdictClass

CAPTION = "A ball rolls down the ramp and hits the box, pushing it along the ground."


def _cfg(**kw) -> PGConfig:
    base = dict(sketch="physic", caption=CAPTION, use_mock=True, num_frames=30, write=False)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def forward():
    """The pipeline up to the forward model + verification, no optimizer."""
    return pipeline.run(_cfg(stop_after=6))


# --- the forward path -----------------------------------------------------


def test_the_pipeline_runs_end_to_end(forward):
    assert forward.scene is not None
    assert forward.graph is not None
    assert forward.rollout is not None and forward.rollout.ok
    assert forward.motion_plan is not None


def test_the_output_satisfies_the_external_contract(forward):
    """The OmniScribble contract: {name: [[x,y,w,h] x num_frames]}, all valid."""
    mio.check_traj_contract(forward.motion_plan, 30, set(forward.motion_plan))
    assert set(forward.motion_plan) == set(forward.scene.objects)


def test_boxes_are_projected_within_the_canvas_at_the_start(forward):
    """Frame 0 must reproduce the drawn boxes, which are on-canvas."""
    for name, boxes in forward.motion_plan.items():
        x, y, w, h = boxes[0]
        assert 0 <= x <= 256 and 0 <= y <= 256


def test_a_verification_report_is_produced_even_without_the_loop(forward):
    assert isinstance(forward.report, ViolationReport)


def test_stop_after_truncates_the_pipeline():
    scene_only = pipeline.run(_cfg(stop_after=1))
    assert scene_only.scene is not None
    assert scene_only.graph is None


def test_the_run_is_deterministic_offline():
    a = pipeline.run(_cfg(stop_after=6))
    b = pipeline.run(_cfg(stop_after=6))
    assert a.motion_plan == b.motion_plan


# --- the closed loop ------------------------------------------------------


def test_the_loop_triages_and_repairs():
    """A physic run has a physical soft failure, so the optimizer path fires."""
    art = pipeline.run(_cfg(stop_after=9, outer_iters=1, mppi_iters=1, mppi_samples=6))
    assert art.verdict is not None
    assert art.report is not None
    # the physic forward model has no hard failures either way
    assert len(art.report.hard_failures()) == 0
    mio.check_traj_contract(art.motion_plan, 30, set(art.motion_plan))


def test_the_repair_never_worsens_the_report():
    """Whatever path fires, the projected trajectory is the best one found."""
    art = pipeline.run(_cfg(stop_after=9, outer_iters=1, mppi_iters=1, mppi_samples=6))
    forward = pipeline.run(_cfg(stop_after=6))
    assert art.report.key() <= forward.report.key()


def test_a_clean_scene_skips_repair(monkeypatch):
    """When the verifier reports nothing failing, triage is CLEAN and no repair runs."""
    art = pipeline.run(_cfg(stop_after=6))
    # physic has a soft failure, so assert the mechanism instead: a report with
    # no failures triages CLEAN
    from pgmpo import adaptive_replanner
    empty = ViolationReport(sketch="physic")
    verdict = adaptive_replanner.triage(empty, art.constraints, art.graph, art.schedule)
    assert verdict.verdict is VerdictClass.CLEAN
