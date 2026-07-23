"""M3 gate: the MPPI optimizer refines without breaking hard constraints.

Runs on CPU with a small sample budget so it is fast and deterministic in CI;
the production path uses the GPU and a larger budget.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg.config import MPGConfig  # noqa: E402
from mpg.contracts import MotionProgram, box_gap  # noqa: E402
from mpg.runner import run  # noqa: E402

GROUND_Y = 181.0


def _cfg(**kw):
    base = dict(sketch="physic", stop_after=7, write=False,
               mppi_device="cpu", mppi_samples=96, mppi_iters=20, seed=0)
    base.update(kw)
    return MPGConfig(**base)


@pytest.fixture(scope="module")
def program():
    return MotionProgram.model_validate_json(
        (BASE / "tests" / "fixtures" / "physic_program.json").read_text()
    )


@pytest.fixture(scope="module")
def optimized(program):
    return run(_cfg(), program=program)


def test_optimizer_ran_and_lowered_cost(optimized):
    p = optimized.proposal
    assert p.stage == "optimized"
    assert p.meta["cost_after"] <= p.meta["cost_before"] + 1e-9


def test_sizes_stay_frozen_without_a_deform_phase(optimized):
    """The structural guard against shrink-to-satisfy: no size variable exists."""
    for name, frames in optimized.motion_plan.items():
        sizes = {(round(b[2], 3), round(b[3], 3)) for b in frames}
        assert len(sizes) == 1, f"{name} changed size"


def test_nothing_leaves_the_canvas(optimized):
    for name, frames in optimized.motion_plan.items():
        a = np.array(frames)
        assert a[:, 0].min() >= -1.0 and (a[:, 0] + a[:, 2]).max() <= 257.0, name


def test_objects_rest_on_the_ground_not_through_it(optimized):
    """M2 tolerated 15px of overshoot; the optimizer must drive it near zero."""
    plan = optimized.motion_plan
    worst = max(max(b[1] + b[3] for b in frames) for frames in plan.values())
    assert worst <= GROUND_Y + 3.0, f"{worst - GROUND_Y:.1f}px below ground"


def test_causal_order_survives_optimization(optimized):
    """No effect before its cause -- a hard projection, not a soft penalty."""
    ball = np.array(optimized.motion_plan["ball"])
    box = np.array(optimized.motion_plan["box"])
    gaps = [box_gap(list(ball[t]), list(box[t])) for t in range(20)]
    contact = next(t for t, g in enumerate(gaps) if g <= 3.0)
    pre = np.abs(box[:contact, 0] - box[0, 0]).max()
    assert pre < 0.05, f"box moved {pre:.3f}px before contact at frame {contact}"


def test_frame_zero_is_pinned(optimized, program):
    """Optimization must not move the objects off their drawn starting boxes."""
    init = run(_cfg(stop_after=6), program=program).motion_plan
    for name, frames in optimized.motion_plan.items():
        assert frames[0] == pytest.approx(init[name][0], abs=1e-3), name


def test_optimizer_is_idempotent_on_a_good_trajectory(program):
    """Re-optimizing an already-optimized trajectory barely moves it.

    The property the sibling project demonstrated on butterfly: the layer must
    not distort a trajectory that already needs no correction. Guards against a
    cost whose minimum is somewhere other than where a good trajectory sits.
    """
    once = run(_cfg(), program=program)

    # Feed the optimized result back in as the initial proposal.
    from mpg.optimize import optimize

    twice = optimize(
        _cfg(), once.scene, once.program, once.timeline, once.geometry, once.proposal
    )
    for name in once.motion_plan:
        a = np.array(once.motion_plan[name])
        b = np.array(twice.to_motion_plan()[name])
        drift = np.abs(a - b).max()
        assert drift < 4.0, f"{name} moved {drift:.1f}px on a no-op re-run"


def test_determinism(program):
    """Same seed, same result -- torch.Generator is seeded."""
    a = run(_cfg(seed=7), program=program).motion_plan
    b = run(_cfg(seed=7), program=program).motion_plan
    for name in a:
        assert np.allclose(np.array(a[name]), np.array(b[name]), atol=1e-4)
