"""PG-MPO — Physics-Grounded Motion Program Optimization.

An LLM plans motion semantics as an Executable Motion Graph; a deterministic
compiler lowers that graph into a Physics Constraint Graph; trajectories are
optimized in state space under those constraints; verification produces
structured constraint violations; and bounding boxes are only the final
projection.

Design: ``docs/PG-MPO-DESIGN.md``.
"""

from __future__ import annotations

from .config import PGConfig
from .contracts import (
    Constraint,
    FailureReport,
    MotionGraph,
    MotionPlan,
    SceneGraph,
    Schedule,
    StateTrajectory,
    ViolationReport,
    WorldState,
)
from .units import Camera

__all__ = [
    "PGConfig",
    "Camera",
    "SceneGraph",
    "MotionGraph",
    "Schedule",
    "Constraint",
    "WorldState",
    "StateTrajectory",
    "ViolationReport",
    "FailureReport",
    "MotionPlan",
]
