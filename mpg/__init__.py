"""Motion Program Guided Trajectory generation.

Sketch + caption in, ``{object_name: [[x, y, w, h], ...]}`` out. The reasoning
happens in eight stages, each with one responsibility and a typed contract at its
boundary:

    1. scene        Scene Understanding    -> SceneGraph
    2. program      LLM Motion Program     -> MotionProgram   (no coordinates)
    3. verify       Program Verification   -> VerificationReport
    4. temporal     Temporal Calibration   -> Timeline
    5. geometry     Geometry Grounding     -> GeometryConstraints
    6. initialize   Trajectory Init        -> TrajectoryProposal(stage="init")
    7. optimize     Trajectory Optimization-> TrajectoryProposal(stage="optimized")
    8. validate     Trajectory Validation  -> ValidationReport

The division of labour, which the stages are written to respect strictly: the
LLM reasons about semantics, optimization does mathematics, geometry supplies
constraints, validation judges. Optimization never invents semantics; geometry
never infers intent; nothing anywhere branches on an object's name.
"""
from __future__ import annotations

from .config import MPGConfig
from .contracts import (
    GeometryConstraints,
    MotionProgram,
    SceneGraph,
    Timeline,
    TrajectoryProposal,
    ValidationReport,
)

__all__ = [
    "MPGConfig",
    "SceneGraph",
    "MotionProgram",
    "Timeline",
    "GeometryConstraints",
    "TrajectoryProposal",
    "ValidationReport",
]
