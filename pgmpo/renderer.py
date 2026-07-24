"""Presentation — GIF output and the constraint-violation overlay.

This module has no physical meaning; it exists to make the pipeline's output and,
crucially, its *violation report* legible. The headline figure it produces is the
constraint overlay: each violated constraint drawn on the frame it fails,
colour-keyed by severity, so a reader can see the system's own account of what is
wrong with a trajectory. That figure is the paper's explainability evidence.

It projects world-space states to pixel boxes through :mod:`pgmpo.bbox_projection`
— the one place a pixel is allowed — and draws with Pillow. It imports no physics,
no optimizer and no ``torch``; the real stroke-accurate render (``animate.py``,
via pydiffvg) is a separate, heavier path that consumes the same ``_traj.txt``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import bbox_projection
from .config import PGConfig
from .contracts import SceneGraph, StateTrajectory, ViolationReport
from .types import Status

__all__ = ["render_boxes", "render_overlay", "frames_for"]

# object colours, RGB
_PALETTE = [
    (220, 40, 40), (40, 120, 220), (30, 170, 80), (200, 140, 20),
    (150, 60, 200), (0, 150, 150), (200, 80, 140), (120, 120, 40),
]


def frames_for(
    trajectory: StateTrajectory, scene: SceneGraph, cfg: PGConfig
) -> list[np.ndarray]:
    """Project a trajectory to a list of RGB frames with per-object boxes.

    Args:
        trajectory: The world-space states to draw.
        scene: Supplies the camera, polygons and drawn boxes.
        cfg: Supplies the canvas size and projection mode.

    Returns:
        One ``(H, W, 3)`` uint8 array per frame.
    """
    from PIL import Image, ImageDraw

    plan = bbox_projection.project(trajectory, scene, cfg=cfg)
    w, h = int(cfg.canvas_px[0]), int(cfg.canvas_px[1])
    order = sorted(plan)
    frames: list[np.ndarray] = []

    for t in range(cfg.num_frames):
        img = Image.new("RGB", (w, h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for k, name in enumerate(order):
            x, y, bw, bh = plan[name][min(t, len(plan[name]) - 1)]
            colour = _PALETTE[k % len(_PALETTE)]
            d.rectangle([x, y, x + bw, y + bh], outline=colour, width=2)
            d.text((x + 1, max(0, y - 9)), name, fill=colour)
        d.text((4, 4), f"frame {t}", fill=(0, 0, 0))
        frames.append(np.asarray(img))
    return frames


def render_boxes(
    trajectory: StateTrajectory, scene: SceneGraph, out: Path, cfg: PGConfig
) -> Path:
    """Write a plain bounding-box animation of a trajectory to a GIF.

    Args:
        trajectory: The states to draw.
        scene: The scene they live in.
        out: Destination GIF path.
        cfg: Run configuration.

    Returns:
        The path written.
    """
    import imageio.v2 as imageio

    frames = frames_for(trajectory, scene, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=0.12, loop=0)
    return out


def render_overlay(
    trajectory: StateTrajectory,
    scene: SceneGraph,
    report: ViolationReport,
    out: Path,
    cfg: PGConfig,
) -> Path:
    """Write the constraint-violation overlay — the explainability figure.

    Each failing constraint is drawn on the frames it fails, at the position of
    the object it scopes, colour-keyed from amber (a warning) to red (a hard
    failure) by severity, and labelled with the constraint kind. A reader sees
    the system's own account of what is wrong and where, tied to the primitive
    that produced it.

    Args:
        trajectory: The trajectory being explained.
        scene: The scene, for projection.
        report: The violations to draw.
        out: Destination GIF path.
        cfg: Run configuration.

    Returns:
        The path written.
    """
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    frames = frames_for(trajectory, scene, cfg)
    plan = bbox_projection.project(trajectory, scene, cfg=cfg)

    # index the failing violations by the frames they touch
    by_frame: dict[int, list] = {}
    for v in report.violations:
        if v.status is Status.PASS:
            continue
        for f in v.frames or [v.worst_frame]:
            by_frame.setdefault(f, []).append(v)

    out_frames: list[np.ndarray] = []
    for t, base in enumerate(frames):
        img = Image.fromarray(base).copy()
        d = ImageDraw.Draw(img)
        row = 16
        for v in by_frame.get(t, []):
            colour = _severity_colour(v.severity)
            name = v.scope[0] if v.scope else None
            if name and name in plan:
                x, y, bw, bh = plan[name][min(t, len(plan[name]) - 1)]
                d.rectangle([x - 2, y - 2, x + bw + 2, y + bh + 2], outline=colour, width=2)
            d.text((4, row), f"{v.constraint.value} {v.severity:.2f}", fill=colour)
            row += 11
        out_frames.append(np.asarray(img))

    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, out_frames, duration=0.16, loop=0)
    return out


def _severity_colour(severity: float) -> tuple[int, int, int]:
    """Amber at low severity through to red at high severity."""
    s = float(min(1.0, max(0.0, severity)))
    return (int(200 + 55 * s), int(160 * (1.0 - s)), 20)
