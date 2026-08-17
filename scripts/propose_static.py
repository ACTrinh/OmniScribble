"""Propose which semantic objects are immovable scenery, and write ``_static.txt``.

The declaration is what stops a scene free-falling as a block: surfaces are fitted
from strokes nothing dynamic claims, so a semantic map that names the ground must
also say the ground never moves. Writing that file by hand for twenty scenes is
tedious, so this proposes candidates from measured geometry.

The test is the one the fix actually cares about: run the pipeline's own surface
fitter over an object's strokes alone, and propose it when most of those strokes
fit a ground, ramp or wall. That is exactly the property that decides whether
declaring it static restores the surfaces the scene needs, so the proposal cannot
drift from what the pipeline will do with it. It also catches ramps, slopes and
curved tracks, which a bounding-box heuristic misses because a diagonal support
has a square box.

The name is never consulted: an object called ``surface`` that turns out to be a
ball is not proposed, and one called ``domino_1`` that is really the floor is.

The proposal is advisory. ``_static.txt`` is the source of truth; edit it.

Usage::

    python scripts/propose_static.py --data data_new            # report only
    python scripts/propose_static.py --data data_new --write    # write the files
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio
from mpg.perception.surfaces import extract_surfaces
from mpg.perception.svg_geometry import load_strokes
from pgmpo.config import PGConfig

COVERAGE_MIN = 0.6
"""Fraction of an object's strokes that must fit a support surface."""

SPAN_MIN = 0.4
"""Fraction of the canvas the fitted surfaces must span end to end.

Coverage alone is not enough: a taut string or a domino edge is a straight line
too, and fits a "wall" perfectly. What separates scenery from a straight object
is reach — a support is something other bodies travel along."""


def surface_coverage(
    cfg: PGConfig, strokes, ids: list[int]
) -> tuple[float, float, list[str]]:
    """How much of one object fits a support surface, how far it reaches, of what kind.

    The fitter is run on the object's strokes in isolation, which is what makes
    the answer independent of how the rest of the scene is segmented.
    """
    fitted = extract_surfaces(
        strokes, list(ids),
        linearity_min=cfg.linearity_min,
        flatness_max=cfg.flatness_max,
        min_segment_frac=cfg.min_segment_frac,
        collinear_eps_frac=cfg.collinear_eps_frac,
        collinear_merge_frac=cfg.collinear_merge_frac,
        ground_incline_max_deg=cfg.ground_incline_max_deg,
        wall_incline_min_deg=cfg.wall_incline_min_deg,
    )
    covered = {i for s in fitted for i in s.stroke_ids}
    kinds = sorted({s.kind.value for s in fitted})
    reach = max(
        (math.dist(s.p0_px, s.p1_px) for s in fitted), default=0.0
    ) / float(cfg.canvas_px[0])
    return len(covered) / max(len(ids), 1), reach, kinds


def propose(sketch: str, data_dir: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ``(proposed, all_names)`` for one sketch."""
    cfg = PGConfig(sketch=sketch, data_dir=data_dir, write=False)
    sem = cfg.path("_semantic.txt")
    if not sem.exists():
        return [], []

    assignment = {k: v for k, v in mio.parse_semantic(sem.read_text()).items() if v}
    strokes = load_strokes(cfg.path(".svg"), canvas=cfg.canvas_px,
                           samples=cfg.stroke_samples)

    out: list[tuple[str, str]] = []
    for name, ids in assignment.items():
        coverage, reach, kinds = surface_coverage(cfg, strokes, ids)
        if kinds and coverage >= COVERAGE_MIN and reach >= SPAN_MIN:
            out.append((
                name,
                f"{coverage:.0%} of its strokes fit a {'/'.join(kinds)}, "
                f"spanning {reach:.0%} of the canvas",
            ))
    return out, list(assignment)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data_new")
    p.add_argument("--write", action="store_true",
                   help="write <sketch>_static.txt; existing files are left alone")
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    args = p.parse_args(argv)

    data = BASE / args.data
    scenes = sorted(d.name for d in data.iterdir()
                    if d.is_dir() and (d / f"{d.name}_semantic.txt").exists())

    for scene in scenes:
        proposed, names = propose(scene, data)
        path = data / scene / f"{scene}_static.txt"
        existing = mio.parse_static(path.read_text()) if path.exists() else None

        marks = ", ".join(f"{n} ({why})" for n, why in proposed) or "none"
        print(f"{scene:<9} proposes: {marks}")
        if existing is not None and set(n for n, _ in proposed) != existing:
            print(f"{'':<9}   current {sorted(existing)} differs from the proposal")
        if not proposed:
            print(f"{'':<9}   no support-shaped object among {names}; "
                  "the sketch may simply not draw a floor")

        if args.write and proposed and (args.force or not path.exists()):
            path.write_text(mio.format_static([n for n, _ in proposed]) + "\n",
                            encoding="utf-8")
            print(f"{'':<9}   wrote {path.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
