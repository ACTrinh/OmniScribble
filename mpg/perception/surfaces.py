"""Support-surface extraction: ground, ramps, walls and rails from strokes.

This is the module that makes physically-grounded motion possible at all. The
old pipeline had no idea where the ground was, which is why its ball could end
up 34 px below it. Here the ground is simply a line fitted to strokes that no
object claimed.

Nothing in this file looks at an object's name or category. A surface is
classified purely by its inclination, and an object rests on a surface purely by
distance. That is the whole point: a ramp is a ramp because of its angle, not
because the caption said "ramp".
"""
from __future__ import annotations

import numpy as np

from ..contracts import SupportSurface
from ..types import SurfaceKind
from .svg_geometry import LineFit, Strokes, cluster_collinear, merge_cluster, straight_stroke_fits


def classify(incline_deg: float, ground_max: float, wall_min: float) -> SurfaceKind:
    """Surface kind from inclination alone."""
    if incline_deg <= ground_max:
        return SurfaceKind.GROUND
    if incline_deg >= wall_min:
        return SurfaceKind.WALL
    return SurfaceKind.RAMP


def _orient(
    fit: LineFit, ink_centroid: tuple[float, float], wall_min_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (normal, downhill) unit vectors with meaningful orientation.

    The normal marks the *supporting* side: the side an object can rest on.

    For anything that is not near-vertical this is the side gravity presses an
    object against, i.e. upward (-y in image coordinates). An earlier version
    pointed the normal away from the bulk of the ink, which is wrong for exactly
    the case that matters most: a floor has most of the scene's ink above it, so
    "away from the ink" aims the normal *into* the ground.

    Near-vertical surfaces have no gravitational preference -- nothing rests on
    a wall -- so there the away-from-ink rule is retained to pick the open side.

    Downhill always points toward increasing y, which is where gravity takes
    things along the surface.
    """
    d = fit.direction
    n = np.array([-d[1], d[0]], dtype=np.float64)

    if fit.incline_deg >= wall_min_deg:
        mid = 0.5 * (fit.p0 + fit.p1)
        to_ink = np.asarray(ink_centroid, dtype=np.float64) - mid
        if float(n @ to_ink) > 0:
            n = -n
    elif n[1] > 0:
        n = -n  # image y grows downward, so the supporting side is -y

    downhill = d if d[1] >= 0 else -d
    return n, downhill


def extract_surfaces(
    strokes: Strokes,
    candidate_ids: list[int],
    *,
    linearity_min: float = 0.90,
    flatness_max: float = 0.025,
    min_segment_frac: float = 0.06,
    collinear_eps_frac: float = 0.05,
    collinear_merge_frac: float = 0.18,
    ground_incline_max_deg: float = 15.0,
    wall_incline_min_deg: float = 75.0,
    owner: dict[int, str] | None = None,
) -> list[SupportSurface]:
    """Fit support surfaces to the given strokes.

    ``candidate_ids`` should normally be the strokes *not* assigned to any
    object; those are where the scene's structure lives. ``owner`` optionally
    maps stroke id -> object name, so a surface that is itself a drawn object
    (a skateboard deck, a table top) can be linked back to it.
    """
    canvas_w = float(strokes.canvas[0])

    # Admit a stroke on *shape* quality alone, with only a noise floor on length.
    # Filtering short strokes here would be self-defeating: a ground line drawn
    # as ten short dashes (as in physic7) has no individually long fragment, and
    # the whole purpose of clustering is to reassemble exactly that. Length is
    # judged after merging instead.
    fits = straight_stroke_fits(
        strokes,
        candidate_ids,
        linearity_min=linearity_min,
        flatness_max=flatness_max,
        min_length=max(2.0, 0.01 * canvas_w),
    )
    if not fits:
        return []

    clusters = cluster_collinear(
        fits, canvas_w, eps_frac=collinear_eps_frac, merge_frac=collinear_merge_frac
    )
    ink = strokes.ink_centroid()
    min_surface_len = min_segment_frac * canvas_w

    surfaces: list[SupportSurface] = []
    kept = []
    for cluster in clusters:
        merged = merge_cluster(strokes, cluster)
        if merged.length >= min_surface_len:
            kept.append(merged)

    for idx, merged in enumerate(sorted(kept, key=lambda f: -f.length)):
        n, downhill = _orient(merged, ink, wall_incline_min_deg)
        kind = classify(merged.incline_deg, ground_incline_max_deg, wall_incline_min_deg)

        is_object = None
        if owner:
            names = {owner[i] for i in merged.stroke_ids if i in owner}
            if len(names) == 1:
                is_object = names.pop()

        surfaces.append(
            SupportSurface(
                id=f"surf_{idx}",
                p0_px=[float(merged.p0[0]), float(merged.p0[1])],
                p1_px=[float(merged.p1[0]), float(merged.p1[1])],
                length_px=float(merged.length),
                incline_deg=float(merged.incline_deg),
                normal_px=[float(n[0]), float(n[1])],
                downhill_px=[float(downhill[0]), float(downhill[1])],
                kind=kind,
                stroke_ids=sorted(merged.stroke_ids),
                is_object=is_object,
            )
        )
    return surfaces


def point_to_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Distance from ``p`` to segment ``ab``, and the clamped parameter along it."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab))), t


def surface_gap(box: list[float], surface: SupportSurface) -> float:
    """Clearance between a box and a surface, measured along the surface normal.

    This is the separation of an axis-aligned box from a line: the perpendicular
    distance from the box centre, less the box's half-extent projected onto the
    normal. Zero means touching, negative means overlapping.

    Measuring *along the normal* rather than vertically from the box's bottom
    edge matters as soon as a surface is inclined. A round object resting
    perfectly on a slope of angle t still shows a vertical bbox gap of about
    r*(1/cos t - 1) -- on physic's 51.5 degree ramp that is 11 px for the ball,
    enough for a naive vertical test to call a resting object airborne and deny
    it the rail it should roll along.
    """
    x, y, w, h = box
    centre = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float64)
    n = np.asarray(surface.normal_px, dtype=np.float64)
    p0 = np.asarray(surface.p0_px, dtype=np.float64)

    signed = float((centre - p0) @ n)
    half_extent = 0.5 * (abs(n[0]) * w + abs(n[1]) * h)
    return signed - half_extent


def find_support(
    box: list[float],
    surfaces: list[SupportSurface],
    *,
    max_gap_frac: float = 1.2,
    canvas_h: float = 256.0,
    unit_px: float = 40.0,
) -> tuple[SupportSurface | None, float]:
    """Which surface an object is supported by, and its clearance in pixels.

    An object qualifies if it lies on the surface's supporting side, projects
    onto the segment's extent (so a floor twenty pixels to the left does not
    claim it), and is close enough for the contact to be plausible. Among the
    candidates the nearest wins.

    Purely geometric -- no object name or category is consulted.
    """
    x, y, w, h = box
    centre = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float64)
    limit = max_gap_frac * unit_px

    scored: list[tuple[int, float, SupportSurface]] = []
    for s in surfaces:
        p0, p1 = np.asarray(s.p0_px), np.asarray(s.p1_px)
        axis = p1 - p0
        span = float(np.linalg.norm(axis))
        if span < 1e-9:
            continue

        gap = surface_gap(box, s)
        if gap > limit or gap < -0.5 * min(w, h):
            continue  # too far, or deeply intersecting rather than resting

        t = float((centre - p0) @ (axis / span))
        overhang = 0.5 * max(w, h)
        if not (-overhang <= t <= span + overhang):
            continue

        # Rank on two independent questions, because where surfaces meet they
        # disagree and nearest-gap alone picks wrong. At the foot of a ramp a
        # rolling object slightly *penetrates* the ramp while merely *clearing*
        # the ground; nearest-gap keeps it on the ramp and it carries on down
        # the slope and off the canvas.
        #
        #   supported -- is the object on the surface's free side? You rest on
        #                something, not inside it, so a small penetration
        #                tolerance covers hand-drawn overlap and no more.
        #   contained -- does it sit over the segment, or past its end?
        supported = gap >= -0.1 * unit_px
        contained = 0.0 <= t <= span
        tier = (0 if contained else 2) + (0 if supported else 1)

        scored.append((tier, abs(gap), s))

    if not scored:
        return None, float("inf")

    _, _, surface = min(scored, key=lambda item: (item[0], item[1]))
    return surface, surface_gap(box, surface)
