
from __future__ import annotations

import numpy as np

from ..contracts import SupportSurface
from ..types import SurfaceKind
from .svg_geometry import LineFit, Strokes, cluster_collinear, merge_cluster, straight_stroke_fits

def classify(incline_deg: float, ground_max: float, wall_min: float) -> SurfaceKind:

    if incline_deg <= ground_max:
        return SurfaceKind.GROUND
    if incline_deg >= wall_min:
        return SurfaceKind.WALL
    return SurfaceKind.RAMP

def _orient(
    fit: LineFit, ink_centroid: tuple[float, float], wall_min_deg: float
) -> tuple[np.ndarray, np.ndarray]:

    d = fit.direction
    n = np.array([-d[1], d[0]], dtype=np.float64)

    if fit.incline_deg >= wall_min_deg:
        mid = 0.5 * (fit.p0 + fit.p1)
        to_ink = np.asarray(ink_centroid, dtype=np.float64) - mid
        if float(n @ to_ink) > 0:
            n = -n
    elif n[1] > 0:
        n = -n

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

    canvas_w = float(strokes.canvas[0])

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

    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab))), t

def surface_gap(box: list[float], surface: SupportSurface) -> float:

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
            continue

        t = float((centre - p0) @ (axis / span))
        overhang = 0.5 * max(w, h)
        if not (-overhang <= t <= span + overhang):
            continue

        supported = gap >= -0.1 * unit_px
        contained = 0.0 <= t <= span
        tier = (0 if contained else 2) + (0 if supported else 1)

        scored.append((tier, abs(gap), s))

    if not scored:
        return None, float("inf")

    _, _, surface = min(scored, key=lambda item: (item[0], item[1]))
    return surface, surface_gap(box, surface)
