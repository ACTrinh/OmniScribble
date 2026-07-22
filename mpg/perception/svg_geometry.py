"""Geometry from SVG strokes — the pipeline's most reliable source of truth.

The sketches are vector art, so the ramp, the ground and the rails are *exactly*
known: they are the stroke control points. Fitting lines to them beats running a
detector trained on natural photographs over a white line drawing, and it needs
no GPU, no network and no API key.

The key observation this module is built on: **the strokes that no object claims
are the support geometry.** On ``physic``, the strokes absent from
``_semantic.txt`` are precisely the ground and the ramp. The existing pipeline
throws that information away -- ``auto_pipeline.py::assign_strokes_to_bboxes``
force-assigns every stray stroke to its nearest object via a centroid fallback --
which is why nothing downstream could ever know where the ground was.

Stroke parsing is reimplemented here rather than imported from
``auto_pipeline.read_svg``: that module constructs a Gemini client at import
time, so importing it raises without an API key. Geometry must work offline.

**Coordinate scale.** The existing code divides stroke coordinates by 4, assuming
a 1024-space viewBox. That is wrong for this data: every ``data/*/*.svg`` declares
``width="256" height="256"`` and its path coordinates measure 1.0-257.5. Rather
than swap one hard-coded constant for another, :func:`load_strokes` infers the
scale from the coordinates themselves.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Stroke loading
# --------------------------------------------------------------------------- #
_PATH_RE = re.compile(r'<path\s+[^>]*?d="([^"]+)"', re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@dataclass
class Strokes:
    """Sampled stroke geometry for one sketch, in image pixels."""

    ctrl: np.ndarray      # (N, 4, 2) cubic control points
    points: np.ndarray    # (N, S, 2) sampled points along each stroke
    scale: float          # factor applied to the raw SVG coordinates
    canvas: tuple[float, float]

    def __len__(self) -> int:
        return int(self.ctrl.shape[0])

    def bbox(self, ids: list[int]) -> list[float]:
        """Tight axis-aligned [x, y, w, h] (top-left) of the given strokes.

        Uses the analytic extrema of each cubic rather than the sampled points.
        Sampling misses the true extremum of a curved stroke by up to a few
        hundredths of a pixel, which is enough to stop this reproducing the
        reference bbox files exactly -- and exact reproduction is what lets us
        treat SVG geometry as the canonical source.
        """
        if not ids:
            return [0.0, 0.0, 0.0, 0.0]
        lo, hi = _cubic_extent(self.ctrl[ids])
        return [float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])]

    def centroid(self, ids: list[int]) -> tuple[float, float]:
        pts = self.points[ids].reshape(-1, 2)
        c = pts.mean(axis=0)
        return float(c[0]), float(c[1])

    def ink_centroid(self) -> tuple[float, float]:
        c = self.points.reshape(-1, 2).mean(axis=0)
        return float(c[0]), float(c[1])


def _cubic_extent(ctrl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact axis-aligned extent of a batch of cubic Beziers, shape (N, 4, 2).

    A cubic's extremum in each axis is at a root of its derivative, a quadratic:
    ``a t^2 + b t + c = 0`` with ``a = -p0 + 3p1 - 3p2 + p3``,
    ``b = 2(p0 - 2p1 + p2)``, ``c = p1 - p0``. Evaluate the curve at every root
    inside (0, 1), together with both endpoints.
    """
    ctrl = np.asarray(ctrl, dtype=np.float64).reshape(-1, 4, 2)
    p0, p1, p2, p3 = ctrl[:, 0], ctrl[:, 1], ctrl[:, 2], ctrl[:, 3]

    lo = np.minimum(p0, p3)
    hi = np.maximum(p0, p3)

    a = -p0 + 3.0 * p1 - 3.0 * p2 + p3
    b = 2.0 * (p0 - 2.0 * p1 + p2)
    c = p1 - p0

    with np.errstate(invalid="ignore", divide="ignore"):
        disc = b * b - 4.0 * a * c
        sq = np.sqrt(np.where(disc > 0.0, disc, 0.0))
        for root in (
            np.where(np.abs(a) > 1e-12, (-b + sq) / (2.0 * a), -c / np.where(np.abs(b) > 1e-12, b, np.nan)),
            np.where(np.abs(a) > 1e-12, (-b - sq) / (2.0 * a), np.nan),
        ):
            t = np.where((disc >= 0.0) & (root > 0.0) & (root < 1.0), root, np.nan)
            mt = 1.0 - t
            val = (mt**3) * p0 + 3 * (mt**2) * t * p1 + 3 * mt * (t**2) * p2 + (t**3) * p3
            lo = np.where(np.isnan(val), lo, np.minimum(lo, val))
            hi = np.where(np.isnan(val), hi, np.maximum(hi, val))

    return lo.min(axis=0), hi.max(axis=0)


def _sample_cubic(ctrl: np.ndarray, n: int) -> np.ndarray:
    """Sample a cubic Bezier at ``n`` uniformly spaced parameter values."""
    t = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    p0, p1, p2, p3 = ctrl[0], ctrl[1], ctrl[2], ctrl[3]
    mt = 1.0 - t
    return (mt**3) * p0 + 3 * (mt**2) * t * p1 + 3 * mt * (t**2) * p2 + (t**3) * p3


def load_strokes(
    svg_path: str | Path,
    canvas: tuple[float, float] = (256.0, 256.0),
    samples: int = 24,
) -> Strokes:
    """Parse an SVG into sampled stroke geometry, inferring the coordinate scale.

    Handles ``M x0 y0 C x1 y1 x2 y2 x3 y3`` and degenerates a 4-number
    ``M .. L ..`` into a cubic so downstream code sees one uniform shape.
    """
    content = Path(svg_path).read_text(encoding="utf-8")

    raw: list[np.ndarray] = []
    for d in _PATH_RE.findall(content):
        nums = [float(x) for x in _NUM_RE.findall(d)]
        if len(nums) >= 8:
            raw.append(np.asarray(nums[:8], dtype=np.float64).reshape(4, 2))
        elif len(nums) >= 4:
            p0 = np.asarray(nums[:2], dtype=np.float64)
            p1 = np.asarray(nums[2:4], dtype=np.float64)
            raw.append(np.stack([p0, p1, p1, p1]))

    if not raw:
        raise ValueError(f"no usable <path d=...> found in {svg_path}")

    ctrl = np.stack(raw)  # (N, 4, 2)

    # Infer scale rather than hard-coding /4. If the coordinates already sit in
    # canvas space (with a little slack for stroke width), leave them alone;
    # otherwise map the observed extent onto the canvas.
    hi = float(np.percentile(np.abs(ctrl), 99.5))
    limit = max(canvas)
    scale = 1.0 if hi <= limit * 1.2 else limit / _nearest_power_scale(hi, limit)
    if scale != 1.0:
        ctrl = ctrl * scale

    points = np.stack([_sample_cubic(c, samples) for c in ctrl])
    return Strokes(ctrl=ctrl, points=points, scale=scale, canvas=canvas)


def _nearest_power_scale(observed: float, limit: float) -> float:
    """Round the observed extent to the nearest conventional design size.

    SVG exports in this project come from a handful of nominal canvases (256,
    512, 1024, 2048). Snapping avoids a slightly-clipped drawing producing an
    odd fractional scale.
    """
    for cand in (256.0, 512.0, 1024.0, 2048.0):
        if observed <= cand * 1.2:
            return cand
    return observed


# --------------------------------------------------------------------------- #
# Line fitting
# --------------------------------------------------------------------------- #
@dataclass
class LineFit:
    """A total-least-squares line through a set of points."""

    stroke_ids: list[int]
    centroid: np.ndarray     # (2,)
    direction: np.ndarray    # (2,) unit, points toward increasing projection
    p0: np.ndarray           # (2,) endpoint at minimum projection
    p1: np.ndarray           # (2,) endpoint at maximum projection
    length: float
    linearity: float         # 1 - sigma1/sigma0 of the point PCA
    straightness: float      # chord / arclength
    residual: float          # RMS perpendicular distance, px

    @property
    def theta(self) -> float:
        """Angle of the line's *normal*, canonicalized to [0, pi)."""
        n = np.array([-self.direction[1], self.direction[0]])
        th = float(np.arctan2(n[1], n[0]))
        return th % np.pi

    @property
    def rho(self) -> float:
        """Signed offset in Hough normal form, consistent with :attr:`theta`."""
        return float(self.centroid @ np.array([np.cos(self.theta), np.sin(self.theta)]))

    @property
    def incline_deg(self) -> float:
        """Unsigned inclination from horizontal, in [0, 90]."""
        ang = abs(np.degrees(np.arctan2(self.direction[1], self.direction[0])))
        return float(min(ang, 180.0 - ang))

    @property
    def flatness(self) -> float:
        """RMS perpendicular deviation as a fraction of length. Lower = straighter.

        This, not ``straightness``, is the reliable test for "is this stroke a
        straight line". These sketches are hand-drawn, and a line the artist
        retraced doubles its arclength while staying perfectly straight -- the
        ground in ``physic`` scores ``straightness`` 0.48 for exactly that
        reason, and a chord/arclength gate throws away the single most important
        stroke in the scene. Perpendicular deviation is immune to retracing.

        Empirically well separated on real data: structural strokes score
        <= 0.022, curved object strokes >= 0.027.
        """
        return float(self.residual / max(self.length, 1e-9))


def fit_line(points: np.ndarray, stroke_ids: list[int] | None = None) -> LineFit:
    """Total-least-squares fit (PCA) through ``points`` of shape (M, 2)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    centroid = pts.mean(axis=0)
    centred = pts - centroid

    # SVD is the numerically stable route to the principal axis.
    _, sv, vt = np.linalg.svd(centred, full_matrices=False)
    direction = vt[0]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction  # canonical orientation

    proj = centred @ direction
    p0 = centroid + direction * proj.min()
    p1 = centroid + direction * proj.max()
    length = float(np.linalg.norm(p1 - p0))

    sigma0 = float(sv[0]) if sv[0] > 0 else 1e-12
    sigma1 = float(sv[1]) if sv.shape[0] > 1 else 0.0
    linearity = float(1.0 - sigma1 / sigma0)

    arclen = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    straightness = chord / arclen if arclen > 1e-9 else 1.0

    normal = np.array([-direction[1], direction[0]])
    residual = float(np.sqrt(np.mean((centred @ normal) ** 2)))

    return LineFit(
        stroke_ids=list(stroke_ids or []),
        centroid=centroid,
        direction=direction,
        p0=p0,
        p1=p1,
        length=length,
        linearity=linearity,
        straightness=straightness,
        residual=residual,
    )


def straight_stroke_fits(
    strokes: Strokes,
    ids: list[int],
    linearity_min: float,
    flatness_max: float,
    min_length: float,
) -> list[LineFit]:
    """Fit each stroke individually, keeping only the convincingly straight ones.

    Gated on :attr:`LineFit.flatness` rather than ``straightness`` -- see that
    property's docstring for why retraced hand-drawn lines make chord/arclength
    the wrong test.
    """
    out: list[LineFit] = []
    for i in ids:
        f = fit_line(strokes.points[i], [i])
        if (
            f.linearity >= linearity_min
            and f.flatness <= flatness_max
            and f.length >= min_length
        ):
            out.append(f)
    return out


# --------------------------------------------------------------------------- #
# Collinearity clustering
# --------------------------------------------------------------------------- #
def cluster_collinear(
    fits: list[LineFit],
    canvas_w: float,
    eps_frac: float = 0.05,
    merge_frac: float = 0.18,
) -> list[list[LineFit]]:
    """Group fragments that lie on a common infinite line, then split by gap.

    Two stages, because they answer different questions. DBSCAN over Hough
    ``(theta, rho)`` asks "is this the same infinite line?" -- it handles the
    many-fragment case (``physic7`` has ten collinear ground pieces) in one pass.
    Then fragments on that line are split wherever the gap *along* the line is
    large, so two distant parallel rails on the same line do not merge into one
    implausible surface.
    """
    if not fits:
        return []

    eps = eps_frac * canvas_w
    # Scale theta so a full pi of rotation spans the canvas width; then one eps
    # governs both angular and offset tolerance.
    feats = np.array([[f.theta * canvas_w / np.pi, f.rho] for f in fits])

    try:
        from sklearn.cluster import DBSCAN

        labels = DBSCAN(eps=eps, min_samples=1).fit_predict(feats)
    except ImportError:
        labels = _greedy_cluster(feats, eps)

    groups: dict[int, list[LineFit]] = {}
    for lab, f in zip(labels, fits):
        groups.setdefault(int(lab), []).append(f)

    out: list[list[LineFit]] = []
    for members in groups.values():
        out.extend(_split_by_gap(members, merge_frac * canvas_w))
    return out


def _greedy_cluster(feats: np.ndarray, eps: float) -> np.ndarray:
    """Single-link fallback when scikit-learn is unavailable."""
    n = feats.shape[0]
    labels = -np.ones(n, dtype=int)
    nxt = 0
    for i in range(n):
        if labels[i] >= 0:
            continue
        labels[i] = nxt
        stack = [i]
        while stack:
            j = stack.pop()
            d = np.linalg.norm(feats - feats[j], axis=1)
            for k in np.where((d <= eps) & (labels < 0))[0]:
                labels[k] = nxt
                stack.append(int(k))
        nxt += 1
    return labels


def _split_by_gap(members: list[LineFit], max_gap: float) -> list[list[LineFit]]:
    """Split collinear fragments wherever the along-line gap exceeds ``max_gap``."""
    if len(members) == 1:
        return [members]

    ref = max(members, key=lambda f: f.length).direction
    spans = []
    for f in members:
        a, b = f.p0 @ ref, f.p1 @ ref
        spans.append((min(a, b), max(a, b), f))
    spans.sort(key=lambda s: s[0])

    out: list[list[LineFit]] = [[spans[0][2]]]
    reach = spans[0][1]
    for lo, hi, f in spans[1:]:
        if lo - reach > max_gap:
            out.append([f])
        else:
            out[-1].append(f)
        reach = max(reach, hi)
    return out


def merge_cluster(strokes: Strokes, cluster: list[LineFit]) -> LineFit:
    """Refit one line through every sampled point of a cluster's strokes."""
    ids = sorted({i for f in cluster for i in f.stroke_ids})
    pts = strokes.points[ids].reshape(-1, 2) if ids else np.concatenate(
        [np.stack([f.p0, f.p1]) for f in cluster]
    )
    return fit_line(pts, ids)
