
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_PATH_RE = re.compile(r'<path\s+[^>]*?d="([^"]+)"', re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

@dataclass
class Strokes:

    ctrl: np.ndarray
    points: np.ndarray
    scale: float
    canvas: tuple[float, float]

    def __len__(self) -> int:
        return int(self.ctrl.shape[0])

    def bbox(self, ids: list[int]) -> list[float]:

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

    t = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    p0, p1, p2, p3 = ctrl[0], ctrl[1], ctrl[2], ctrl[3]
    mt = 1.0 - t
    return (mt**3) * p0 + 3 * (mt**2) * t * p1 + 3 * mt * (t**2) * p2 + (t**3) * p3

def load_strokes(
    svg_path: str | Path,
    canvas: tuple[float, float] = (256.0, 256.0),
    samples: int = 24,
) -> Strokes:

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

    ctrl = np.stack(raw)

    hi = float(np.percentile(np.abs(ctrl), 99.5))
    limit = max(canvas)
    scale = 1.0 if hi <= limit * 1.2 else limit / _nearest_power_scale(hi, limit)
    if scale != 1.0:
        ctrl = ctrl * scale

    points = np.stack([_sample_cubic(c, samples) for c in ctrl])
    return Strokes(ctrl=ctrl, points=points, scale=scale, canvas=canvas)

def _nearest_power_scale(observed: float, limit: float) -> float:

    for cand in (256.0, 512.0, 1024.0, 2048.0):
        if observed <= cand * 1.2:
            return cand
    return observed

@dataclass
class LineFit:

    stroke_ids: list[int]
    centroid: np.ndarray
    direction: np.ndarray
    p0: np.ndarray
    p1: np.ndarray
    length: float
    linearity: float
    straightness: float
    residual: float

    @property
    def theta(self) -> float:

        n = np.array([-self.direction[1], self.direction[0]])
        th = float(np.arctan2(n[1], n[0]))
        return th % np.pi

    @property
    def rho(self) -> float:

        return float(self.centroid @ np.array([np.cos(self.theta), np.sin(self.theta)]))

    @property
    def incline_deg(self) -> float:

        ang = abs(np.degrees(np.arctan2(self.direction[1], self.direction[0])))
        return float(min(ang, 180.0 - ang))

    @property
    def flatness(self) -> float:

        return float(self.residual / max(self.length, 1e-9))

def fit_line(points: np.ndarray, stroke_ids: list[int] | None = None) -> LineFit:

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    centroid = pts.mean(axis=0)
    centred = pts - centroid

    _, sv, vt = np.linalg.svd(centred, full_matrices=False)
    direction = vt[0]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction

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

def cluster_collinear(
    fits: list[LineFit],
    canvas_w: float,
    eps_frac: float = 0.05,
    merge_frac: float = 0.18,
) -> list[list[LineFit]]:

    if not fits:
        return []

    eps = eps_frac * canvas_w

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

    ids = sorted({i for f in cluster for i in f.stroke_ids})
    pts = strokes.points[ids].reshape(-1, 2) if ids else np.concatenate(
        [np.stack([f.p0, f.p1]) for f in cluster]
    )
    return fit_line(pts, ids)
