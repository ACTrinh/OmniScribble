"""Planar computational geometry. Pure, deterministic, domain-free.

This is a leaf module: it knows about polygons and segments, and nothing about
objects, physics or sketches. It exists so that mass properties and contact
distances are *integrals and exact predicates* rather than bounding-box
approximations — the technical precondition for the claim that PG-MPO contains
no category-conditioned physics (design section 1.1, ``scene_graph``).

Shape recovery proceeds in three exact steps, so that a concave drawn figure is
represented as what was drawn rather than as its convex hull:

1. :func:`alpha_shape` recovers the outline of a point sample at a chosen scale
   (Edelsbrunner's alpha-complex),
2. :func:`ear_clip` triangulates that outline,
3. :func:`hertel_mehlhorn` merges the triangles back into convex parts, within a
   factor four of the minimum number of pieces.

Contact is then :func:`body_distance`, a minimum of exact convex-convex queries
over part pairs — still an exact distance, never a tolerance-padded proxy.

Everything here is pure ``numpy`` except the Delaunay triangulation underlying
:func:`alpha_shape`, which uses ``scipy.spatial`` (Qhull). Qhull is
deterministic for identical input, and every ordering this module derives from
it is re-sorted with a stable key, so repeated runs agree exactly; if scipy is
unavailable the alpha-shape degrades to the convex hull rather than failing.

All functions take and return plain ``numpy`` arrays in world coordinates.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# convex hull
# --------------------------------------------------------------------------


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull by Andrew's monotone chain, counter-clockwise.

    Deterministic and dependency-free (no scipy), which matters because the
    hull feeds mass properties and therefore every downstream number.

    Args:
        points: ``(n, 2)`` array. Duplicates and collinear points are fine.

    Returns:
        ``(m, 2)`` hull vertices in counter-clockwise order, without repeating
        the first vertex. Degenerate inputs return the unique input points.
    """
    pts = np.unique(np.asarray(points, dtype=np.float64).reshape(-1, 2), axis=0)
    if pts.shape[0] <= 2:
        return pts

    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def _half(seq: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for p in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], p) <= EPS:
                out.pop()
            out.append(p)
        return out

    lower = _half(pts)
    upper = _half(pts[::-1])
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if hull.shape[0] >= 3 else pts


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


# --------------------------------------------------------------------------
# mass properties  (Green's theorem on the polygon boundary)
# --------------------------------------------------------------------------


def polygon_area(poly: np.ndarray) -> float:
    """Signed area of a simple polygon; positive for counter-clockwise order."""
    p = np.asarray(poly, dtype=np.float64)
    if p.shape[0] < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """Area centroid of a simple polygon.

    Falls back to the vertex mean for degenerate (zero-area) polygons so that
    a drawn straight line still has a well-defined reference point.
    """
    p = np.asarray(poly, dtype=np.float64)
    a = polygon_area(p)
    if abs(a) < EPS:
        return p.mean(axis=0) if p.size else np.zeros(2)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    cx = float(np.dot(x + xn, cross)) / (6.0 * a)
    cy = float(np.dot(y + yn, cross)) / (6.0 * a)
    return np.array([cx, cy], dtype=np.float64)


def polygon_second_moment(poly: np.ndarray) -> float:
    """Polar second moment of area about the polygon's own centroid.

    For a body of uniform areal density ``rho``, the moment of inertia about
    the centroid is ``rho * polygon_second_moment(poly)``. A drawn disc of
    radius ``r`` yields ``pi r**4 / 2``, hence ``I = m r**2 / 2`` — the correct
    disc inertia, obtained without anyone writing ``if shape == circle``.
    """
    p = np.asarray(poly, dtype=np.float64)
    a = polygon_area(p)
    if abs(a) < EPS or p.shape[0] < 3:
        return 0.0
    c = polygon_centroid(p)
    q = p - c
    x, y = q[:, 0], q[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    ixx = float(np.dot(y * y + y * yn + yn * yn, cross)) / 12.0
    iyy = float(np.dot(x * x + x * xn + xn * xn, cross)) / 12.0
    return abs(ixx + iyy)


# --------------------------------------------------------------------------
# rigid transforms
# --------------------------------------------------------------------------


def rotation(angle: float) -> np.ndarray:
    """2x2 rotation matrix for ``angle`` radians, counter-clockwise."""
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def transform(poly: np.ndarray, position: np.ndarray, angle: float) -> np.ndarray:
    """Place a body-frame polygon into the world at ``position`` with ``angle``."""
    return np.asarray(poly, dtype=np.float64) @ rotation(angle).T + np.asarray(
        position, dtype=np.float64
    )


def aabb(poly: np.ndarray) -> tuple[float, float, float, float]:
    """Axis-aligned bounds of a point set as ``(x_min, y_min, x_max, y_max)``."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return (
        float(p[:, 0].min()),
        float(p[:, 1].min()),
        float(p[:, 0].max()),
        float(p[:, 1].max()),
    )


# --------------------------------------------------------------------------
# distances and contact
# --------------------------------------------------------------------------


def point_segment_distance(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, float]:
    """Distance from ``p`` to segment ``ab``, and the parameter of the foot.

    Returns:
        ``(distance, t)`` where ``t`` in ``[0, 1]`` locates the closest point
        as ``a + t (b - a)``.
    """
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    denom = float(ab @ ab)
    if denom < EPS:
        return float(np.linalg.norm(p - a)), 0.0
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab))), t


def segment_segment_distance(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> float:
    """Minimum distance between two segments. Zero when they intersect."""
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        point_segment_distance(a0, b0, b1)[0],
        point_segment_distance(a1, b0, b1)[0],
        point_segment_distance(b0, a0, a1)[0],
        point_segment_distance(b1, a0, a1)[0],
    )


def _segments_intersect(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> bool:
    d1 = _cross(b0, b1, a0)
    d2 = _cross(b0, b1, a1)
    d3 = _cross(a0, a1, b0)
    d4 = _cross(a0, a1, b1)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


class ContactQuery:
    """Result of a convex-convex proximity query.

    Attributes:
        distance: Signed separation. Positive when the shapes are disjoint;
            negative when they overlap, with magnitude equal to the penetration
            depth along :attr:`normal`.
        normal: Unit vector pointing from ``a`` towards ``b``. This is the
            contact normal used to assemble constraint Jacobians and to resolve
            impulses.
        point: A representative contact point, midway along the witness pair.
    """

    __slots__ = ("distance", "normal", "point")

    def __init__(self, distance: float, normal: np.ndarray, point: np.ndarray) -> None:
        self.distance = float(distance)
        self.normal = np.asarray(normal, dtype=np.float64)
        self.point = np.asarray(point, dtype=np.float64)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ContactQuery(distance={self.distance:.5f}, "
            f"normal=({self.normal[0]:.3f}, {self.normal[1]:.3f}))"
        )


def convex_distance(a: np.ndarray, b: np.ndarray) -> ContactQuery:
    """Exact signed distance between two convex polygons.

    Disjoint shapes are resolved by the closest edge-vertex witness pair;
    overlapping shapes by the separating-axis theorem, whose minimum overlap is
    the penetration depth. Both branches are exact for convex inputs, which is
    why ``scene_graph`` takes convex hulls: the ``NoPenetrate`` residual is then
    a true distance rather than the bounding-box gap that
    ``mpg.contracts.box_gap`` reports.

    Args:
        a: ``(n, 2)`` convex polygon, counter-clockwise, in world coordinates.
        b: ``(m, 2)`` convex polygon, counter-clockwise, in world coordinates.

    Returns:
        A :class:`ContactQuery` whose sign convention matches the ``geq``
        relation: ``distance >= 0`` means the constraint is satisfied.
    """
    pa = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    pb = np.asarray(b, dtype=np.float64).reshape(-1, 2)

    depth, axis = _sat_overlap(pa, pb)
    if depth is not None:
        ca, cb = pa.mean(axis=0), pb.mean(axis=0)
        if float((cb - ca) @ axis) < 0.0:
            axis = -axis
        point = 0.5 * (ca + cb)
        return ContactQuery(-depth, axis, point)

    # Disjoint: the closest points lie on the boundaries. Each vertex of one
    # polygon is projected onto every edge of the other in one vectorised pass,
    # which replaces the O(nm) Python double loop over edge pairs.
    da, pa_foot, wa_a = _vertices_to_edges(pa, pb)  # a's vertices onto b's edges
    db, pb_foot, wb_b = _vertices_to_edges(pb, pa)  # b's vertices onto a's edges
    if da <= db:
        wa, wb = wa_a, pa_foot
    else:
        wa, wb = pb_foot, wb_b
    best = min(da, db)

    delta = wb - wa
    norm = float(np.linalg.norm(delta))
    normal = delta / norm if norm > EPS else np.array([1.0, 0.0])
    return ContactQuery(best, normal, 0.5 * (wa + wb))


def _vertices_to_edges(
    verts: np.ndarray, poly: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Minimum distance from any vertex of ``verts`` to any edge of ``poly``.

    Vectorised over all vertex-edge pairs at once. Returns ``(distance, foot,
    vertex)`` where ``foot`` is the closest point on ``poly``'s boundary and
    ``vertex`` is the ``verts`` point achieving the minimum.
    """
    e0 = poly
    e1 = np.roll(poly, -1, axis=0)
    edge = e1 - e0  # (m, 2)
    denom = np.einsum("ij,ij->i", edge, edge)  # (m,)
    denom = np.where(denom < EPS, 1.0, denom)

    # for every vertex v (n) and edge (m): projection parameter t in [0,1]
    diff = verts[:, None, :] - e0[None, :, :]  # (n, m, 2)
    t = np.clip(np.einsum("nmj,mj->nm", diff, edge) / denom[None, :], 0.0, 1.0)
    foot = e0[None, :, :] + t[:, :, None] * edge[None, :, :]  # (n, m, 2)
    d = np.linalg.norm(verts[:, None, :] - foot, axis=2)  # (n, m)

    idx = int(np.argmin(d))
    i, j = divmod(idx, poly.shape[0])
    return float(d[i, j]), foot[i, j], verts[i]


def _closest_pair(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Closest points on two segments, as ``(distance, point_a, point_b)``."""
    best = np.inf
    pa = a0
    pb = b0
    for p, (s0, s1), flip in (
        (a0, (b0, b1), False),
        (a1, (b0, b1), False),
        (b0, (a0, a1), True),
        (b1, (a0, a1), True),
    ):
        d, t = point_segment_distance(p, s0, s1)
        if d < best:
            foot = s0 + t * (s1 - s0)
            best = d
            pa, pb = (foot, p) if flip else (p, foot)
    return best, pa, pb


def _sat_overlap(pa: np.ndarray, pb: np.ndarray) -> tuple[float | None, np.ndarray]:
    """Separating-axis test.

    Returns ``(None, axis)`` when a separating axis exists (shapes disjoint),
    otherwise ``(depth, axis)`` for the axis of minimum overlap.
    """
    best_depth = np.inf
    best_axis = np.array([1.0, 0.0])
    for poly in (pa, pb):
        n = poly.shape[0]
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            length = float(np.linalg.norm(edge))
            if length < EPS:
                continue
            axis = np.array([-edge[1], edge[0]], dtype=np.float64) / length
            amin, amax = float((pa @ axis).min()), float((pa @ axis).max())
            bmin, bmax = float((pb @ axis).min()), float((pb @ axis).max())
            overlap = min(amax, bmax) - max(amin, bmin)
            if overlap <= 0.0:
                return None, axis
            if overlap < best_depth:
                best_depth, best_axis = overlap, axis
    if not np.isfinite(best_depth):
        return None, best_axis
    return best_depth, best_axis


def aabb_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Gap between two point sets' axis-aligned bounds; zero if they overlap.

    A lower bound on the true distance **only for disjoint shapes**. Overlapping
    shapes have a negative true distance while this returns zero, so
    :func:`body_distance` may use it to reject a pair only while its best
    distance so far is still non-negative.
    """
    ax0, ay0, ax1, ay1 = aabb(a)
    bx0, by0, bx1, by1 = aabb(b)
    dx = max(0.0, bx0 - ax1, ax0 - bx1)
    dy = max(0.0, by0 - ay1, ay0 - by1)
    return float(np.hypot(dx, dy))


def body_distance(
    parts_a: list[np.ndarray], parts_b: list[np.ndarray], cutoff: float | None = None
) -> ContactQuery:
    """Exact signed distance between two bodies given as convex parts.

    The distance between two unions of convex sets is the minimum over part
    pairs, and the sign convention of :func:`convex_distance` carries through
    unchanged: a negative value from any pair means the bodies overlap, and the
    minimum is the deepest overlap. Taking the minimum is therefore correct for
    both the disjoint and the penetrating case without a branch.

    This is what makes a concave figure contact along its actual boundary. Its
    convex hull would report contact across a notch the drawing never filled,
    and the verifier would then report a violation that is an artefact of the
    shape approximation rather than of the motion.

    When ``cutoff`` is given and the bodies' bounding boxes are separated by more
    than it, the exact query is skipped and the admissible, positive bounding-box
    lower bound is returned instead. A caller that only cares whether the bodies
    are *near* — a non-penetration residual far from violation, or a collision
    test — passes a cutoff and so avoids the O(nm) edge loop on the many frames
    where the two bodies are nowhere near each other. Sign and near-field
    accuracy are unaffected, because the cutoff fires only when the bodies are
    provably far apart.

    Args:
        parts_a: Convex, counter-clockwise polygons whose union is body ``a``.
        parts_b: Convex, counter-clockwise polygons whose union is body ``b``.
        cutoff: Distance beyond which an exact query is unnecessary, or ``None``
            for always-exact.

    Returns:
        The closest (or deepest-penetrating) :class:`ContactQuery`, whose normal
        points from ``a`` towards ``b``.

    Raises:
        ValueError: If either body has no parts.
    """
    if not parts_a or not parts_b:
        raise ValueError("body_distance needs at least one part per body")

    if cutoff is not None:
        ua, ub = np.vstack(parts_a), np.vstack(parts_b)
        lb = aabb_distance(ua, ub)
        if lb > cutoff:
            ca, cb = ua.mean(axis=0), ub.mean(axis=0)
            d = cb - ca
            norm = float(np.linalg.norm(d))
            normal = d / norm if norm > EPS else np.array([1.0, 0.0])
            return ContactQuery(lb, normal, 0.5 * (ca + cb))

    best: ContactQuery | None = None
    for pa in parts_a:
        for pb in parts_b:
            # Admissible only while nothing has penetrated yet: once best is
            # negative the bound says nothing, because every overlapping pair
            # scores zero here and one of them may be the deeper overlap.
            if (
                best is not None
                and best.distance >= 0.0
                and aabb_distance(pa, pb) >= best.distance
            ):
                continue
            q = convex_distance(pa, pb)
            if best is None or q.distance < best.distance:
                best = q
    assert best is not None
    return best


# --------------------------------------------------------------------------
# shape recovery:  alpha-shape -> triangulation -> convex decomposition
# --------------------------------------------------------------------------


def alpha_shape(points: np.ndarray, alpha: float) -> np.ndarray:
    """Outline of a point sample at length scale ``alpha``.

    The alpha-complex is the subcomplex of the Delaunay triangulation whose
    triangles have circumradius at most ``alpha``; its boundary is the shape of
    the sample at that scale. ``alpha`` is raised, if necessary, to the smallest
    value at which the complex is connected and covers every sample point — a
    well-defined point in the filtration, so the result never depends on a
    threshold that happens to fragment a particular drawing.

    Degenerate cases fall back to the convex hull rather than raising, so that a
    straight stroke or a three-point sample still yields a usable polygon:
    fewer than four unique points, scipy unavailable, a boundary that is not a
    closed manifold ring, or a ring of zero area.

    Args:
        points: ``(n, 2)`` sample of the shape's boundary.
        alpha: Length scale, in the same units as ``points``.

    Returns:
        ``(m, 2)`` outline vertices, counter-clockwise, first vertex not
        repeated. Interior holes are not represented: the outer ring is
        returned, so the outline is filled.
    """
    pts = np.unique(np.asarray(points, dtype=np.float64).reshape(-1, 2), axis=0)
    if pts.shape[0] < 4:
        return convex_hull(pts)

    try:
        from scipy.spatial import Delaunay
    except ImportError:  # pragma: no cover - scipy is a declared dependency
        return convex_hull(pts)

    try:
        tri = Delaunay(pts)
    except Exception:  # pragma: no cover - degenerate (collinear) input
        return convex_hull(pts)

    simplices = np.asarray(tri.simplices, dtype=np.int64)
    if simplices.shape[0] == 0:
        return convex_hull(pts)

    radii = _circumradii(pts, simplices)
    order = np.argsort(radii, kind="stable")

    keep_count = max(
        int(np.count_nonzero(radii <= float(alpha))),
        _connecting_prefix(tri, simplices, order, pts.shape[0]),
    )
    kept = simplices[order[:keep_count]]
    if kept.shape[0] == 0:
        return convex_hull(pts)

    ring = _boundary_ring(pts, kept)
    if ring is None or abs(polygon_area(ring)) < EPS:
        return convex_hull(pts)
    return ring if polygon_area(ring) > 0.0 else ring[::-1]


def _circumradii(pts: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Circumradius of every triangle; degenerate triangles get ``inf``."""
    a, b, c = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
    la = np.linalg.norm(b - c, axis=1)
    lb = np.linalg.norm(a - c, axis=1)
    lc = np.linalg.norm(a - b, axis=1)
    area2 = np.abs(
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (la * lb * lc) / (2.0 * area2)
    return np.where(area2 > EPS, r, np.inf)


def _connecting_prefix(
    tri: object, simplices: np.ndarray, order: np.ndarray, n_points: int
) -> int:
    """Triangles needed, in ``order``, for a connected complex covering all points.

    Adds triangles smallest-circumradius first, tracking connectivity with a
    union-find over the Delaunay adjacency. Returns the length of the shortest
    prefix that is a single component incident to every sample point, or all of
    them if no prefix qualifies.
    """
    neighbours = np.asarray(getattr(tri, "neighbors"), dtype=np.int64)
    parent = list(range(simplices.shape[0]))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    added = np.zeros(simplices.shape[0], dtype=bool)
    covered: set[int] = set()
    components = 0

    for k, t in enumerate(order):
        t = int(t)
        added[t] = True
        components += 1
        for nb in neighbours[t]:
            nb = int(nb)
            if nb >= 0 and added[nb]:
                ra, rb = find(t), find(nb)
                if ra != rb:
                    parent[ra] = rb
                    components -= 1
        covered.update(int(v) for v in simplices[t])
        if components == 1 and len(covered) == n_points:
            return k + 1
    return int(simplices.shape[0])


def _boundary_ring(pts: np.ndarray, kept: np.ndarray) -> np.ndarray | None:
    """Outer boundary of a triangle set, or ``None`` if it is not manifold.

    Boundary edges are those belonging to exactly one kept triangle. A vertex of
    degree other than two means the boundary pinches, which no simple polygon
    can represent; the caller then falls back to the hull instead of emitting a
    self-intersecting outline.
    """
    counts: dict[tuple[int, int], int] = {}
    for t in kept:
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            counts[key] = counts.get(key, 0) + 1

    adjacency: dict[int, list[int]] = {}
    for (u, v), count in counts.items():
        if count != 1:
            continue
        adjacency.setdefault(u, []).append(v)
        adjacency.setdefault(v, []).append(u)
    if not adjacency or any(len(n) != 2 for n in adjacency.values()):
        return None

    rings: list[list[int]] = []
    unvisited = set(adjacency)
    while unvisited:
        start = min(unvisited)  # stable: smallest index starts each ring
        ring = [start]
        unvisited.discard(start)
        previous, current = start, adjacency[start][0]
        while current != start:
            if current not in unvisited:
                return None
            ring.append(current)
            unvisited.discard(current)
            a, b = adjacency[current]
            previous, current = current, (b if a == previous else a)
        if len(ring) >= 3:
            rings.append(ring)

    if not rings:
        return None
    best = max(rings, key=lambda r: abs(polygon_area(pts[r])))
    return pts[best]


def simplify_ring(poly: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker simplification of a closed ring.

    The raw alpha-shape outline passes through every boundary sample, so it
    carries a few hundred vertices of sampling noise. Triangulating that yields
    hundreds of convex parts and makes contact quadratically expensive, while
    adding nothing physical: the discarded vertices lie within ``tol`` of the
    retained boundary by construction.

    Simplifying here rather than tolerancing later is the point — the shape
    approximation becomes a single number with an explicit geometric bound
    (no retained point moves, and no discarded point is further than ``tol``
    from the kept outline), instead of being spread through the contact
    predicates as fudge factors.

    The ring is cut at its two mutually-farthest vertices and each chain is
    simplified independently, so the result does not depend on where the input
    happened to start.

    Args:
        poly: ``(n, 2)`` closed ring, first vertex not repeated.
        tol: Maximum deviation, in the same units as ``poly``. Non-positive
            leaves the ring untouched.

    Returns:
        The simplified ring, counter-clockwise, with at least three vertices.
        Returns the input unchanged if simplification would make it degenerate
        or self-intersecting.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if tol <= 0.0 or p.shape[0] <= 4:
        return p

    start = int(np.argmax(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    far = int(np.argmax(np.linalg.norm(p - p[start], axis=1)))
    lo, hi = min(start, far), max(start, far)

    first = _douglas_peucker(p[lo : hi + 1], tol)
    second = _douglas_peucker(np.vstack([p[hi:], p[: lo + 1]]), tol)
    ring = np.vstack([first[:-1], second[:-1]])

    if ring.shape[0] < 3 or abs(polygon_area(ring)) < EPS or not _is_simple(ring):
        return p
    return ring if polygon_area(ring) > 0.0 else ring[::-1]


def _douglas_peucker(chain: np.ndarray, tol: float) -> np.ndarray:
    """Simplify an open polyline, keeping both endpoints."""
    if chain.shape[0] < 3:
        return chain
    d = np.array(
        [point_segment_distance(q, chain[0], chain[-1])[0] for q in chain[1:-1]]
    )
    k = int(np.argmax(d))
    if d[k] <= tol:
        return np.vstack([chain[0], chain[-1]])
    split = k + 1
    left = _douglas_peucker(chain[: split + 1], tol)
    right = _douglas_peucker(chain[split:], tol)
    return np.vstack([left[:-1], right])


def _is_simple(poly: np.ndarray) -> bool:
    """True when no two non-adjacent edges of a closed ring cross."""
    n = poly.shape[0]
    for i in range(n):
        a0, a1 = poly[i], poly[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            if _segments_intersect(a0, a1, poly[j], poly[(j + 1) % n]):
                return False
    return True


def ear_clip(poly: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangulate a simple polygon by ear clipping.

    O(n^2) and deterministic: at each step the lowest-index valid ear is
    clipped, so the triangulation is a function of the vertex order alone. No
    Steiner points are introduced, so the union of the triangles is exactly the
    input polygon and mass properties are preserved.

    Args:
        poly: ``(n, 2)`` simple polygon, counter-clockwise, first vertex not
            repeated.

    Returns:
        Triangles as index triples into ``poly``, counter-clockwise. Empty if
        the polygon is degenerate or not simple enough to clip.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    n = p.shape[0]
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    remaining = list(range(n))
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(remaining) > 3 and guard < n * n:
        guard += 1
        clipped = False
        for k in range(len(remaining)):
            i = remaining[k - 1]
            j = remaining[k]
            m = remaining[(k + 1) % len(remaining)]
            if not _is_ear(p, remaining, i, j, m):
                continue
            triangles.append((i, j, m))
            remaining.pop(k)
            clipped = True
            break
        if not clipped:
            return []

    if len(remaining) == 3:
        triangles.append((remaining[0], remaining[1], remaining[2]))
    return triangles


def _is_ear(p: np.ndarray, remaining: list[int], i: int, j: int, m: int) -> bool:
    """True when triangle ``(i, j, m)`` is a convex, empty ear of the polygon."""
    if _cross(p[i], p[j], p[m]) <= EPS:
        return False  # reflex or degenerate
    for v in remaining:
        if v in (i, j, m):
            continue
        if _point_in_triangle(p[v], p[i], p[j], p[m]):
            return False
    return True


def _point_in_triangle(
    q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> bool:
    d1 = _cross(a, b, q)
    d2 = _cross(b, c, q)
    d3 = _cross(c, a, q)
    return d1 >= -EPS and d2 >= -EPS and d3 >= -EPS


def hertel_mehlhorn(
    poly: np.ndarray, triangles: list[tuple[int, int, int]]
) -> list[np.ndarray]:
    """Merge a triangulation into convex parts by removing inessential diagonals.

    A diagonal is *inessential* when deleting it leaves both incident faces
    joined into a still-convex face. Hertel and Mehlhorn's theorem is that
    removing inessential diagonals greedily, in any order, yields at most four
    times the minimum number of convex pieces — so a cheap deterministic sweep
    is provably close to optimal and needs no search.

    A convex input therefore merges back into a single part, which is why
    :func:`decompose` needs no special case for convex bodies.

    Args:
        poly: The ``(n, 2)`` polygon the triangles index into.
        triangles: Index triples from :func:`ear_clip`.

    Returns:
        Convex, counter-clockwise polygons whose union is ``poly``.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if not triangles:
        return [p] if p.shape[0] >= 3 else []

    faces: dict[int, list[int]] = {k: list(t) for k, t in enumerate(triangles)}

    def diagonals() -> dict[tuple[int, int], list[int]]:
        shared: dict[tuple[int, int], list[int]] = {}
        for fid, face in faces.items():
            for a, b in zip(face, face[1:] + face[:1]):
                key = (a, b) if a < b else (b, a)
                shared.setdefault(key, []).append(fid)
        return {k: v for k, v in shared.items() if len(v) == 2}

    merged = True
    while merged:
        merged = False
        shared = diagonals()
        for key in sorted(shared):
            f1, f2 = shared[key]
            candidate = _merge_faces(faces[f1], faces[f2], key)
            if candidate is None or not _is_convex(p[candidate]):
                continue
            faces[f1] = candidate
            del faces[f2]
            merged = True
            break

    return [p[face] for _, face in sorted(faces.items())]


def _merge_faces(
    f1: list[int], f2: list[int], edge: tuple[int, int]
) -> list[int] | None:
    """Join two counter-clockwise faces across a shared edge.

    The edge is traversed in opposite directions by the two faces, so rotating
    each to start at its own leading endpoint and concatenating yields the
    merged cycle with the two shared vertices counted once.
    """
    for a, b in (edge, edge[::-1]):
        i = _edge_index(f1, a, b)
        j = _edge_index(f2, b, a)
        if i is None or j is None:
            continue
        r1 = f1[i + 1 :] + f1[: i + 1]  # starts at b, ends at a
        r2 = f2[j + 1 :] + f2[: j + 1]  # starts at a, ends at b
        return r1 + r2[1:-1]
    return None


def _edge_index(face: list[int], a: int, b: int) -> int | None:
    """Position ``i`` where ``face[i] == a`` and the next vertex is ``b``."""
    n = len(face)
    for i, v in enumerate(face):
        if v == a and face[(i + 1) % n] == b:
            return i
    return None


def _is_convex(poly: np.ndarray) -> bool:
    """True when every turn of a counter-clockwise polygon is a left turn."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    n = p.shape[0]
    if n < 3:
        return False
    return all(
        _cross(p[i], p[(i + 1) % n], p[(i + 2) % n]) >= -1e-9 for i in range(n)
    )


def decompose(
    points: np.ndarray, alpha: float, simplify_tol: float = 0.0
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Recover a body's outline from a point sample and split it into convex parts.

    The one entry point callers need: alpha-shape, simplification, ear clipping,
    Hertel-Mehlhorn. Each stage falls back to the previous stage's result rather
    than raising, so every input yields a usable body — a convex hull with one
    part, in the worst case.

    Args:
        points: ``(n, 2)`` sample of the body's boundary.
        alpha: Length scale for the outline, in the same units as ``points``.
        simplify_tol: Douglas-Peucker tolerance applied to the outline before
            triangulation. Zero keeps every sample point, which is exact but
            yields many more parts than contact queries can afford.

    Returns:
        ``(outline, parts)``. The outline is counter-clockwise and may be
        concave; the parts are convex, counter-clockwise, and their union is the
        outline. Mass properties should be integrated over the *outline*, which
        is exact for any simple polygon.
    """
    outline = alpha_shape(points, alpha)
    if outline.shape[0] < 3:
        return outline, [outline] if outline.shape[0] >= 3 else []

    outline = simplify_ring(outline, simplify_tol)
    parts = hertel_mehlhorn(outline, ear_clip(outline))
    parts = [q for q in parts if q.shape[0] >= 3 and polygon_area(q) > EPS]
    return outline, parts or [outline]


def plane_gap(poly: np.ndarray, p0: np.ndarray, normal: np.ndarray) -> float:
    """Signed clearance between a polygon and a plane through ``p0``.

    Zero when the polygon's extreme point along ``-normal`` touches the plane,
    negative when it has sunk through. Uses the polygon support function, so the
    value is exact for any shape and any orientation rather than the half-box
    extent ``0.5 * (|n_x| w + |n_y| h)`` that the legacy measurement used.

    Args:
        poly: ``(n, 2)`` polygon in world coordinates.
        p0: A point on the plane.
        normal: Unit normal pointing away from the supported side.
    """
    n = np.asarray(normal, dtype=np.float64)
    centre = polygon_centroid(poly)
    reach = support_extent(np.asarray(poly, dtype=np.float64) - centre, -n)
    return float((centre - np.asarray(p0, dtype=np.float64)) @ n - reach)


def support_extent(poly: np.ndarray, direction: np.ndarray) -> float:
    """Half-extent of a centred polygon along a unit ``direction``.

    This is the polygon support function, used wherever a body's reach along a
    surface normal is needed — the exact replacement for the
    ``0.5 * (|n_x| w + |n_y| h)`` box approximation used throughout ``mpg``.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if norm < EPS or p.size == 0:
        return 0.0
    return float((p @ (d / norm)).max())
