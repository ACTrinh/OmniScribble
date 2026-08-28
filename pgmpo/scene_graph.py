"""Stage 1 — Scene Graph Extraction.

Turns a sketch into a structured, world-coordinate description of what was
drawn: polygons, mass properties, support surfaces, support relations,
interaction candidates and a depth order.

Two properties are load-bearing for everything downstream.

**No temporal reasoning and no physics.** Stage 1 measures the drawing. It does
not decide what moves, when, or why.

**Physical properties are integrals of the drawn geometry.** ``mass`` is the
polygon's area and ``inertia`` its polar second moment, both under a uniform
areal density. Nothing is looked up from a category table, so a drawn disc and
a drawn crate get correct and different inertias without a single conditional
on what they depict. This is the technical precondition for the design's
no-category-branching rule (design section 1.1).

Stroke parsing and surface fitting are reused unchanged from ``mpg.perception``;
what is new here is the lift into world coordinates and the mass properties.
"""

from __future__ import annotations

import math

import numpy as np

from mpg.perception.surfaces import extract_surfaces
from mpg.perception.svg_geometry import Strokes, load_strokes

from . import geom
from .config import PGConfig
from .contracts import (
    BodyProperties,
    DepthEdge,
    InteractionCandidate,
    SceneGraph,
    SceneObject,
    Surface,
    SupportRelation,
)
from .types import SurfaceKind
from .units import Camera

__all__ = ["build", "characteristic_length_px", "find_support", "surface_gap"]

_MIN_EXTENT_FRAC = 0.02
"""Floor on a degenerate object's extent, as a fraction of the canvas width."""


def build(
    cfg: PGConfig,
    assignment: dict[str, list[int]] | None = None,
    caption: str = "",
    static: set[str] | None = None,
) -> SceneGraph:
    """Extract a scene graph from ``<sketch>.svg``.

    Args:
        cfg: Supplies the sketch path, canvas size and perception thresholds.
        assignment: ``{object_name: [stroke_id, ...]}`` from ``_semantic.txt``.
            When omitted, objects are recovered as connected components of the
            strokes that are not part of a support surface.
        caption: The author's description, carried through for Stage 2.
        static: Object names declared immovable scenery in ``_static.txt``.
            Their strokes feed surface fitting *in addition to* the unclaimed
            ones, which is what lets a semantic map that names the ground still
            produce the surfaces every other body rests on.

    Returns:
        A :class:`~pgmpo.contracts.SceneGraph` in world coordinates.

    Raises:
        ValueError: If the SVG contains no usable strokes.
    """
    strokes = load_strokes(
        cfg.path(".svg"), canvas=cfg.canvas_px, samples=cfg.stroke_samples
    )
    provenance: dict[str, str] = {"strokes": f"svg:{len(strokes)}"}

    if assignment:
        provenance["objects"] = "semantic"
        source = "semantic"
    else:
        assignment = _components_fallback(cfg, strokes)
        provenance["objects"] = "connected_components"
        source = "connected_components"

    assignment = {k: v for k, v in assignment.items() if v}
    if not assignment:
        raise ValueError(f"no objects could be formed from {cfg.path('.svg')}")

    static_names = {n for n in (static or set()) if n in assignment}
    provenance["static"] = ",".join(sorted(static_names)) if static_names else "none"

    length_px = characteristic_length_px(strokes, assignment, cfg.canvas_px)
    camera = Camera(canvas_px=cfg.canvas_px, length_px=length_px)

    claimed = {i for ids in assignment.values() for i in ids}
    residual = [i for i in range(len(strokes)) if i not in claimed]
    structural = sorted({i for n in static_names for i in assignment[n]})
    surfaces = _lift_surfaces(cfg, strokes, sorted(residual + structural), camera)
    provenance["surfaces"] = (
        f"svg_residual:{len(residual)}+static:{len(structural)}->{len(surfaces)}"
    )

    objects = {
        name: _lift_object(
            cfg, strokes, camera, name, ids, source, static=name in static_names
        )
        for name, ids in assignment.items()
    }
    for rank, name in enumerate(
        sorted(objects, key=lambda n: (-objects[n].bbox_px[1] - objects[n].bbox_px[3],))
    ):
        objects[name].depth_rank = rank
    _orient_surfaces_toward_bodies(surfaces, objects)

    supports = _support_relations(cfg, objects, surfaces)
    interactions = _interaction_candidates(objects, supports, camera)
    depth = _depth_edges(objects)

    return SceneGraph(
        sketch=cfg.sketch,
        camera=camera,
        objects=objects,
        surfaces=surfaces,
        supports=supports,
        interactions=interactions,
        depth=depth,
        caption=caption,
        provenance=provenance,
    )


def characteristic_length_px(
    strokes: Strokes, assignment: dict[str, list[int]], canvas: tuple[float, float]
) -> float:
    """The world unit ``L``, in pixels: the median object extent.

    Chosen as a *median over objects* rather than a canvas fraction so that the
    world frame tracks the scene's own scale. Every tolerance downstream is a
    multiple of this, which is what makes the pipeline resolution-independent.
    """
    extents = []
    for ids in assignment.values():
        if not ids:
            continue
        _, _, w, h = strokes.bbox(ids)
        e = math.sqrt(max(w, 1e-9) * max(h, 1e-9))
        if e > 1e-6:
            extents.append(e)
    if not extents:
        return 0.25 * min(canvas)
    return float(np.median(extents))


def surface_gap(poly_world: np.ndarray, surface: Surface) -> float:
    """Signed clearance between a world-space polygon and a surface plane.

    Zero when the polygon's lowest point along the surface normal touches the
    plane; negative when it has sunk through. Uses the polygon support function
    rather than a half-box extent, so the value is exact for any shape and any
    orientation — the measurement ``mpg.perception.surfaces.surface_gap``
    approximates with ``0.5 * (|n_x| w + |n_y| h)``.
    """
    return geom.plane_gap(
        poly_world,
        np.asarray(surface.p0, dtype=np.float64),
        np.asarray(surface.normal, dtype=np.float64),
    )


def find_support(
    poly_world: np.ndarray,
    surfaces: list[Surface],
    *,
    max_gap: float = 1.2,
) -> tuple[Surface | None, float]:
    """Nearest surface that could support a polygon, and the clearance to it.

    Candidates are ranked by a two-level key: first whether the polygon is
    within the surface's span and on its supported side, then by absolute gap.
    Ranking before measuring keeps a distant floor from outranking the ramp the
    object is actually sitting on.

    Args:
        poly_world: ``(n, 2)`` polygon in world coordinates.
        surfaces: Candidate surfaces.
        max_gap: Clearance beyond which a surface is not considered, in world
            units.

    Returns:
        ``(surface, gap)``, or ``(None, inf)`` when nothing qualifies.
    """
    centre = geom.polygon_centroid(poly_world)
    body = poly_world - centre
    scored: list[tuple[int, float, Surface, float]] = []

    for s in surfaces:
        p0, p1 = s.endpoints()
        axis = p1 - p0
        span = float(np.linalg.norm(axis))
        if span < 1e-9:
            continue

        gap = surface_gap(poly_world, s)
        reach = geom.support_extent(body, -np.asarray(s.normal))
        if gap > max_gap or gap < -max(reach, 1e-9):
            continue

        t = float((centre - p0) @ (axis / span))
        overhang = geom.support_extent(body, axis / span)
        if not (-overhang <= t <= span + overhang):
            continue

        tier = (0 if 0.0 <= t <= span else 2) + (0 if gap >= -0.1 else 1)
        scored.append((tier, abs(gap), s, gap))

    if not scored:
        return None, float("inf")
    tier, _, surface, gap = min(scored, key=lambda item: (item[0], item[1]))
    return surface, gap


def _lift_object(
    cfg: PGConfig,
    strokes: Strokes,
    cam: Camera,
    name: str,
    ids: list[int],
    source: str,
    static: bool = False,
) -> SceneObject:
    """Lift one stroke group into a world-space rigid body."""
    pts_px = strokes.points[ids].reshape(-1, 2)
    outline, parts = _nondegenerate_body(cam.to_world(pts_px), cfg, cam)

    centroid = geom.polygon_centroid(outline)
    body_poly = outline - centroid

    area = abs(geom.polygon_area(body_poly))
    second_moment = geom.polygon_second_moment(body_poly)
    radius = float(np.linalg.norm(body_poly, axis=1).max())

    return SceneObject(
        name=name,
        position=[float(centroid[0]), float(centroid[1])],
        orientation=0.0,
        body=BodyProperties(
            polygon=[[float(p[0]), float(p[1])] for p in body_poly],
            parts=[
                [[float(p[0]), float(p[1])] for p in (q - centroid)] for q in parts
            ],
            mass=max(cfg.density * area, 1e-6),
            inertia=max(cfg.density * second_moment, 0.0),
            area=max(area, 1e-9),
            radius=max(radius, 1e-6),
        ),
        stroke_ids=sorted(ids),
        elongation=_elongation(pts_px),
        bbox_px=[round(v, 4) for v in strokes.bbox(ids)],
        source=source,
        static=static,
    )


def _nondegenerate_body(
    pts_world: np.ndarray, cfg: PGConfig, cam: Camera
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Recover a body's outline and convex parts, with a floor on its extent.

    A drawn stroke has physical width, but a sampled polyline has none, so a
    straight stroke encloses zero area and therefore zero mass. Rather than
    special-casing zero-mass bodies throughout the dynamics, such a body is
    inflated to a thin rectangle whose short side is :data:`_MIN_EXTENT_FRAC`
    of the canvas. The inflation is recorded in the polygon itself, so mass,
    inertia and contact all stay consistent with one shape.

    The scale passed to :func:`pgmpo.geom.decompose` is the object's own
    characteristic size, so both the alpha-shape and the simplification
    tolerance are relative — a large and a small drawing of the same figure
    decompose identically.

    Args:
        pts_world: ``(n, 2)`` stroke samples already lifted to world units.
        cfg: Supplies the density floor and the decomposition fractions.
        cam: Used only to express the pixel-space extent floor in world units.

    Returns:
        ``(outline, parts)`` in world coordinates, counter-clockwise.
    """
    floor = cam.len_to_world(_MIN_EXTENT_FRAC * float(cfg.canvas_px[0]))
    hull = geom.convex_hull(pts_world)
    x0, y0, x1, y1 = geom.aabb(pts_world)
    w, h = x1 - x0, y1 - y0

    if abs(geom.polygon_area(hull)) < floor * floor * 0.25 or w <= 1e-9 or h <= 1e-9:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        w, h = max(w, floor), max(h, floor)
        box = np.array(
            [
                [cx - w / 2, cy - h / 2],
                [cx + w / 2, cy - h / 2],
                [cx + w / 2, cy + h / 2],
                [cx - w / 2, cy + h / 2],
            ],
            dtype=np.float64,
        )
        return box, [box]

    scale = math.sqrt(abs(geom.polygon_area(hull)))
    outline, parts = geom.decompose(
        pts_world, cfg.alpha_frac * scale, cfg.simplify_frac * scale
    )
    if outline.shape[0] < 3 or abs(geom.polygon_area(outline)) < 1e-12:
        return hull, [hull]
    return outline, parts


def _elongation(pts_px: np.ndarray) -> float:
    """Anisotropy of the point cloud in ``[0, 1]``; 0 is isotropic.

    A measured shape descriptor. The rollout dispatches on it geometrically (never
    on a category): a round body rolls and can be knocked, an elongated one
    translates level and, when static, is immovable scenery.
    """
    if pts_px.shape[0] < 3:
        return 1.0
    centred = pts_px - pts_px.mean(axis=0)
    eig = np.linalg.eigvalsh(np.cov(centred.T) + 1e-12 * np.eye(2))
    lo, hi = float(eig.min()), float(eig.max())
    return float(np.clip(1.0 - lo / hi, 0.0, 1.0)) if hi > 0 else 0.0


def _lift_surfaces(
    cfg: PGConfig, strokes: Strokes, residual: list[int], cam: Camera
) -> list[Surface]:
    """Fit straight and curved support surfaces and lift them into world space.

    The legacy extractor accepts only nearly straight strokes. A curved ramp
    therefore used to lose most of its contact geometry. Rejected strokes are
    simplified into a short polyline whose pieces use the same downstream
    contact law as fitted straight surfaces.
    """
    fitted = extract_surfaces(
        strokes,
        residual,
        linearity_min=cfg.linearity_min,
        flatness_max=cfg.flatness_max,
        min_segment_frac=cfg.min_segment_frac,
        collinear_eps_frac=cfg.collinear_eps_frac,
        collinear_merge_frac=cfg.collinear_merge_frac,
        ground_incline_max_deg=cfg.ground_incline_max_deg,
        wall_incline_min_deg=cfg.wall_incline_min_deg,
    )

    out: list[Surface] = []
    for s in fitted:
        p0 = cam.to_world(np.asarray(s.p0_px, dtype=np.float64))
        p1 = cam.to_world(np.asarray(s.p1_px, dtype=np.float64))
        normal = _unit(cam.vec_to_world(np.asarray(s.normal_px, dtype=np.float64)))
        downhill = _unit(cam.vec_to_world(np.asarray(s.downhill_px, dtype=np.float64)))
        length = float(np.linalg.norm(p1 - p0))
        if length < 1e-9:
            continue
        out.append(
            Surface(
                id=s.id,
                p0=[float(p0[0]), float(p0[1])],
                p1=[float(p1[0]), float(p1[1])],
                normal=[float(normal[0]), float(normal[1])],
                downhill=[float(downhill[0]), float(downhill[1])],
                length=length,
                incline=math.radians(float(s.incline_deg)),
                kind=SurfaceKind(s.kind.value),
                stroke_ids=list(s.stroke_ids),
            )
        )
    represented = {i for s in fitted for i in s.stroke_ids}
    tolerance_px = max(1.0, 0.01 * float(cfg.canvas_px[0]))
    min_piece_px = max(2.0, 0.025 * float(cfg.canvas_px[0]))
    for stroke_id in sorted(set(residual) - represented):
        points_px = np.asarray(strokes.points[stroke_id], dtype=np.float64)
        points_px = geom._douglas_peucker(points_px, tolerance_px)
        for a_px, b_px in zip(points_px, points_px[1:]):
            delta_px = b_px - a_px
            length_px = float(np.linalg.norm(delta_px))
            if length_px < min_piece_px:
                continue
            direction_px = delta_px / length_px
            normal_px = np.array([-direction_px[1], direction_px[0]])
            if normal_px[1] > 0.0:
                normal_px = -normal_px
            downhill_px = direction_px if direction_px[1] >= 0.0 else -direction_px
            incline_deg = abs(math.degrees(math.atan2(delta_px[1], delta_px[0])))
            incline_deg = min(incline_deg, 180.0 - incline_deg)
            kind = (
                SurfaceKind.GROUND
                if incline_deg <= cfg.ground_incline_max_deg
                else SurfaceKind.WALL
                if incline_deg >= cfg.wall_incline_min_deg
                else SurfaceKind.RAMP
            )
            p0 = cam.to_world(a_px)
            p1 = cam.to_world(b_px)
            normal = _unit(cam.vec_to_world(normal_px))
            downhill = _unit(cam.vec_to_world(downhill_px))
            length = float(np.linalg.norm(p1 - p0))
            if length < 1e-9:
                continue
            out.append(
                Surface(
                    id=f"surf_{len(out)}",
                    p0=[float(p0[0]), float(p0[1])],
                    p1=[float(p1[0]), float(p1[1])],
                    normal=[float(normal[0]), float(normal[1])],
                    downhill=[float(downhill[0]), float(downhill[1])],
                    length=length,
                    incline=math.radians(incline_deg),
                    kind=kind,
                    stroke_ids=[stroke_id],
                )
            )
    return out


def _orient_surfaces_toward_bodies(
    surfaces: list[Surface], objects: dict[str, SceneObject]
) -> None:
    """Orient each one-sided surface toward the nearest movable body.

    A horizontal ceiling and floor have the same line fit. Always forcing the
    normal upward made a ceiling act as a floor and projected hanging bodies
    through the top of the image. The supported side is observable from the
    drawing: it is the side containing the nearest non-scenery body.
    """
    movable = [
        np.asarray(obj.position, dtype=np.float64)
        for obj in objects.values()
        if not obj.static
    ]
    if not movable:
        return

    for surface in surfaces:
        p0, p1 = surface.endpoints()
        axis = p1 - p0
        span = float(np.linalg.norm(axis))
        if span < 1e-9:
            continue
        unit = axis / span
        mid = 0.5 * (p0 + p1)
        normal = np.asarray(surface.normal, dtype=np.float64)
        eligible = []
        for centre in movable:
            along = float((centre - p0) @ unit)
            if -0.5 <= along <= span + 0.5:
                eligible.append(centre)
        candidates = eligible or movable
        nearest = min(candidates, key=lambda c: abs(float((c - mid) @ normal)))
        if float((nearest - mid) @ normal) < 0.0:
            normal = -normal
        surface.normal = [float(normal[0]), float(normal[1])]

        downhill = np.asarray(surface.downhill, dtype=np.float64)
        if downhill[1] > 0.0:
            downhill = -downhill
        surface.downhill = [float(downhill[0]), float(downhill[1])]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 1.0])


def _support_relations(
    cfg: PGConfig, objects: dict[str, SceneObject], surfaces: list[Surface]
) -> list[SupportRelation]:
    """Which object rests on which surface, by exact polygon clearance.

    Declared scenery is skipped: it *is* the support, so asking what holds it up
    is not a question the scene graph answers.
    """
    out: list[SupportRelation] = []
    for name, obj in objects.items():
        if obj.static:
            continue
        poly = geom.transform(
            obj.body.poly_array(), np.asarray(obj.position), obj.orientation
        )
        surface, gap = find_support(poly, surfaces)
        if surface is None:
            continue
        out.append(
            SupportRelation(
                object=name,
                surface=surface.id,
                resting=bool(gap <= cfg.resting_gap),
                gap=round(float(gap), 6),
            )
        )
    return out


def _interaction_candidates(
    objects: dict[str, SceneObject],
    supports: list[SupportRelation],
    cam: Camera,
) -> list[InteractionCandidate]:
    """Pairs close enough to plausibly interact, by exact convex distance.

    Carries geometry only — gap, approach axis, shared support. Deciding what
    *happens* between a pair is Stage 2's job, so no likelihood is attached
    here.

    Declared scenery is excluded. Its collision geometry is the *lines* fitted
    from its strokes, which contact resolution already handles; the filled
    outline of those same strokes is a solid slab that other bodies are drawn
    inside, so pairing against it would have the non-penetration projection
    eject them out of the scene.
    """
    names = [n for n in objects if not objects[n].static]
    polys = {
        n: geom.transform(
            objects[n].body.poly_array(),
            np.asarray(objects[n].position),
            objects[n].orientation,
        )
        for n in names
    }
    resting = {r.object: r.surface for r in supports}
    x0, y0, x1, y1 = cam.canvas_world
    reach = 0.5 * math.hypot(x1 - x0, y1 - y0)

    out: list[InteractionCandidate] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            q = geom.convex_distance(polys[a], polys[b])
            if q.distance > reach:
                continue
            shared = resting.get(a) if resting.get(a) == resting.get(b) else None
            out.append(
                InteractionCandidate(
                    a=a,
                    b=b,
                    gap=round(float(q.distance), 6),
                    approach_axis=[float(q.normal[0]), float(q.normal[1])],
                    shares_support=shared,
                )
            )
    return sorted(out, key=lambda c: c.gap)


def _depth_edges(objects: dict[str, SceneObject]) -> list[DepthEdge]:
    """Partial occlusion order, with the evidence that produced each edge.

    A partial order with evidence, rather than the total order a sort key would
    impose: two objects that do not overlap have no depth relation, and saying
    so is more honest than inventing one.
    """
    out: list[DepthEdge] = []
    names = list(objects)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            oa, ob = objects[a], objects[b]
            if not _boxes_overlap(oa.bbox_px, ob.bbox_px):
                continue
            bottom_a = oa.bbox_px[1] + oa.bbox_px[3]
            bottom_b = ob.bbox_px[1] + ob.bbox_px[3]
            front, behind = (a, b) if bottom_a >= bottom_b else (b, a)
            out.append(DepthEdge(front=front, behind=behind, evidence="overlap"))
    return out


def _boxes_overlap(a: list[float], b: list[float]) -> bool:
    return (
        a[0] < b[0] + b[2]
        and b[0] < a[0] + a[2]
        and a[1] < b[1] + b[3]
        and b[1] < a[1] + a[3]
    )


def _components_fallback(cfg: PGConfig, strokes: Strokes) -> dict[str, list[int]]:
    """Recover objects as connected components when no semantic map exists.

    Strokes that fit a support surface are removed first, so the ground does not
    swallow every object into one component.
    """
    provisional = extract_surfaces(
        strokes,
        list(range(len(strokes))),
        linearity_min=cfg.linearity_min,
        flatness_max=cfg.flatness_max,
        min_segment_frac=cfg.min_segment_frac,
    )
    structural = {i for s in provisional for i in s.stroke_ids}
    free = [i for i in range(len(strokes)) if i not in structural]
    tol = 0.02 * float(cfg.canvas_px[0])
    comps = _connected_components(strokes, free, tol)
    return {f"object_{n + 1}": g for n, g in enumerate(comps)}


def _connected_components(
    strokes: Strokes, ids: list[int], tol: float
) -> list[list[int]]:
    """Union-find over strokes whose bounding boxes are within ``tol`` pixels."""
    parent = {i: i for i in ids}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    boxes = {i: strokes.bbox([i]) for i in ids}
    for n, i in enumerate(ids):
        for j in ids[n + 1 :]:
            if _box_gap_px(boxes[i], boxes[j]) <= tol:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: -len(g))


def _box_gap_px(a: list[float], b: list[float]) -> float:
    """Gap between two pixel boxes; negative when they overlap."""
    dx = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]))
    dy = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]))
    if dx > 0.0 and dy > 0.0:
        return math.hypot(dx, dy)
    return max(dx, dy)
