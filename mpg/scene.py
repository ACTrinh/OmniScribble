
from __future__ import annotations

import numpy as np

from .config import MPGConfig
from .contracts import (
    InteractionCandidate,
    SceneGraph,
    SceneObject,
    SceneRelation,
    box_centre,
    box_gap,
)
from .perception.surfaces import extract_surfaces, find_support
from .perception.svg_geometry import Strokes, fit_line, load_strokes
from .types import ObjectCategory

def _describe_object(strokes: Strokes, name: str, ids: list[int], depth_rank: int) -> SceneObject:
    box = strokes.bbox(ids)
    cx, cy = strokes.centroid(ids)
    fit = fit_line(strokes.points[ids].reshape(-1, 2), ids)

    elongation = float(np.clip(fit.linearity, 0.0, 1.0))
    category = (
        ObjectCategory.RIGID_ELONGATED if elongation > 0.75 else ObjectCategory.RIGID_COMPACT
    )

    return SceneObject(
        name=name,
        category=category,
        bbox_px=[round(v, 4) for v in box],
        centroid_px=[round(cx, 4), round(cy, 4)],
        stroke_ids=sorted(ids),
        principal_axis_deg=float(fit.incline_deg),
        elongation=elongation,
        area_px2=float(box[2] * box[3]),
        depth_rank=depth_rank,
        source="svg_only",
    )

def _connected_components(strokes: Strokes, ids: list[int], tol: float) -> list[list[int]]:

    parent = {i: i for i in ids}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    boxes = {i: strokes.bbox([i]) for i in ids}
    for n, i in enumerate(ids):
        for j in ids[n + 1 :]:
            if box_gap(boxes[i], boxes[j]) <= tol:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: -len(g))

def build_scene_graph(
    cfg: MPGConfig,
    assignment: dict[str, list[int]] | None = None,
    caption: str = "",
) -> SceneGraph:

    strokes = load_strokes(
        cfg.sketch_dir / f"{cfg.sketch}.svg", canvas=cfg.canvas, samples=cfg.stroke_samples
    )
    provenance: dict[str, str] = {"strokes": f"svg:{len(strokes)}"}

    if assignment:
        provenance["objects"] = "existing_semantic"
    else:
        provenance["objects"] = "connected_components"

        provisional = extract_surfaces(
            strokes,
            list(range(len(strokes))),
            linearity_min=cfg.linearity_min,
            flatness_max=cfg.flatness_max,
            min_segment_frac=cfg.min_segment_frac,
        )
        structural = {i for s in provisional for i in s.stroke_ids}
        free = [i for i in range(len(strokes)) if i not in structural]
        comps = _connected_components(strokes, free, tol=0.02 * cfg.canvas[0])
        assignment = {f"object_{n + 1}": g for n, g in enumerate(comps)}

    claimed = {i for ids in assignment.values() for i in ids}
    residual = [i for i in range(len(strokes)) if i not in claimed]

    surfaces = extract_surfaces(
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
    provenance["surfaces"] = f"svg_residual:{len(residual)}->{len(surfaces)}"

    order = sorted(
        assignment,
        key=lambda n: (-(strokes.bbox(assignment[n])[1] + strokes.bbox(assignment[n])[3]),
                       -strokes.bbox(assignment[n])[2] * strokes.bbox(assignment[n])[3]),
    )
    objects = {
        name: _describe_object(strokes, name, assignment[name], rank)
        for rank, name in enumerate(order)
        if assignment[name]
    }

    unit_px = scene_unit_px(objects, cfg.canvas)
    relations: list[SceneRelation] = []
    for name, obj in objects.items():
        surface, gap = find_support(
            obj.bbox_px, surfaces, canvas_h=cfg.canvas[1], unit_px=unit_px
        )
        if surface is None:
            continue
        resting = gap <= cfg.contact_eps_px
        relations.append(
            SceneRelation(
                type="rests_on" if resting else "above",
                src=name,
                dst=surface.id,
                evidence="geometry",
                score=1.0 if resting else 0.5,
                params={"gap_px": round(float(gap), 3)},
            )
        )
        if resting:
            relations.append(
                SceneRelation(type="supports", src=surface.id, dst=name, evidence="geometry")
            )

    names = list(objects)
    interactions: list[InteractionCandidate] = []
    diag = float(np.hypot(*cfg.canvas))
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            gap = box_gap(objects[a].bbox_px, objects[b].bbox_px)
            if gap > 0.5 * diag:
                continue
            ca, cb = box_centre(objects[a].bbox_px), box_centre(objects[b].bbox_px)
            v = np.array(cb) - np.array(ca)
            norm = float(np.linalg.norm(v)) or 1.0
            shared = _shared_support(relations, a, b)
            interactions.append(
                InteractionCandidate(
                    a=a,
                    b=b,
                    gap_px=round(float(gap), 3),
                    approach_axis_px=[float(v[0] / norm), float(v[1] / norm)],
                    shares_support=shared,
                    score=round(float(max(0.0, 1.0 - gap / (0.5 * diag))), 3),
                )
            )

    for a, b in _attached_pairs(objects, cfg.attach_iou_min):
        relations.append(
            SceneRelation(type="attached_to", src=a, dst=b, evidence="geometry", score=1.0)
        )

    return SceneGraph(
        sketch=cfg.sketch,
        canvas_px=list(cfg.canvas),
        objects=objects,
        surfaces=surfaces,
        relations=relations,
        interactions=sorted(interactions, key=lambda c: c.gap_px),
        depth_order=order,
        caption=caption,
        provenance=provenance,
    )

def _shared_support(relations: list[SceneRelation], a: str, b: str) -> str | None:
    sup = {
        r.src: r.dst for r in relations if r.type in ("rests_on", "above") and r.src in (a, b)
    }
    if sup.get(a) and sup.get(a) == sup.get(b):
        return sup[a]
    return None

def _attached_pairs(objects: dict[str, SceneObject], iou_min: float) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    names = list(objects)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if _iou(objects[a].bbox_px, objects[b].bbox_px) > iou_min:
                out.append((a, b))
    return out

def _iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ox = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    oy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ox * oy
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0

def scene_unit_px(objects: dict[str, SceneObject], canvas: tuple[float, float]) -> float:

    extents = [float(np.sqrt(o.bbox_px[2] * o.bbox_px[3])) for o in objects.values()]
    extents = [e for e in extents if e > 1e-6]
    if not extents:
        return 0.25 * min(canvas)
    return float(np.median(extents))
