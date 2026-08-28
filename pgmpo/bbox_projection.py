"""Stage 9 — the only module that turns world coordinates into pixels.

Projection happens exactly once, at the end of the pipeline, as a fixed affine
map followed by an axis-aligned bound. Nothing here optimizes, and nothing
upstream of here knows what a pixel is.

The output is the external contract that OmniScribble consumes::

    {object_name: [[x, y, w, h], ...]}      # top-left origin, y down, 40 frames

See ``docs/PG-MPO-DESIGN.md`` section 9 (Stage 9) and section 5.1 (camera).
"""

from __future__ import annotations

import numpy as np

from . import geom
from .config import PGConfig
from .contracts import MotionPlan, SceneGraph, StateTrajectory
from .units import Camera
__all__ = ["Camera", "project", "project_state", "drawn_box_offset_px"]

_MIN_SIDE_PX = 2.0
"""Floor on a projected box side, in pixels.

The external contract requires strictly positive width and height, and a drawn
straight line has one of them exactly zero."""


def drawn_box_offset_px(scene: SceneGraph, name: str) -> np.ndarray:
    """Pixel offset from an object's centroid to its drawn box centre.

    A polygon's area centroid is not in general the centre of its bounding box.
    Recording the offset lets the unoriented projection reproduce the drawn box
    exactly at frame 0, so the numbers handed to OmniScribble start from the
    sketch rather than from a re-derivation of it.
    """
    obj = scene.objects[name]
    x, y, w, h = obj.bbox_px
    drawn_centre = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float64)
    centroid_px = scene.camera.to_pixels(np.asarray(obj.position, dtype=np.float64))
    return drawn_centre - centroid_px


def project_state(
    scene: SceneGraph,
    cam: Camera,
    name: str,
    position: np.ndarray,
    orientation: float,
    *,
    oriented: bool,
) -> list[float]:
    """Project one object's pose to one pixel bounding box.

    Two modes, both principled, differing in what "the box" is taken to mean:

    * ``oriented=False`` — the box is the object's *drawn footprint*, rigidly
      translated to follow the centroid. Size is constant over the clip, which
      is what the current OmniScribble path expects.
    * ``oriented=True`` — the box is the axis-aligned bound of the actual
      rotated polygon. Size varies with orientation, which is physically
      honest and visually correct for a tumbling object.

    A single straight stroke — a drawn ceiling, a ground line — has a drawn box
    of zero height, which the downstream contract rejects. Both modes therefore
    floor each side at :data:`_MIN_SIDE_PX`, mirroring the extent floor
    ``pgmpo.scene_graph._nondegenerate_body`` already applies to the polygon, so
    the box and the body agree about how thin a drawn line is.

    Args:
        scene: Provides the body polygon and the drawn box.
        cam: The world-to-pixel map.
        name: Object name.
        position: World-frame centroid, shape ``(2,)``.
        orientation: World-frame angle in radians.
        oriented: Select the mode described above.

    Returns:
        ``[x, y, w, h]`` in pixels, top-left origin.
    """
    obj = scene.objects[name]

    if not oriented:
        _, _, w, h = obj.bbox_px
        centre = cam.to_pixels(np.asarray(position, dtype=np.float64))
        centre = centre + drawn_box_offset_px(scene, name)
        w, h = max(float(w), _MIN_SIDE_PX), max(float(h), _MIN_SIDE_PX)
        return [
            float(centre[0] - w / 2.0),
            float(centre[1] - h / 2.0),
            w,
            h,
        ]

    world_poly = geom.transform(obj.body.poly_array(), np.asarray(position), orientation)
    px = cam.to_pixels(world_poly)
    x0, y0, x1, y1 = geom.aabb(px)
    w, h = max(float(x1 - x0), _MIN_SIDE_PX), max(float(y1 - y0), _MIN_SIDE_PX)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return [float(cx - w / 2.0), float(cy - h / 2.0), w, h]


def project(
    trajectory: StateTrajectory,
    scene: SceneGraph,
    cam: Camera | None = None,
    cfg: PGConfig | None = None,
    constraints: object | None = None,
) -> MotionPlan:
    """Project a world-space state trajectory to the external bbox contract.

    Every object present in the scene appears in the output, including ones the
    trajectory never moved, because the downstream animation step requires one
    entry per semantic object.

    Declared scenery is projected from its drawn pose rather than from the
    trajectory, so its row is the sketch repeated. The rollout already pins it;
    this makes the guarantee independent of anything upstream ever touching it.

    Args:
        trajectory: World-coordinate states, one entry per frame.
        scene: Supplies polygons, drawn boxes and the camera.
        cam: Override for the scene's camera. Defaults to ``scene.camera``.
        cfg: Supplies ``oriented_bbox`` and ``num_frames``.

    Returns:
        ``{name: [[x, y, w, h], ...]}`` with one row per frame, in pixels.

    Raises:
        ValueError: If the trajectory has no frames.
    """
    cfg = cfg or PGConfig()
    cam = cam or scene.camera
    if not trajectory.frames:
        raise ValueError("cannot project an empty trajectory")

    num_frames = cfg.num_frames or len(trajectory.frames)
    plan: MotionPlan = {}
    connectors = _connector_specs(constraints)
    tipped = _tipped_bodies(constraints)

    for name, obj in scene.objects.items():
        if name in connectors:
            load, anchor, attach = connectors[name]
            boxes: list[list[float]] = []
            for t in range(num_frames):
                frame = trajectory.frames[min(t, len(trajectory.frames) - 1)]
                body = frame.bodies.get(load)
                centre = (
                    np.asarray(scene.objects[load].position, dtype=np.float64)
                    if body is None
                    else np.asarray(body.position, dtype=np.float64)
                )
                boxes.append(_segment_box(cam, anchor, centre + attach))
            plan[name] = boxes
            continue

        if obj.static:
            box = project_state(
                scene, cam, name,
                np.asarray(obj.position, dtype=np.float64),
                obj.orientation,
                oriented=cfg.oriented_bbox or name in tipped,
            )
            plan[name] = [list(box) for _ in range(num_frames)]
            continue

        boxes: list[list[float]] = []
        for t in range(num_frames):
            frame = trajectory.frames[min(t, len(trajectory.frames) - 1)]
            body = frame.bodies.get(name)
            if body is None:
                position = np.asarray(obj.position, dtype=np.float64)
                orientation = obj.orientation
            else:
                position = np.asarray(body.position, dtype=np.float64)
                orientation = body.orientation
            boxes.append(
                project_state(
                    scene,
                    cam,
                    name,
                    position,
                    orientation,
                    oriented=cfg.oriented_bbox or name in tipped,
                )
            )
        plan[name] = boxes

    return plan


def _connector_specs(
    constraints: object | None,
) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """Map each flexible visual to its load, fixed guide, and load attachment."""
    out: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    if constraints is None:
        return out
    for constraint in constraints.constraints:
        if constraint.kind.value == "cable" and len(constraint.scope) >= 2:
            for suffix, load in (("a", constraint.scope[0]), ("b", constraint.scope[1])):
                name = constraint.params.get(f"connector_{suffix}")
                if not isinstance(name, str):
                    continue
                guide = np.asarray(
                    constraint.params.get(f"guide_{suffix}", [0.0, 0.0]),
                    dtype=np.float64,
                )
                attach = np.asarray(
                    constraint.params.get(f"attach_{suffix}", [0.0, 0.0]),
                    dtype=np.float64,
                )
                out[name] = (load, guide, attach)
        elif constraint.kind.value == "spring" and constraint.scope:
            name = constraint.params.get("connector")
            if isinstance(name, str):
                out[name] = (
                    constraint.scope[0],
                    np.asarray(constraint.params.get("anchor", [0.0, 0.0])),
                    np.asarray(constraint.params.get("attach", [0.0, 0.0])),
                )
    return out


def _tipped_bodies(constraints: object | None) -> set[str]:
    """Bodies whose axis-aligned box must follow their physical rotation."""
    if constraints is None:
        return set()
    return {
        constraint.scope[0]
        for constraint in constraints.constraints
        if constraint.scope
        and constraint.kind.value == "pivot"
        and constraint.params.get("tip")
    }


def _segment_box(cam: Camera, p0: np.ndarray, p1: np.ndarray) -> list[float]:
    """Axis-aligned pixel box spanning the two endpoints of a flexible member."""
    pixels = cam.to_pixels(np.vstack((p0, p1)))
    x0, y0, x1, y1 = geom.aabb(pixels)
    width, height = max(float(x1 - x0), _MIN_SIDE_PX), max(float(y1 - y0), _MIN_SIDE_PX)
    return [float(x0), float(y0), width, height]
