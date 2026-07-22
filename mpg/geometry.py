"""Stage 5 — Geometry Grounding.

Supplies spatial constraints and nothing else. This stage never decides what an
object is *trying* to do; it only says where it may be. The Motion Program says
a phase needs contact; this stage says where the contact surface is.

Two rules here exist to close exploits found the hard way in an earlier attempt
at this system (documented in ``Animation/docs/PHYSICS_OPTIMIZATION_METHOD.md``):

* ``footprints_px`` records each object's **frame-0** size, and every spatial
  constraint is written against that fixed footprint around the current centre.
  When constraints read the *live* box instead, an optimizer satisfies "stay in
  the canvas" by shrinking the box until it fits, collapsing objects to
  sub-pixel width. With a fixed footprint the only way to satisfy them is to move.
* Contact is **signed by the program**. A pair the program says should collide
  gets ``CONTACT_AT``; every other pair gets ``NO_PENETRATE``. Blind overlap
  suppression cannot tell a ball pushing a box from two objects clipping, and
  pushes the pusher away from what it is supposed to push.

World geometry produced here is **frozen** for the rest of the pipeline. Nothing
downstream may fit or adjust a ground line, a pivot or a rail: an earlier version
made the floor a learnable parameter and it slid downward along with the ball it
was supposed to stop.
"""
from __future__ import annotations

import numpy as np

from .config import MPGConfig
from .contracts import (
    GeometryConstraint,
    GeometryConstraints,
    MotionProgram,
    SceneGraph,
    box_centre,
)
from .types import ConstraintKind, DynamicType, MotionVerb, SurfaceKind


def _surface_params(surface) -> dict:
    return {
        "p0": [float(v) for v in surface.p0_px],
        "p1": [float(v) for v in surface.p1_px],
        "normal": [float(v) for v in surface.normal_px],
        "downhill": [float(v) for v in surface.downhill_px],
        "incline_deg": float(surface.incline_deg),
        "surface_id": surface.id,
    }


def ground_constraints(
    cfg: MPGConfig, scene: SceneGraph, program: MotionProgram
) -> GeometryConstraints:
    """Derive every spatial constraint the trajectory must respect."""
    surfaces = {s.id: s for s in scene.surfaces}
    constraints: list[GeometryConstraint] = []
    n = 0

    def add(**kw) -> None:
        nonlocal n
        constraints.append(GeometryConstraint(id=f"c{n}", **kw))
        n += 1

    footprints = {
        name: [float(o.bbox_px[2]), float(o.bbox_px[3])] for name, o in scene.objects.items()
    }
    # Ink area is a scale-free stand-in for mass. It gets collision momentum
    # ratios approximately right without anyone declaring a density.
    mass = {name: float(max(o.area_px2, 1.0)) for name, o in scene.objects.items()}

    # --- universal: stay on the canvas -------------------------------------- #
    for name in scene.objects:
        add(
            kind=ConstraintKind.INSIDE_CANVAS,
            objects=[name],
            hardness="soft",
            weight=1.0,
            params={"margin_px": 0.0},
            provenance="universal",
        )

    # --- support: what each object rests on ---------------------------------- #
    resting: dict[str, str] = {}
    for rel in scene.relations:
        if rel.type not in ("rests_on", "above") or rel.dst not in surfaces:
            continue
        surface = surfaces[rel.dst]
        if rel.type == "rests_on":
            resting[rel.src] = surface.id
            add(
                kind=ConstraintKind.ON_SURFACE,
                objects=[rel.src],
                hardness="hard",
                weight=1.0,
                params=_surface_params(surface),
                provenance="surface",
            )
        else:
            add(
                kind=ConstraintKind.ABOVE_SURFACE,
                objects=[rel.src],
                hardness="soft",
                weight=1.0,
                params=_surface_params(surface),
                provenance="surface",
            )

    # --- program-driven: contact, attachment, constrained manifolds ---------- #
    contact_pairs: set[frozenset[str]] = set()
    for name, prog in program.programs.items():
        for phase in prog.phases:
            target = phase.target
            if target and target in scene.objects and target != name:
                if phase.motion_type in (MotionVerb.COLLIDE, MotionVerb.PUSH):
                    contact_pairs.add(frozenset({name, target}))

            if phase.dynamic_type is DynamicType.CONSTRAINED:
                _add_manifold(add, scene, surfaces, resting, name, phase)

    for pair in contact_pairs:
        a, b = sorted(pair)
        add(
            kind=ConstraintKind.CONTACT_AT,
            objects=[a, b],
            hardness="soft",
            weight=1.0,
            params={"margin_px": float(cfg.contact_eps_px)},
            provenance="program",
        )

    names = list(scene.objects)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if frozenset({a, b}) in contact_pairs:
                continue  # intended contact is not interpenetration
            add(
                kind=ConstraintKind.NO_PENETRATE,
                objects=[a, b],
                hardness="soft",
                weight=1.0,
                params={"margin_px": 0.0},
                provenance="universal",
            )

    for rel in scene.relations:
        if rel.type != "attached_to":
            continue
        ca = np.array(box_centre(scene.objects[rel.src].bbox_px))
        cb = np.array(box_centre(scene.objects[rel.dst].bbox_px))
        add(
            kind=ConstraintKind.ATTACH,
            objects=[rel.src, rel.dst],
            hardness="hard",
            weight=1.0,
            params={"offset": [float(ca[0] - cb[0]), float(ca[1] - cb[1])]},
            provenance="program",
        )

    return GeometryConstraints(
        sketch=scene.sketch,
        constraints=constraints,
        footprints_px=footprints,
        mass_proxy=mass,
    )


def _add_manifold(add, scene: SceneGraph, surfaces, resting, name: str, phase) -> None:
    """Attach the manifold a CONSTRAINED phase is confined to.

    Which manifold follows from the phase's motion semantics and the available
    geometry -- a swing needs a pivot, an orbit needs a centre, a roll needs the
    surface underfoot. The object's identity plays no part.
    """
    verb = phase.motion_type

    if verb in (MotionVerb.SWING, MotionVerb.ROTATE):
        pivot = _nearest_pivot(scene, name)
        if pivot is not None:
            centre = np.array(box_centre(scene.objects[name].bbox_px))
            add(
                kind=ConstraintKind.PIVOT,
                objects=[name],
                hardness="hard",
                weight=1.0,
                params={
                    "pivot": [float(pivot[0]), float(pivot[1])],
                    "length_px": float(np.linalg.norm(centre - pivot)),
                },
                provenance="program",
                source_phase=f"{name}#{phase.index}",
            )
        return

    if verb is MotionVerb.ORBIT and phase.target in scene.objects:
        centre = np.array(box_centre(scene.objects[phase.target].bbox_px))
        here = np.array(box_centre(scene.objects[name].bbox_px))
        add(
            kind=ConstraintKind.ORBIT,
            objects=[name],
            hardness="hard",
            weight=1.0,
            params={
                "center": [float(centre[0]), float(centre[1])],
                "radius_px": float(np.linalg.norm(here - centre)),
            },
            provenance="program",
            source_phase=f"{name}#{phase.index}",
        )
        return

    surface_id = resting.get(name)
    if surface_id:
        add(
            kind=ConstraintKind.RAIL,
            objects=[name],
            hardness="hard",
            weight=1.0,
            params=_surface_params(surfaces[surface_id]),
            provenance="surface",
            source_phase=f"{name}#{phase.index}",
        )


def _nearest_pivot(scene: SceneGraph, name: str) -> np.ndarray | None:
    """The upper endpoint of the nearest near-vertical surface, if any.

    A hanging thing swings about the top of whatever it hangs from; that is a
    geometric fact about strings and bars, not a fact about pendulums.
    """
    centre = np.array(box_centre(scene.objects[name].bbox_px))
    best, best_d = None, float("inf")
    for s in scene.surfaces:
        if s.kind not in (SurfaceKind.WALL, SurfaceKind.RAIL):
            continue
        top = np.array(s.p0_px if s.p0_px[1] <= s.p1_px[1] else s.p1_px)
        d = float(np.linalg.norm(centre - top))
        if d < best_d:
            best, best_d = top, d
    return best
