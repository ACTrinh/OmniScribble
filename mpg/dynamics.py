"""Per-DynamicType dynamics for the optimizer's rollout.

The optimizer perturbs object positions and has to keep the result feasible. How
"feasible" is defined depends on where an object's motion comes from, which is
exactly what ``DynamicType`` encodes -- so the projections here dispatch on it,
and on nothing else:

* **CONSTRAINED** motion is confined to a manifold. A ball on a ramp stays on the
  ramp; a pendulum bob stays on its arc. These are enforced as **hard
  projections** applied inside every sampled rollout, so the optimizer physically
  cannot trade them away against smoothness -- the failure mode a soft penalty
  invites. The projection re-resolves which surface is underfoot per frame, so an
  object rolling from a ramp onto the ground follows both in turn.

* **PASSIVE** and **ACTIVE** motion have no positional manifold to project onto;
  their physics (gravity, momentum, steering) is expressed through the cost terms
  and the initial trajectory. The only hard projections they receive are the two
  that hold for every object: frame 0 is pinned, and no effect may precede its
  cause.

Everything is vectorized over the MPPI sample batch. The compile step runs once
on numpy; the hot path is pure torch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .contracts import (
    GeometryConstraints,
    MotionProgram,
    SceneGraph,
    Timeline,
    box_centre,
)
from .types import DynamicType, MotionVerb

# Per-frame manifold mode.
FREE = 0       # no positional constraint (airborne, ballistic, free flight)
SURFACE = 1    # rests on / rolls along a support surface (re-resolved per frame)
CIRCLE = 2     # pivot or orbit: fixed radius about a centre

#: Verbs during which a supported object is momentarily *not* on its surface.
_AIRBORNE = frozenset({MotionVerb.FALL, MotionVerb.LAUNCH, MotionVerb.FLY, MotionVerb.BOUNCE})


@dataclass
class CompiledScene:
    """Everything the torch rollout needs, precomputed once on the CPU."""

    names: list[str]
    p_init: np.ndarray            # (N, T, 2) initial centres, px
    wh0: np.ndarray               # (N, 2) frozen sizes, px
    mode: np.ndarray              # (N, T) manifold mode per frame
    circle_centre: np.ndarray     # (N, T, 2)
    circle_radius: np.ndarray     # (N, T)
    priority: np.ndarray          # (N, T) intent weight, higher = hold harder
    # surfaces, shared by every SURFACE frame's nearest-surface search
    surf_p0: np.ndarray           # (S, 2)
    surf_dir: np.ndarray          # (S, 2) unit along-axis
    surf_normal: np.ndarray       # (S, 2) unit, supporting side
    surf_len: np.ndarray          # (S,)
    # causal links: (cause_idx, effect_idx, margin_px)
    causal: list[tuple[int, int, float]]
    # soft interaction pairs for the cost: (i, j, t0, t1, margin, attract)
    contact_pairs: list[tuple[int, int, int, int, float, bool]]
    canvas: tuple[float, float]
    unit_px: float
    num_frames: int

    @property
    def n(self) -> int:
        return len(self.names)


def _phase_windows(timeline: Timeline) -> dict[tuple[str, int], tuple[int, int]]:
    return {(w.object, w.phase_index): (w.t0, w.t1) for w in timeline.windows}


def compile_scene(
    scene: SceneGraph,
    program: MotionProgram,
    timeline: Timeline,
    geometry: GeometryConstraints,
    proposal,
    num_frames: int,
) -> CompiledScene:
    """Assemble the per-frame constraint plan from the stage contracts."""
    names = [n for n in proposal.boxes_px if n in scene.objects]
    n = len(names)
    idx = {name: i for i, name in enumerate(names)}

    p_init = np.zeros((n, num_frames, 2), dtype=np.float64)
    wh0 = np.zeros((n, 2), dtype=np.float64)
    for name, i in idx.items():
        boxes = np.asarray(proposal.boxes_px[name], dtype=np.float64)
        p_init[i, :, 0] = boxes[:, 0] + boxes[:, 2] / 2.0
        p_init[i, :, 1] = boxes[:, 1] + boxes[:, 3] / 2.0
        fp = geometry.footprints_px.get(name, [boxes[0, 2], boxes[0, 3]])
        wh0[i] = fp

    mode = np.zeros((n, num_frames), dtype=np.int64)
    circle_centre = np.zeros((n, num_frames, 2), dtype=np.float64)
    circle_radius = np.zeros((n, num_frames), dtype=np.float64)
    priority = np.ones((n, num_frames), dtype=np.float64)

    windows = _phase_windows(timeline)
    supported = {
        r.src for r in scene.relations if r.type in ("rests_on", "supports") and r.src in idx
    }
    # Also treat "supports" dst as supported object where src is the surface.
    supported |= {
        r.dst for r in scene.relations if r.type == "supports" and r.dst in idx
    }

    for name, i in idx.items():
        prog = program.programs.get(name)
        if prog is None:
            # No program: hold in place, but if it rests on a surface keep it there.
            if name in supported:
                mode[i, :] = SURFACE
            continue
        for phase in prog.phases:
            w = windows.get((name, phase.index))
            if w is None:
                continue
            t0, t1 = w
            sl = slice(t0, t1 + 1)
            priority[i, sl] = float(4 - int(np.clip(phase.priority, 1, 3)))  # 1->3 .. 3->1

            circ = _circle_for(phase, geometry, name)
            if circ is not None:
                mode[i, sl] = CIRCLE
                circle_centre[i, sl] = circ[0]
                circle_radius[i, sl] = circ[1]
            elif phase.motion_type in _AIRBORNE and phase.dynamic_type is DynamicType.PASSIVE:
                mode[i, sl] = FREE
            elif name in supported or phase.dynamic_type is DynamicType.CONSTRAINED:
                mode[i, sl] = SURFACE
            else:
                mode[i, sl] = FREE

    # Surfaces as arrays for the per-frame nearest-surface projection.
    surfs = scene.surfaces
    if surfs:
        surf_p0 = np.array([s.p0_px for s in surfs], dtype=np.float64)
        surf_p1 = np.array([s.p1_px for s in surfs], dtype=np.float64)
        surf_normal = np.array([s.normal_px for s in surfs], dtype=np.float64)
        axis = surf_p1 - surf_p0
        surf_len = np.linalg.norm(axis, axis=1)
        surf_dir = axis / np.clip(surf_len[:, None], 1e-9, None)
    else:
        surf_p0 = np.zeros((0, 2)); surf_dir = np.zeros((0, 2))
        surf_normal = np.zeros((0, 2)); surf_len = np.zeros((0,))

    causal: list[tuple[int, int, float]] = []
    for link in program.causal_links:
        if link.cause_object in idx and link.effect_object in idx:
            causal.append((idx[link.cause_object], idx[link.effect_object], 3.0))

    contact_pairs = _contact_pairs(scene, program, geometry, timeline, idx, num_frames)

    return CompiledScene(
        names=names,
        p_init=p_init,
        wh0=wh0,
        mode=mode,
        circle_centre=circle_centre,
        circle_radius=circle_radius,
        priority=priority,
        surf_p0=surf_p0,
        surf_dir=surf_dir,
        surf_normal=surf_normal,
        surf_len=surf_len,
        causal=causal,
        contact_pairs=contact_pairs,
        canvas=tuple(scene.canvas_px),
        unit_px=float(timeline.scale.unit_px),
        num_frames=num_frames,
    )


def _circle_for(phase, geometry: GeometryConstraints, name: str):
    from .types import ConstraintKind

    for c in geometry.constraints:
        if name not in c.objects:
            continue
        if c.source_phase not in (None, f"{name}#{phase.index}"):
            continue
        if c.kind is ConstraintKind.PIVOT:
            return np.array(c.params["pivot"], dtype=np.float64), float(c.params["length_px"])
        if c.kind is ConstraintKind.ORBIT:
            return np.array(c.params["center"], dtype=np.float64), float(c.params["radius_px"])
    return None


def _contact_pairs(scene, program, geometry, timeline, idx, num_frames):
    """Soft interaction terms: attract at declared contacts, repel otherwise."""
    from .types import ConstraintKind

    pairs: list[tuple[int, int, int, int, float, bool]] = []
    declared: set[frozenset[str]] = set()
    for c in geometry.constraints:
        if c.kind is ConstraintKind.CONTACT_AT and len(c.objects) == 2:
            a, b = c.objects
            if a in idx and b in idx:
                declared.add(frozenset({a, b}))
                margin = float(c.params.get("margin_px", 3.0))
                pairs.append((idx[a], idx[b], 0, num_frames - 1, margin, True))
    for c in geometry.constraints:
        if c.kind is ConstraintKind.NO_PENETRATE and len(c.objects) == 2:
            a, b = c.objects
            if a in idx and b in idx and frozenset({a, b}) not in declared:
                pairs.append((idx[a], idx[b], 0, num_frames - 1, 0.0, False))
    return pairs


# --------------------------------------------------------------------------- #
# Torch projections. P has shape (M, N, T, 2); all constraint tensors broadcast.
# --------------------------------------------------------------------------- #
@dataclass
class TorchScene:
    """The compiled plan moved onto a torch device once, for the hot loop."""

    p_init: torch.Tensor          # (N, T, 2)
    half: torch.Tensor            # (N, 2) half footprint
    mode: torch.Tensor            # (N, T) long
    circle_centre: torch.Tensor   # (N, T, 2)
    circle_radius: torch.Tensor   # (N, T)
    surf_p0: torch.Tensor         # (S, 2)
    surf_dir: torch.Tensor        # (S, 2)
    surf_normal: torch.Tensor     # (S, 2)
    surf_len: torch.Tensor        # (S,)
    causal: list[tuple[int, int, float]] = field(default_factory=list)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


def to_torch(cs: CompiledScene, device: torch.device) -> TorchScene:
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    return TorchScene(
        p_init=t(cs.p_init),
        half=t(cs.wh0) * 0.5,
        mode=t(cs.mode, torch.long),
        circle_centre=t(cs.circle_centre),
        circle_radius=t(cs.circle_radius),
        surf_p0=t(cs.surf_p0),
        surf_dir=t(cs.surf_dir),
        surf_normal=t(cs.surf_normal),
        surf_len=t(cs.surf_len),
        causal=cs.causal,
        device=device,
    )


def _project_surface(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:
    """Project SURFACE-mode points onto the support surface they rest on.

    Re-resolving the surface per frame -- rather than committing to the one under
    the object at frame 0 -- is what lets a ball roll off a ramp onto the ground
    within a single phase. Committing to frame 0 keeps it accelerating along the
    ramp direction after the ramp ends, straight off the canvas.

    Which surface applies is decided exactly as ``surfaces.find_support`` does, so
    the optimizer and the perception stage never disagree about where an object
    rests: rank on whether the point sits over the segment, then on which side of
    the surface it is on, and only then on proximity. Where a ramp meets the
    ground, this keeps a rolled-off object on the ground instead of snapping it
    back to the ramp it slightly overhangs.
    """
    S = ts.surf_p0.shape[0]
    if S == 0:
        return P

    M, N, T, _ = P.shape
    pts = P.reshape(-1, 2)                                   # (K, 2)
    rel = pts[:, None, :] - ts.surf_p0[None, :, :]           # (K, S, 2)
    along = (rel * ts.surf_dir[None]).sum(-1)                # (K, S)
    perp = (rel * ts.surf_normal[None]).sum(-1)              # (K, S)

    # Half-extent along each surface's normal: how far the centre rests above the
    # line. Uses the FIXED footprint, never the live box (the L1 rule).
    half = ts.half.reshape(N, 2)
    half_rep = half[None, :, None, :].expand(M, N, T, 2).reshape(-1, 2)  # (K, 2)
    offset = (half_rep[:, None, 0] * ts.surf_normal[None, :, 0].abs()
              + half_rep[:, None, 1] * ts.surf_normal[None, :, 1].abs())  # (K, S)
    overhang = half_rep.max(dim=1, keepdim=True).values                   # (K, 1)

    # A tight containment tolerance: a point past a surface's physical end must
    # not be projected onto its extrapolation. Where a ramp meets the ground, a
    # generous overhang lets the ramp keep claiming an object already 13 px past
    # its foot, projecting it onto the ramp line below the ground. Small here;
    # the object footprint keeps it visually seated.
    end_tol = 0.15 * _unit_from(ts)
    gap = perp - offset                                     # signed clearance
    contained = (along >= -end_tol) & (along <= ts.surf_len[None] + end_tol)
    supported = gap >= -0.1 * _unit_from(ts)
    tier = torch.where(contained, 0, 2) + torch.where(supported, 0, 1)     # 0..3
    rank = tier.float() * 1e6 + gap.abs()                   # tier dominates
    rank = torch.where(contained | supported, rank, torch.full_like(rank, 1e12))
    nearest = rank.argmin(dim=1)                            # (K,)

    k = torch.arange(pts.shape[0], device=P.device)
    valid = rank[k, nearest] < 1e11
    n_sel = ts.surf_normal[nearest]
    projected = pts - gap[k, nearest][:, None] * n_sel

    mode = ts.mode[None].expand(M, N, T).reshape(-1)
    do = (mode == SURFACE) & valid
    out = torch.where(do[:, None], projected, pts)
    return out.reshape(M, N, T, 2)


def _unit_from(ts: TorchScene) -> float:
    """A characteristic length for tolerances: the largest object half-extent."""
    return float(ts.half.max().item()) if ts.half.numel() else 20.0


def _project_circle(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:
    """Hold CIRCLE-mode points at a fixed radius about their centre.

    The radial component is removed; the angle is free. Radius comes from the
    geometry stage and is frozen, so a pendulum cannot slacken its own string.
    """
    is_circle = (ts.mode == CIRCLE)[None, :, :, None]
    rel = P - ts.circle_centre[None]
    r = rel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    projected = ts.circle_centre[None] + rel * (ts.circle_radius[None, :, :, None] / r)
    return torch.where(is_circle, projected, P)


def project(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:
    """Apply every hard projection, in dependency order.

    Frame 0 is pinned first and last: the manifold and causal steps may nudge it,
    and the initial box is ground truth that must not move.
    """
    P = P.clone()
    P[:, :, 0, :] = ts.p_init[None, :, 0, :]

    P = _project_circle(P, ts)
    P = _project_surface(P, ts)
    P = _apply_causal(P, ts)

    P[:, :, 0, :] = ts.p_init[None, :, 0, :]
    return P


def _apply_causal(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:
    """No effect before its cause: freeze a struck object until it is reached.

    For each link, find the first frame the cause's box overlaps the effect's,
    then reset the effect's earlier frames to its frame-0 position. Enforced as a
    projection, not a penalty: as a penalty it loses to smoothness and the struck
    object creeps forward before contact.
    """
    for cause, effect, margin in ts.causal:
        hc = ts.half[cause]
        he = ts.half[effect]
        gap = _box_gap_series(P[:, cause], hc, P[:, effect], he)  # (M, T)
        touching = gap <= margin
        # First contact frame per sample; T (no contact) if never.
        T = P.shape[2]
        idx = torch.where(
            touching.any(dim=1),
            touching.float().argmax(dim=1),
            torch.full((P.shape[0],), T, device=P.device, dtype=torch.long),
        )
        frames = torch.arange(T, device=P.device)[None, :]     # (1, T)
        before = frames < idx[:, None]                          # (M, T)
        eff0 = ts.p_init[None, effect, 0, :]                    # (1, 2)
        P[:, effect] = torch.where(before[:, :, None], eff0[:, None, :], P[:, effect])
    return P


def _box_gap_series(
    ca: torch.Tensor, ha: torch.Tensor, cb: torch.Tensor, hb: torch.Tensor
) -> torch.Tensor:
    """Per-frame signed box gap between two centre series. Matches contracts.box_gap.

    ca, cb: (M, T, 2) centres; ha, hb: (2,) half extents.
    """
    d = (ca - cb).abs()
    sep = d - (ha + hb)[None, None, :]
    dx, dy = sep[..., 0], sep[..., 1]
    outside = (dx > 0) & (dy > 0)
    corner = torch.sqrt(dx.clamp_min(0) ** 2 + dy.clamp_min(0) ** 2)
    inside = torch.maximum(dx, dy)
    return torch.where(outside, corner, inside)
