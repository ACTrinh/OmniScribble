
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

FREE = 0
SURFACE = 1
CIRCLE = 2

_AIRBORNE = frozenset({MotionVerb.FALL, MotionVerb.LAUNCH, MotionVerb.FLY, MotionVerb.BOUNCE})

@dataclass
class CompiledScene:

    names: list[str]
    p_init: np.ndarray
    wh0: np.ndarray
    mode: np.ndarray
    circle_centre: np.ndarray
    circle_radius: np.ndarray
    priority: np.ndarray

    surf_p0: np.ndarray
    surf_dir: np.ndarray
    surf_normal: np.ndarray
    surf_len: np.ndarray

    causal: list[tuple[int, int, float]]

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

    supported |= {
        r.dst for r in scene.relations if r.type == "supports" and r.dst in idx
    }

    for name, i in idx.items():
        prog = program.programs.get(name)
        if prog is None:

            if name in supported:
                mode[i, :] = SURFACE
            continue
        for phase in prog.phases:
            w = windows.get((name, phase.index))
            if w is None:
                continue
            t0, t1 = w
            sl = slice(t0, t1 + 1)
            priority[i, sl] = float(4 - int(np.clip(phase.priority, 1, 3)))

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

@dataclass
class TorchScene:

    p_init: torch.Tensor
    half: torch.Tensor
    mode: torch.Tensor
    circle_centre: torch.Tensor
    circle_radius: torch.Tensor
    surf_p0: torch.Tensor
    surf_dir: torch.Tensor
    surf_normal: torch.Tensor
    surf_len: torch.Tensor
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

    S = ts.surf_p0.shape[0]
    if S == 0:
        return P

    M, N, T, _ = P.shape
    pts = P.reshape(-1, 2)
    rel = pts[:, None, :] - ts.surf_p0[None, :, :]
    along = (rel * ts.surf_dir[None]).sum(-1)
    perp = (rel * ts.surf_normal[None]).sum(-1)

    half = ts.half.reshape(N, 2)
    half_rep = half[None, :, None, :].expand(M, N, T, 2).reshape(-1, 2)
    offset = (half_rep[:, None, 0] * ts.surf_normal[None, :, 0].abs()
              + half_rep[:, None, 1] * ts.surf_normal[None, :, 1].abs())
    overhang = half_rep.max(dim=1, keepdim=True).values

    end_tol = 0.15 * _unit_from(ts)
    gap = perp - offset
    contained = (along >= -end_tol) & (along <= ts.surf_len[None] + end_tol)
    supported = gap >= -0.1 * _unit_from(ts)
    tier = torch.where(contained, 0, 2) + torch.where(supported, 0, 1)
    rank = tier.float() * 1e6 + gap.abs()
    rank = torch.where(contained | supported, rank, torch.full_like(rank, 1e12))
    nearest = rank.argmin(dim=1)

    k = torch.arange(pts.shape[0], device=P.device)
    valid = rank[k, nearest] < 1e11
    n_sel = ts.surf_normal[nearest]
    projected = pts - gap[k, nearest][:, None] * n_sel

    mode = ts.mode[None].expand(M, N, T).reshape(-1)
    do = (mode == SURFACE) & valid
    out = torch.where(do[:, None], projected, pts)
    return out.reshape(M, N, T, 2)

def _unit_from(ts: TorchScene) -> float:

    return float(ts.half.max().item()) if ts.half.numel() else 20.0

def _project_circle(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:

    is_circle = (ts.mode == CIRCLE)[None, :, :, None]
    rel = P - ts.circle_centre[None]
    r = rel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    projected = ts.circle_centre[None] + rel * (ts.circle_radius[None, :, :, None] / r)
    return torch.where(is_circle, projected, P)

def project(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:

    P = P.clone()
    P[:, :, 0, :] = ts.p_init[None, :, 0, :]

    P = _project_circle(P, ts)
    P = _project_surface(P, ts)
    P = _apply_causal(P, ts)

    P[:, :, 0, :] = ts.p_init[None, :, 0, :]
    return P

def _apply_causal(P: torch.Tensor, ts: TorchScene) -> torch.Tensor:

    for cause, effect, margin in ts.causal:
        hc = ts.half[cause]
        he = ts.half[effect]
        gap = _box_gap_series(P[:, cause], hc, P[:, effect], he)
        touching = gap <= margin

        T = P.shape[2]
        idx = torch.where(
            touching.any(dim=1),
            touching.float().argmax(dim=1),
            torch.full((P.shape[0],), T, device=P.device, dtype=torch.long),
        )
        frames = torch.arange(T, device=P.device)[None, :]
        before = frames < idx[:, None]
        eff0 = ts.p_init[None, effect, 0, :]
        P[:, effect] = torch.where(before[:, :, None], eff0[:, None, :], P[:, effect])
    return P

def _box_gap_series(
    ca: torch.Tensor, ha: torch.Tensor, cb: torch.Tensor, hb: torch.Tensor
) -> torch.Tensor:

    d = (ca - cb).abs()
    sep = d - (ha + hb)[None, None, :]
    dx, dy = sep[..., 0], sep[..., 1]
    outside = (dx > 0) & (dy > 0)
    corner = torch.sqrt(dx.clamp_min(0) ** 2 + dy.clamp_min(0) ** 2)
    inside = torch.maximum(dx, dy)
    return torch.where(outside, corner, inside)
