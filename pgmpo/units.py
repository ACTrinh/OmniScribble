"""World frame, camera model, and nondimensionalisation.

A sketch carries no absolute scale, so an absolute metric frame would be
fictitious. PG-MPO therefore works in a *similarity-normalised* world frame:

* length unit ``L`` = the scene's characteristic length in pixels,
* time unit ``T`` = one frame,
* frame ``W`` = origin at the canvas bottom-left, **y up**, isotropic scale.

Every physical quantity downstream is dimensionless. Gravity becomes the single
dimensionless scene parameter ``g_hat = g * T**2 / L`` — an inverse Froude
number — estimated by :func:`solve_gravity` and refined by the optimizer.

This module and :mod:`pgmpo.bbox_projection` are the only places that know what
a pixel is. See ``docs/PG-MPO-DESIGN.md`` section 5.1.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Camera(BaseModel):
    """Orthographic camera: the fixed affine map between pixels and world.

    Pixel space is the SVG convention (origin top-left, y down). World space is
    the physics convention (origin bottom-left, y up), scaled so that one world
    unit equals :attr:`length_px` pixels.

    The map is affine and invertible, so the whole pipeline is exactly
    equivariant to canvas translation and scale — a property asserted by
    ``tests/pgmpo/test_units.py``.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    canvas_px: tuple[float, float] = (256.0, 256.0)
    """Canvas width and height in pixels."""

    length_px: float = Field(default=32.0, gt=0.0)
    """``L``: one world unit, in pixels. The scene's characteristic length."""

    origin_px: tuple[float, float] | None = None
    """Pixel coordinates of the world origin. Defaults to the bottom-left corner."""

    @property
    def origin(self) -> np.ndarray:
        """World origin in pixel coordinates, as a 2-vector."""
        if self.origin_px is not None:
            return np.asarray(self.origin_px, dtype=np.float64)
        return np.array([0.0, float(self.canvas_px[1])], dtype=np.float64)

    # -- point maps --------------------------------------------------------

    def to_world(self, p_px: np.ndarray) -> np.ndarray:
        """Map pixel points ``(..., 2)`` to world points ``(..., 2)``."""
        p = np.asarray(p_px, dtype=np.float64)
        out = (p - self.origin) / self.length_px
        out[..., 1] = -out[..., 1]
        return out

    def to_pixels(self, p_world: np.ndarray) -> np.ndarray:
        """Map world points ``(..., 2)`` to pixel points ``(..., 2)``."""
        p = np.array(p_world, dtype=np.float64, copy=True)
        p[..., 1] = -p[..., 1]
        return p * self.length_px + self.origin

    # -- vector maps (no translation) --------------------------------------

    def vec_to_world(self, v_px: np.ndarray) -> np.ndarray:
        """Map a pixel *displacement* to world. Flips y, does not translate."""
        v = np.array(v_px, dtype=np.float64, copy=True) / self.length_px
        v[..., 1] = -v[..., 1]
        return v

    def vec_to_pixels(self, v_world: np.ndarray) -> np.ndarray:
        """Map a world *displacement* to pixels. Flips y, does not translate."""
        v = np.array(v_world, dtype=np.float64, copy=True)
        v[..., 1] = -v[..., 1]
        return v * self.length_px

    # -- scalar maps -------------------------------------------------------

    def len_to_world(self, d_px: float) -> float:
        """Map a pixel length to world units."""
        return float(d_px) / self.length_px

    def len_to_pixels(self, d_world: float) -> float:
        """Map a world length to pixels."""
        return float(d_world) * self.length_px

    # -- domain ------------------------------------------------------------

    @property
    def canvas_world(self) -> tuple[float, float, float, float]:
        """Canvas bounds in world coordinates as ``(x_min, y_min, x_max, y_max)``."""
        corners = self.to_world(
            np.array(
                [[0.0, 0.0], [self.canvas_px[0], self.canvas_px[1]]], dtype=np.float64
            )
        )
        x_min, x_max = sorted((float(corners[0, 0]), float(corners[1, 0])))
        y_min, y_max = sorted((float(corners[0, 1]), float(corners[1, 1])))
        return x_min, y_min, x_max, y_max


class GravityWitness(BaseModel):
    """One piece of scene evidence for the dimensionless gravity ``g_hat``.

    A witness is any primitive whose geometry and duration jointly determine an
    acceleration: a fall through height ``d`` over ``n`` frames gives
    ``g_hat = 2d / n**2``; a roll of distance ``d`` down an incline ``alpha``
    gives ``g_hat = 2d / (n**2 sin(alpha))``.
    """

    model_config = ConfigDict(extra="forbid")

    source: str
    """Node id of the primitive that witnessed this value."""

    distance: float = Field(gt=0.0)
    """Travelled distance in world units."""

    frames: int = Field(gt=0)
    """Frames available for the travel."""

    sin_incline: float = Field(default=1.0, gt=0.0, le=1.0)
    """``sin(alpha)`` of the driving component; 1 for free fall."""

    weight: float = Field(default=1.0, gt=0.0)
    """Confidence in this witness; used as the least-squares weight."""

    @property
    def g_hat(self) -> float:
        """The gravity implied by this witness alone."""
        return 2.0 * self.distance / (self.sin_incline * float(self.frames) ** 2)


class GravityEstimate(BaseModel):
    """Consensus gravity with a spread that doubles as a consistency test."""

    model_config = ConfigDict(extra="forbid")

    g_hat: float = Field(gt=0.0)
    """Weighted log-least-squares consensus over the witnesses."""

    log_spread: float = 0.0
    """Weighted standard deviation of ``log g_hat`` across witnesses."""

    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    """``exp(-log_spread)``: 1 when the witnesses agree exactly."""

    n_witnesses: int = 0
    consistent: bool = True
    """False when the spread exceeds the tolerance — a temporal contradiction."""

    witnesses: list[GravityWitness] = Field(default_factory=list)


def solve_gravity(
    witnesses: list[GravityWitness],
    *,
    default: float,
    log_spread_tolerance: float = math.log(3.0),
) -> GravityEstimate:
    """Estimate the dimensionless gravity from scene evidence.

    Each witness constrains the same scalar, so the estimate is a weighted
    least-squares fit in log space (equivalently a weighted geometric mean),
    which is the maximum-likelihood estimator under multiplicative noise — the
    right noise model for a quantity that is a ratio of measured lengths to
    squared frame counts.

    This replaces ``mpg.temporal._solve_gravity``'s ``max(candidates)``, which
    silently let the single most extreme witness set the scene's physics and
    could not report disagreement at all.

    Args:
        witnesses: Evidence gathered from gravity-driven primitives.
        default: Fallback used when there is no evidence.
        log_spread_tolerance: Above this weighted log-spread the witnesses are
            declared mutually inconsistent, which the caller routes to the
            replanner as a temporal contradiction rather than averaging away.

    Returns:
        The consensus estimate, its spread, and whether it is consistent.
    """
    usable = [w for w in witnesses if w.g_hat > 0.0 and math.isfinite(w.g_hat)]
    if not usable:
        return GravityEstimate(
            g_hat=float(default), log_spread=0.0, confidence=0.3, n_witnesses=0
        )

    logs = np.array([math.log(w.g_hat) for w in usable], dtype=np.float64)
    wts = np.array([w.weight for w in usable], dtype=np.float64)
    mean = float(np.average(logs, weights=wts))
    spread = float(np.sqrt(np.average((logs - mean) ** 2, weights=wts)))

    return GravityEstimate(
        g_hat=float(math.exp(mean)),
        log_spread=spread,
        confidence=float(math.exp(-spread)),
        n_witnesses=len(usable),
        consistent=spread <= log_spread_tolerance,
        witnesses=usable,
    )
