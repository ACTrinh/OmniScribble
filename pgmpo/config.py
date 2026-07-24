"""Configuration for PG-MPO.

One dataclass, grouped by pipeline stage, with every value that could otherwise
become a magic number in a module. Tolerances are in **world units** (multiples
of the scene's characteristic length) so that they are resolution-independent —
a 256px and a 1024px rendering of the same sketch produce the same physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MOCK_RESPONSE_DIR = BASE_DIR / "mock-response"


@dataclass
class PGConfig:
    """Settings for one PG-MPO run."""

    # -- identity ----------------------------------------------------------
    sketch: str = ""
    caption: str = ""
    data_dir: Path = DATA_DIR
    output_dir: Path | None = None
    num_frames: int = 20
    canvas_px: tuple[float, float] = (256.0, 256.0)
    seed: int = 0
    debug: bool = False
    write: bool = True
    stop_after: int = 9

    # -- stage 1: scene graph ---------------------------------------------
    stroke_samples: int = 24
    """Points sampled per stroke when discretising the SVG."""

    linearity_min: float = 0.90
    flatness_max: float = 0.025
    min_segment_frac: float = 0.06
    collinear_eps_frac: float = 0.05
    collinear_merge_frac: float = 0.18
    ground_incline_max_deg: float = 15.0
    wall_incline_min_deg: float = 75.0
    attach_iou_min: float = 0.15
    density: float = 1.0
    """Uniform areal density. Only mass *ratios* matter, so the value is a gauge."""

    alpha_frac: float = 0.35
    """Alpha-shape scale, as a fraction of an object's characteristic size.

    Raised automatically per object to the smallest value at which the complex
    is connected and covers every sample, so it is a floor rather than a tuned
    threshold."""

    simplify_frac: float = 0.02
    """Douglas-Peucker tolerance for the outline, as a fraction of object size.

    The single number that trades shape fidelity against the number of convex
    parts. At 0.02 the nine scenes yield at most 7 parts per body and a drawn
    disc still integrates to within 3% of ``I = m r^2 / 2``."""

    resting_gap: float = 0.09
    """World-unit clearance below which an object counts as resting on a surface."""

    # -- stage 2: planner --------------------------------------------------
    model: str = "gemini-flash-latest"
    use_mock: bool = False
    k_candidates: int = 3
    program_temperatures: tuple[float, ...] = (0.2, 0.7, 1.0)
    program_seeds: tuple[int, ...] = (11, 22, 33)
    max_output_tokens: int = 8192

    # -- stage 2b: temporal network ---------------------------------------
    min_window_frames: int = 2
    event_slack_frames: float = 1.5
    gravity_log_tolerance: float = math.log(3.0)
    """Above this weighted log-spread the gravity witnesses are contradictory."""

    fall_fraction: float = 0.55
    """Fallback drop height, as a fraction of canvas height, when no witness exists."""

    # -- stage 3: compiler -------------------------------------------------
    contact_eps: float = 0.09
    """World-unit gap at which two bodies count as touching."""

    restitution: float = 0.2
    friction: float = 0.35
    restitution_slack: float = 0.15
    friction_slack: float = 0.15
    """Half-widths of the bounded priors the optimizer may move e and mu within."""

    tol_support: float = 0.05
    tol_contact: float = 0.09
    tol_velocity: float = 0.05
    tol_canvas: float = 0.02
    tol_order: float = 0.5
    """Default constraint tolerances, in world units (frames for ordering)."""

    # -- stage 5: rollout --------------------------------------------------
    substeps: int = 8
    """Integration substeps per frame. Events are bisected inside a substep."""

    event_bisection_iters: int = 24
    baumgarte: float = 0.2
    """Constraint stabilisation coefficient in the KKT right-hand side."""

    motion_threshold: float = 0.01
    """World units per frame below which an object counts as at rest."""

    carry_release_frac: float = 0.45
    """When a carried body is later released (a bomb dropped from a plane), the
    fraction of the clip at which the attachment lets go — early enough that the
    body has runway to fall. A body carried to the end (a ball on a skateboard) is
    not released."""

    round_elongation_max: float = 0.5
    """Shape anisotropy (in ``[0, 1]``) below which a body is treated as round.

    A round body rolls (spin ties to speed) and can be knocked; an elongated body
    (above this) translates without tumbling — a car or a skateboard slides level
    rather than cartwheeling — and, when it is fixed scenery, is immovable. This
    is a geometric threshold, not an object category."""

    max_speed: float = 3.0
    """World units per frame. Bounds the impulse search space."""

    # -- stage 6: verifier -------------------------------------------------
    warn_fraction: float = 0.5
    """Severity above which a constraint is WARN, and 1.0 above which it FAILs."""

    # -- stage 7: optimizer ------------------------------------------------
    # Each MPPI sample is a full state rollout (~0.2 s), so the budget is sized
    # for a tractable per-scene wall-clock rather than the hundreds of samples a
    # differentiable problem would allow. Projection restoration carries the
    # cheap deterministic repairs; MPPI handles the rest.
    outer_iters: int = 3
    mppi_iters: int = 3
    mppi_samples: int = 16
    mppi_temperature: float = 0.35
    mppi_sigma_decay: float = 0.9
    mppi_sigma_floor: float = 0.15
    mppi_patience: int = 3
    al_rho0: float = 1.0
    al_rho_growth: float = 4.0
    al_rho_max: float = 1e4
    al_progress: float = 0.75
    """Penalty grows when the residual fails to shrink to this fraction."""

    projection_iters: int = 12
    task_weights: dict[str, float] = field(
        default_factory=lambda: {
            "effort": 0.05,
            "smooth": 0.10,
            "prior": 0.02,
            "gravity": 0.50,
        }
    )

    # -- stage 8: replanner ------------------------------------------------
    max_replans: int = 2
    iis_budget: int = 24
    """Feasibility-oracle calls allowed per deletion-filter pass."""

    # -- stage 9: projection -----------------------------------------------
    oriented_bbox: bool = False
    """When False, project the unrotated footprint, preserving the OmniScribble
    contract's constant per-object box size. True opts into rotation-aware boxes."""

    accept_threshold: float = 0.70

    # -- paths -------------------------------------------------------------

    @property
    def sketch_dir(self) -> Path:
        return self.data_dir / self.sketch

    @property
    def out_dir(self) -> Path:
        return Path(self.output_dir) / self.sketch if self.output_dir else self.sketch_dir

    def path(self, suffix: str) -> Path:
        """Input path, e.g. ``cfg.path(".svg")``."""
        return self.sketch_dir / f"{self.sketch}{suffix}"

    def out_path(self, suffix: str) -> Path:
        """Output path, e.g. ``cfg.out_path("_traj.txt")``."""
        return self.out_dir / f"{self.sketch}{suffix}"
