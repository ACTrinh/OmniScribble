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

    sketch: str = ""
    caption: str = ""
    data_dir: Path = DATA_DIR
    output_dir: Path | None = None
    num_frames: int = 40
    reference_frames: int = 20
    """Canonical physics sampling used to define the clip duration.

    Changing ``num_frames`` changes only output sampling. Velocities and
    accelerations remain expressed per canonical frame, so 20- and 40-frame
    renders cover the same physical interval.
    """
    canvas_px: tuple[float, float] = (256.0, 256.0)
    seed: int = 0
    debug: bool = False
    write: bool = True
    stop_after: int = 9

    ignore_static: bool = False
    """Pretend ``<sketch>_static.txt`` is absent.

    Only useful for demonstrating what it buys: with the declaration ignored, a
    semantic map that names the ground yields no support surfaces and the whole
    scene free-falls together."""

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

    model: str = "gemini-3.7-flash"
    use_mock: bool = False
    k_candidates: int = 3
    program_temperatures: tuple[float, ...] = (0.2, 0.7, 1.0)
    program_seeds: tuple[int, ...] = (11, 22, 33)
    max_output_tokens: int = 8192

    min_window_frames: int = 2
    event_slack_frames: float = 1.5
    gravity_log_tolerance: float = math.log(3.0)
    """Above this weighted log-spread the gravity witnesses are contradictory."""

    fall_fraction: float = 0.55
    """Fallback drop height, as a fraction of canvas height, when no witness exists."""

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

    substeps: int = 8
    """Integration substeps per frame. Events are bisected inside a substep."""

    event_bisection_iters: int = 24
    baumgarte: float = 0.2
    """Constraint stabilisation coefficient in the KKT right-hand side."""

    motion_threshold: float = 0.01
    """World units per frame below which an object counts as at rest."""

    collision_speed_scale: float = 1.5
    cannon_launch_speed_scale: float = 1.6
    curved_track_speed_scale: float = 2.0
    fast_ramp_exit_speed_scale: float = 16.0
    halfway_climb_speed_scale: float = 0.65
    halfway_release_speed_scale: float = 0.1
    halfway_fall_gravity_scale: float = 4.0
    """Semantic initial-speed boosts for energetic motions.

    These multipliers preserve the geometry-derived direction/runway while making
    explicit collisions, cannon fire and curved-track motion visually decisive.
    """

    tip_kick_speed: float = 0.14
    """Tangential kick when a scheduled tipping phase becomes active."""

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

    warn_fraction: float = 0.5
    """Severity above which a constraint is WARN, and 1.0 above which it FAILs."""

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

    max_replans: int = 2
    iis_budget: int = 24
    """Feasibility-oracle calls allowed per deletion-filter pass."""

    oriented_bbox: bool = False
    """When False, project the unrotated footprint, preserving the OmniScribble
    contract's constant per-object box size. True opts into rotation-aware boxes."""

    accept_threshold: float = 0.70

    @property
    def frame_dt(self) -> float:
        """Physical time between output frames, in canonical-frame units."""
        return float(max(self.reference_frames - 1, 1)) / float(
            max(self.num_frames - 1, 1)
        )

    def frame_duration(self, intervals: int | float) -> float:
        """Convert output-frame intervals to physical clip time."""
        return max(float(intervals), 1.0) * self.frame_dt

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
