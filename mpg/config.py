"""Pipeline configuration.

House style for this repo is plain constants plus argparse (there is no
hydra/omegaconf anywhere in the lab), so this is a dataclass with defaults rather
than a config framework.

Every threshold that could plausibly need tuning lives here rather than as a
literal buried in a stage, because the research claim is that the system is
generic: a magic number inside a stage is a hidden object-specific rule waiting
to happen. Thresholds are expressed as *fractions of a scene-derived length*
(``unit_px`` or canvas width) wherever possible, so they transfer across sketches
drawn at different sizes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROMPTS_DIR = BASE_DIR / "mpg" / "llm" / "prompts"
MOCK_RESPONSE_DIR = BASE_DIR / "mock-response"
OUTPUTS_DIR = BASE_DIR / "outputs"

#: Perception runs in its own interpreter. GroundingDINO needs transformers>=4.51
#: while the `animate` env pins transformers 4.36.2 / diffusers 0.30.3, which the
#: Step-4 SDS loss depends on. Upgrading in place would risk the one part of the
#: system we were told not to touch, so we cross a process boundary instead.
PERCEPTION_PYTHON = Path(os.environ.get("MPG_PERCEPTION_PYTHON", ""))
GSA_DIR = BASE_DIR / "Grounded-Segment-Anything"
GDINO_HF_ID = "IDEA-Research/grounding-dino-tiny"
SAM2_HF_ID = "facebook/sam2.1-hiera-small"


@dataclass
class MPGConfig:
    """One config object threaded through every stage."""

    sketch: str = ""
    data_dir: Path = DATA_DIR
    num_frames: int = 20
    canvas: tuple[float, float] = (256.0, 256.0)
    seed: int = 0
    debug: bool = False
    write: bool = True

    # ---- LLM -------------------------------------------------------------- #
    model: str = "gemini-2.5-flash"
    use_mock: bool = False
    k_candidates: int = 3
    program_temperatures: tuple[float, ...] = (0.2, 0.7, 1.0)
    program_seeds: tuple[int, ...] = (11, 22, 33)
    repair_threshold: float = 0.6
    max_output_tokens: int = 8192

    # ---- Stage 3 verifiers ------------------------------------------------ #
    verifiers: tuple[str, ...] = (
        "structural",
        "scene_graph_consistency",
        "physics_plausibility",
        "temporal_consistency",
        "llm_critic",
        "vlm_consistency",
    )
    verifier_weights: dict[str, float] = field(
        default_factory=lambda: {
            "structural": 0.20,
            "scene_graph_consistency": 0.15,
            "physics_plausibility": 0.15,
            "temporal_consistency": 0.10,
            "llm_critic": 0.25,
            "vlm_consistency": 0.15,
        }
    )
    low_consensus_threshold: float = 0.34

    # ---- Stage 1 perception ---------------------------------------------- #
    use_detector: bool = False
    detector_box_threshold: float = 0.15
    detector_text_threshold: float = 0.15
    #: Fraction of a stroke's sampled points that must fall inside a mask.
    stroke_mask_frac: float = 0.5

    # ---- Stage 5 geometry ------------------------------------------------- #
    #: Bezier samples per stroke. 24 resolves the curvature of these sketches
    #: without making the clustering step expensive.
    stroke_samples: int = 24
    #: 1 - sigma1/sigma0 of the sampled points' PCA. Validated against real data:
    #: the physic ramp strokes score 0.96-0.99, its ground 0.985.
    linearity_min: float = 0.90
    #: RMS perpendicular deviation / length. Retrace-invariant, unlike
    #: chord/arclength: these sketches are hand-drawn, and a retraced straight
    #: line scores badly on chord/arclength while staying perfectly straight.
    #: Measured on real data: structural strokes <=0.022, curved objects >=0.027.
    flatness_max: float = 0.025
    #: Minimum chord as a fraction of canvas width, to ignore short detail strokes.
    min_segment_frac: float = 0.06
    #: DBSCAN eps in Hough (theta-scaled, rho) space, as a fraction of canvas width.
    collinear_eps_frac: float = 0.05
    #: Endpoint gap along the line below which two collinear fragments merge.
    collinear_merge_frac: float = 0.18
    ground_incline_max_deg: float = 15.0
    wall_incline_min_deg: float = 75.0
    #: Gap below which an object counts as resting on a surface.
    contact_eps_px: float = 3.0
    #: Frame-0 IoU above which two objects are treated as attached.
    attach_iou_min: float = 0.15

    # ---- Stage 6/7 trajectory -------------------------------------------- #
    max_segment_degree: int = 5
    restitution: float = 0.2
    friction: float = 0.98
    #: Fraction of the clip a canvas-spanning free fall should take. Sets gravity.
    fall_fraction: float = 0.55
    active_speed_units: float = 0.9
    active_accel_units: float = 0.35
    window_slack: int = 1

    # ---- Stage 7 MPPI ----------------------------------------------------- #
    mppi_iters: int = 30
    mppi_samples: int = 512
    mppi_sigma_frac: float = 0.06
    #: Gaussian correlation length across control indices, so a perturbation is a
    #: smooth bump over a segment rather than per-frame jitter.
    mppi_corr_len: float = 1.5
    mppi_sigma_decay: float = 0.94
    mppi_sigma_floor: float = 0.15
    mppi_patience: int = 6
    mppi_device: str = "cuda"
    cost_weights: dict[str, float] = field(
        default_factory=lambda: {
            "smooth": 1.0,
            "jerk": 0.3,
            "boundary": 30.0,
            "geometry": 20.0,
            "contact": 15.0,
            "nopenetrate": 20.0,
            "discontinuity": 5.0,
            "dynamics": 10.0,
            "anchor": 8.0,
            "intent": 2.0,
        }
    )
    #: DCT cutoff for the intent prior: low temporal frequencies (the program's
    #: intent) are expensive to change, high ones (jitter) are cheap.
    intent_freq_cutoff: float = 3.0

    # ---- Stage 8 validation ---------------------------------------------- #
    accept_threshold: float = 0.70
    render_for_validation: bool = False

    # ---- Escape hatches --------------------------------------------------- #
    legacy_step3: bool = False
    stop_after: int = 8

    @property
    def sketch_dir(self) -> Path:
        return self.data_dir / self.sketch

    def path(self, suffix: str) -> Path:
        """`_traj.txt` -> data/<sketch>/<sketch>_traj.txt"""
        return self.sketch_dir / f"{self.sketch}{suffix}"
