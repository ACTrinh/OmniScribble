from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROMPTS_DIR = BASE_DIR / "mpg" / "llm" / "prompts"
MOCK_RESPONSE_DIR = BASE_DIR / "mock-response"
OUTPUTS_DIR = BASE_DIR / "outputs"

PERCEPTION_PYTHON = Path(os.environ.get("MPG_PERCEPTION_PYTHON", ""))
GSA_DIR = BASE_DIR / "Grounded-Segment-Anything"
GDINO_HF_ID = "IDEA-Research/grounding-dino-tiny"
SAM2_HF_ID = "facebook/sam2.1-hiera-small"

@dataclass
class MPGConfig:

    sketch: str = ""
    caption: str = ""
    data_dir: Path = DATA_DIR
    output_dir: Path | None = None
    num_frames: int = 20
    canvas: tuple[float, float] = (256.0, 256.0)
    seed: int = 0
    debug: bool = False
    write: bool = True

    model: str = "gemini-3.7-flash"
    use_mock: bool = False
    k_candidates: int = 3
    program_temperatures: tuple[float, ...] = (0.2, 0.7, 1.0)
    program_seeds: tuple[int, ...] = (11, 22, 33)
    repair_threshold: float = 0.6
    max_output_tokens: int = 8192

    verifiers: tuple[str, ...] = (
        "structural",
        "scene_graph_consistency",
        "physics_plausibility",
        "temporal_consistency",
        "caption_coverage",
        "llm_critic",
        "vlm_consistency",
    )
    verifier_weights: dict[str, float] = field(
        default_factory=lambda: {
            "structural": 0.18,
            "scene_graph_consistency": 0.12,
            "physics_plausibility": 0.15,
            "temporal_consistency": 0.10,
            "caption_coverage": 0.20,
            "llm_critic": 0.15,
            "vlm_consistency": 0.10,
        }
    )
    low_consensus_threshold: float = 0.34

    use_detector: bool = False
    detector_box_threshold: float = 0.15
    detector_text_threshold: float = 0.15

    stroke_mask_frac: float = 0.5

    stroke_samples: int = 24

    linearity_min: float = 0.90

    flatness_max: float = 0.025

    min_segment_frac: float = 0.06

    collinear_eps_frac: float = 0.05

    collinear_merge_frac: float = 0.18
    ground_incline_max_deg: float = 15.0
    wall_incline_min_deg: float = 75.0

    contact_eps_px: float = 3.0

    attach_iou_min: float = 0.15

    max_segment_degree: int = 5
    restitution: float = 0.2
    friction: float = 0.98

    fall_fraction: float = 0.55
    active_speed_units: float = 0.9
    active_accel_units: float = 0.35
    window_slack: int = 1

    mppi_iters: int = 30
    mppi_samples: int = 512
    mppi_sigma_frac: float = 0.06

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

    intent_freq_cutoff: float = 3.0

    accept_threshold: float = 0.70
    render_for_validation: bool = False

    legacy_step3: bool = False
    stop_after: int = 8

    @property
    def sketch_dir(self) -> Path:
        return self.data_dir / self.sketch

    @property
    def out_dir(self) -> Path:
        return Path(self.output_dir) / self.sketch if self.output_dir else self.sketch_dir

    def path(self, suffix: str) -> Path:
        return self.sketch_dir / f"{self.sketch}{suffix}"

    def out_path(self, suffix: str) -> Path:
        return self.out_dir / f"{self.sketch}{suffix}"
