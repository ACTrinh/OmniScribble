from __future__ import annotations

from pathlib import Path
import re

BASE_DIR               = Path(__file__).resolve().parent
MOSKETCH_PROCESSED_DIR = BASE_DIR / "data" / "processed"
INDEX_HTML             = BASE_DIR / "index.html"
ASSETS_DIR             = BASE_DIR / "assets"
GSA_DIR                = BASE_DIR / "Grounded-Segment-Anything"
CLIPASSO_DIR           = BASE_DIR / "CLIPasso"
STROKE_ASSIGN          = GSA_DIR / "stroke_assignment.py"
CLIPASSO_RUN           = CLIPASSO_DIR / "run_object_sketching.py"
PROMPTS_DIR            = BASE_DIR / "prompts"
GDINO_CONFIG           = GSA_DIR / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
GDINO_CHECKPOINT       = GSA_DIR / "groundingdino_swint_ogc.pth"
SAM_CHECKPOINT         = GSA_DIR / "sam_vit_h_4b8939.pth"
OUTPUT_DIR             = BASE_DIR / "MoSketch" / "output"

VALID_SKETCH   = re.compile(r"^[A-Za-z0-9_-]+$")
VALID_PROMPT_ID = re.compile(r"^[A-Za-z0-9_-]+$")
