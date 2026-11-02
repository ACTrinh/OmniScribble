from fastapi import APIRouter, Request, HTTPException, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import shutil
import json
import os

from config import INDEX_HTML, BASE_DIR, VALID_SKETCH, OMNISCRIBBLE_PROCESSED_DIR
from utils.files import _scan_processed_folders
from utils.llm import get_instruction
from config import PROMPTS_DIR

router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR))

@router.get("/")
def serve_index(request: Request):
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    fixture = os.getenv("OMNISCRIBBLE_UI_TEST", "").strip()
    ui_test = None
    if fixture and VALID_SKETCH.match(fixture):
        suggestion_path = (
            OMNISCRIBBLE_PROCESSED_DIR / fixture /
            f"{fixture}_prompt_suggestions.json"
        )
        try:
            suggestions = json.loads(suggestion_path.read_text(encoding="utf-8"))["suggestions"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            suggestions = []
        ui_test = {"fixture": fixture, "suggestions": suggestions}

    return templates.TemplateResponse(
        request=request, name="index.html",
        context={"processed_folders": _scan_processed_folders(), "ui_test": ui_test},
    )

@router.get("/health")
def health():
    return {"status": "ok"}

@router.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)

@router.get("/api/processed_folders")
def processed_folders():
    return {"folders": _scan_processed_folders()}

@router.delete("/api/processed_delete")
async def processed_delete(name: str):
    if not VALID_SKETCH.match(name):
        raise HTTPException(status_code=400, detail="Invalid sketch name")
    folder = OMNISCRIBBLE_PROCESSED_DIR / name
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Not found: {name}")
    shutil.rmtree(folder)
    return {"status": "ok", "deleted": name}

class InstructionsUpdate(BaseModel):
    decomp: str
    traj: str

@router.get("/api/instructions")
def get_instructions_api():
    return {
        "decomp": get_instruction("decomp"),
        "traj": get_instruction("traj")
    }

@router.put("/api/instructions")
def update_instructions_api(data: InstructionsUpdate):
    (PROMPTS_DIR / "decomp_instruction.txt").write_text(data.decomp, encoding="utf-8")
    (PROMPTS_DIR / "traj_instruction.txt").write_text(data.traj, encoding="utf-8")
    return {"status": "ok"}
