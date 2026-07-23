
from __future__ import annotations

import os
from pathlib import Path

_SEARCH_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN", "HUGGINGFACE_TOKEN")

def load_env(path: Path | str | None = None, override: bool = False) -> list[str]:

    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        here = Path(__file__).resolve().parent.parent.parent
        candidates += [here / ".env", here.parent / ".env"]

    loaded: list[str] = []
    for cand in candidates:
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key or not value:
                continue
            if override or not os.environ.get(key):
                os.environ[key] = value
                loaded.append(key)
        break

    return loaded

def describe_env() -> dict[str, bool]:

    return {name: bool(os.environ.get(name)) for name in _SEARCH_NAMES}

def require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"{name} is not set. Put it in a .env file at the project root, "
            f"or export it before running."
        )
    return value
