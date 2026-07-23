
from __future__ import annotations

import hashlib
import json
from pathlib import Path

class ResponseCache:

    def __init__(self, directory: Path, sketch: str, read_only: bool = False):
        self.dir = Path(directory)
        self.sketch = sketch
        self.read_only = read_only
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(**parts) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def _path(self, stage: str, key: str) -> Path:
        return self.dir / f"{self.sketch}_{stage}_{key}.json"

    def get(self, stage: str, key: str) -> str | None:
        path = self._path(stage, key)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        return None

    def put(self, stage: str, key: str, response: str, meta: dict | None = None) -> None:
        if self.read_only:
            return
        record = {"response": response, "meta": meta or {}}
        self._path(stage, key).write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
