"""Run the Stage 1–5 UI demo with the prepared data/darts fixture."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from threading import Timer
import webbrowser

import uvicorn


BASE_DIR = Path(__file__).resolve().parent
REQUIRED_FILES = (
    "darts.svg",
    "darts.png",
    "darts_semantic.txt",
    "darts_bbox.txt",
    "darts_decomp.txt",
    "darts_traj_1.txt",
    "HQ_gif.gif",
    "darts_prompt_suggestions.json",
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    fixture_dir = BASE_DIR / "data" / "darts"
    missing = [name for name in REQUIRED_FILES if not (fixture_dir / name).is_file()]
    if missing:
        raise SystemExit("Thiếu file test trong data/darts: " + ", ".join(missing))

    os.environ["OMNISCRIBBLE_UI_TEST"] = "darts"
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        Timer(2.0, lambda: webbrowser.open(url)).start()
    print(f"OmniScribble UI test: {url}")
    print("Nhấn Ctrl+C để dừng server.")
    uvicorn.run("app:app", host="127.0.0.1", port=args.port, reload=False)


if __name__ == "__main__":
    main()
