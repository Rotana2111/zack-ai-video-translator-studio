"""
Zack AI Video Translator Studio v2.0 — Standalone Desktop Application Launcher.

Usage:
    python video_translator.py                 # Launch Native Windows Desktop App
    python video_translator.py --web           # Launch in Web Browser (http://127.0.0.1:7861)
    python video_translator.py --port 7865     # Use custom local API port
"""

from __future__ import annotations

import argparse
import io
import multiprocessing
import os
import sys
import traceback
from pathlib import Path


class _NullStream(io.TextIOBase):
    """Safe stdout/stderr fallback for PyInstaller windowed (console=False) Windows EXE."""

    def write(self, s: str) -> int:
        return len(s) if s else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


if sys.stdout is None:
    sys.stdout = _NullStream()
if sys.stderr is None:
    sys.stderr = _NullStream()
os.environ.setdefault("TQDM_DISABLE", "1" if getattr(sys, "frozen", False) else "0")


def _write_startup_crash(exc: BaseException) -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    err_path = Path(local_app) / "ZackAIVideoTranslatorStudio" / "startup_error.log"
    err_path.parent.mkdir(parents=True, exist_ok=True)
    err_path.write_text(traceback.format_exc(), encoding="utf-8")
    return err_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Zack AI Video Translator Studio")
    parser.add_argument("--web", action="store_true", help="Open in web browser instead of native desktop window")
    parser.add_argument("--no-browser", action="store_true", help="Start local API server without opening browser tab")
    parser.add_argument("--port", type=int, default=7861, help="Local backend server port (default: 7861)")
    args = parser.parse_args()
    try:
        from studio.desktop import launch_desktop_studio

        launch_desktop_studio(port=args.port, browser_mode=args.web, open_browser=not args.no_browser)
    except BaseException as exc:
        err_path = _write_startup_crash(exc)
        try:
            print(f"[FATAL] Startup error logged to {err_path}: {exc}")
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
