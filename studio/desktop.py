"""Native Windows 10/11 Desktop Application shell using Edge WebView2 (pywebview) + FastAPI."""

from __future__ import annotations

import socket
import threading
import time
import webbrowser

import uvicorn

from studio import __app_name__, __version__
from studio.logging_utils import get_logger
from studio.server import app, register_native_dialogs

log = get_logger("desktop")


def _find_free_port(preferred: int = 7861) -> int:
    for port in (preferred, *range(7862, 7899)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


def _start_api_server(port: int) -> uvicorn.Server:
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="studio_api", daemon=True)
    thread.start()

    # Wait until HTTP port is listening
    for _ in range(120):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    return server


def launch_desktop_studio(port: int = 7861, browser_mode: bool = False, open_browser: bool = True) -> None:
    actual_port = _find_free_port(port)
    url = f"http://127.0.0.1:{actual_port}"
    server = _start_api_server(actual_port)
    log.info("%s v%s running at %s", __app_name__, __version__, url)

    if browser_mode:
        print(f"\n[{__app_name__} v{__version__}] Running in browser mode: {url}")
        if open_browser:
            webbrowser.open(url)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            server.should_exit = True
        return

    try:
        import webview

        window_holder: dict[str, webview.Window | None] = {"win": None}

        def _pick_file(kind: str = "video") -> str:
            win = window_holder.get("win")
            if not win:
                return ""
            if kind == "audio":
                ftypes = ("Audio Files (*.wav;*.mp3;*.flac;*.m4a;*.ogg)", "All files (*.*)")
            elif kind == "image":
                ftypes = ("Image Files (*.png;*.jpg;*.jpeg;*.webp;*.bmp)", "All files (*.*)")
            else:
                ftypes = ("Video Files (*.mp4;*.mkv;*.mov;*.avi;*.webm;*.m4v)", "All files (*.*)")
            dialog_type = getattr(webview, "FileDialog", None)
            mode = dialog_type.OPEN if dialog_type else webview.OPEN_DIALOG
            res = win.create_file_dialog(mode, allow_multiple=False, file_types=ftypes)
            if res and len(res) > 0:
                return str(res[0])
            return ""

        def _pick_folder() -> str:
            win = window_holder.get("win")
            if not win:
                return ""
            dialog_type = getattr(webview, "FileDialog", None)
            mode = dialog_type.FOLDER if dialog_type else webview.FOLDER_DIALOG
            res = win.create_file_dialog(mode)
            if res and len(res) > 0:
                return str(res[0])
            return ""

        register_native_dialogs(_pick_file, _pick_folder)

        win = webview.create_window(
            title=f"{__app_name__} v{__version__}",
            url=url,
            width=1420,
            height=900,
            min_size=(1060, 680),
            background_color="#0b0f19",
            text_select=True,
        )
        window_holder["win"] = win
        webview.start(debug=False)
        server.should_exit = True
    except Exception as exc:
        log.warning("Native desktop WebView2 unavailable (%s); opening in default browser at %s", exc, url)
        print(f"\n[{__app_name__}] Desktop WebView fallback -> opening {url} in browser...")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            server.should_exit = True
