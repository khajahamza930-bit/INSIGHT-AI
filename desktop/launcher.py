"""Desktop launcher for INSIGHT-AI."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path

import uvicorn
import webview
from fastapi.staticfiles import StaticFiles


FROZEN = getattr(sys, "frozen", False)

if FROZEN:
    BUNDLE_ROOT = Path(sys._MEIPASS)
    DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "INSIGHT-AI" / "data"
else:
    BUNDLE_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = Path(os.environ.get("INSIGHT_AI_DATA_DIR", BUNDLE_ROOT / "data"))

FRONTEND_DIST = BUNDLE_ROOT / "frontend" / "dist"


def main() -> None:
    if not FRONTEND_DIST.is_dir() or not (FRONTEND_DIST / "index.html").is_file():
        raise FileNotFoundError(
            f"Frontend build not found: {FRONTEND_DIST}"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "uploads").mkdir(exist_ok=True)
    (DATA_DIR / "models").mkdir(exist_ok=True)

    # Desktop edition always uses local storage.
    os.environ["INSIGHT_AI_STORAGE_BACKEND"] = "local"
    os.environ["INSIGHT_AI_DATA_DIR"] = str(DATA_DIR)
    os.environ["INSIGHT_AI_DB_PATH"] = str(DATA_DIR / "insight.db")
    os.environ.setdefault("INSIGHT_AI_ALLOWED_HOSTS", "127.0.0.1,localhost")

    sys.path.insert(0, str(BUNDLE_ROOT))

    # Import only after desktop paths and storage settings are configured.
    from backend.app.main import app

    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="desktop_frontend",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
        )
    )

    server_thread = threading.Thread(
        target=server.run,
        name="INSIGHT-AI-local-server",
        daemon=True,
    )
    server_thread.start()

    try:
        deadline = time.monotonic() + 30

        while (
            not server.started
            and server_thread.is_alive()
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)

        if not server.started:
            raise RuntimeError(
                "INSIGHT-AI local server did not start within 30 seconds."
            )

        webview.create_window(
            "INSIGHT AI",
            f"http://127.0.0.1:{port}/",
            width=1360,
            height=900,
            min_size=(960, 640),
        )
        webview.start(debug=False)

    finally:
        server.should_exit = True
        server_thread.join(timeout=10)


if __name__ == "__main__":
    main()