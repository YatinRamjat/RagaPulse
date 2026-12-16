"""Native Desktop App launcher for RagaPulse via PyWebView + embedded FastAPI."""

from __future__ import annotations

import socket
import threading
import time
import webbrowser
from typing import Annotated

import httpx
import typer
import uvicorn

WINDOW_TITLE = "RagaPulse — DSP Audio & Spectrum Workstation"
WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 860
BACKGROUND_COLOR = "#0b0f17"


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral localhost socket and return an available TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout: float = 10.0) -> bool:
    """Poll /api/tracks until FastAPI responds HTTP 200 or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/api/tracks", timeout=0.5)
            if resp.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.08)
    return False


def launch_desktop_app(
    host: Annotated[str, typer.Option("--host", help="Bind host for local backend.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port (0 picks a free port).")] = 0,
    headless_check: Annotated[
        bool,
        typer.Option(
            "--headless-check",
            help="Start backend, verify HTTP 200 health endpoints, and exit cleanly without GUI.",
        ),
    ] = False,
) -> None:
    """Start embedded FastAPI backend and open the RagaPulse native desktop window."""
    actual_port = port if port > 0 else find_free_port(host)
    base_url = f"http://{host}:{actual_port}"

    config = uvicorn.Config(
        "ragapulse.web_app:app",
        host=host,
        port=actual_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(base_url, timeout=12.0):
            raise RuntimeError(f"RagaPulse backend failed to become ready at {base_url}")

        if headless_check:
            root_resp = httpx.get(base_url, timeout=2.0)
            tracks_resp = httpx.get(f"{base_url}/api/tracks", timeout=2.0)
            if root_resp.status_code != 200 or tracks_resp.status_code != 200:
                raise RuntimeError(
                    f"Health check failed: / -> {root_resp.status_code}, "
                    f"/api/tracks -> {tracks_resp.status_code}"
                )
            typer.echo(f"RagaPulse Desktop backend verified at {base_url} (HTTP 200).")
            return

        try:
            import webview

            webview.create_window(
                WINDOW_TITLE,
                base_url,
                width=WINDOW_WIDTH,
                height=WINDOW_HEIGHT,
                background_color=BACKGROUND_COLOR,
            )
            webview.start()
        except Exception as exc:
            typer.echo(
                f"PyWebView unavailable ({exc}); opening browser fallback at {base_url}"
            )
            webbrowser.open(base_url)
            while thread.is_alive():
                time.sleep(0.5)
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def main() -> None:
    """Console script entrypoint for `ragapulse-app`."""
    typer.run(launch_desktop_app)


if __name__ == "__main__":
    main()
