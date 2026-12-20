"""One-command public demo: Cloudflare quick tunnels for the app and its live MJPEG stream.

    python scripts/share_app.py                 # tunnels + streamlit on http://localhost:8505
    python scripts/share_app.py --no-stream     # app only (live video stays local-only)
    python scripts/share_app.py --fps 24 --default-source "Test images (RAF-DB)"

What it does
  1. `cloudflared tunnel --url http://localhost:<web-port>`     -> public app URL   (A)
  2. `cloudflared tunnel --url http://localhost:<stream-port>`  -> public stream URL (B)
  3. starts Streamlit with
        LIVE_PORT=<stream-port>  LIVE_STREAM_BASE=<B>  LIVE_FPS=<fps>
        LIVE_DEFAULT_SOURCE=<default-source>
     so the Live tab's <img> points at the public stream URL (B) instead of 127.0.0.1.
  Ctrl+C stops Streamlit and both tunnels.

Quick-tunnel URLs are ephemeral: they change every time you run this. A stable name needs a
Cloudflare account (`cloudflared login` -> named tunnel) — see README.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _cloudflared() -> str:
    exe = shutil.which("cloudflared")
    if exe:
        return exe
    for cand in (r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
                 r"C:\Program Files\cloudflared\cloudflared.exe"):
        if Path(cand).exists():
            return cand
    raise SystemExit("cloudflared not found — install it (winget install Cloudflare.cloudflared)")


def start_tunnel(port: int) -> tuple[subprocess.Popen, str]:
    """Start a quick tunnel to localhost:<port>; return (process, public URL)."""
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    log_path = runtime / f"tunnel_{port}.log"
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([_cloudflared(), "tunnel", "--url", f"http://localhost:{port}",
                                 "--no-autoupdate"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        time.sleep(0.5)
        m = URL_RE.search(log_path.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return proc, m.group(0)
        if proc.poll() is not None:
            break
    proc.terminate()
    raise SystemExit(f"cloudflared did not print a URL for port {port} — see {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Share the Streamlit app publicly via Cloudflare tunnels")
    ap.add_argument("--app-port", type=int, default=8505, help="Streamlit port (default 8505)")
    ap.add_argument("--stream-port", type=int, default=8765, help="fixed MJPEG worker port (default 8765)")
    ap.add_argument("--fps", type=float, default=30.0, help="live fps cap (default 30; 15-20 saves uplink)")
    ap.add_argument("--default-source", default="Test images (RAF-DB)",
                    help="Live tab source preselected (default: test images; no camera needed)")
    ap.add_argument("--no-stream", action="store_true", help="only tunnel the app (live video local)")
    a = ap.parse_args()

    procs: list[subprocess.Popen] = []
    try:
        print("starting app tunnel ...", flush=True)
        app_proc, app_url = start_tunnel(a.app_port)
        procs.append(app_proc)

        env = os.environ.copy()
        env.update(PYTHONUTF8="1", LIVE_FPS=str(a.fps), LIVE_DEFAULT_SOURCE=a.default_source)
        if not a.no_stream:
            print("starting stream tunnel ...", flush=True)
            stream_proc, stream_url = start_tunnel(a.stream_port)
            procs.append(stream_proc)
            env.update(LIVE_PORT=str(a.stream_port), LIVE_STREAM_BASE=stream_url)
        else:
            stream_url = "(local only)"

        print()
        print("=" * 78)
        print(f"  PUBLIC APP      {app_url}")
        print(f"  PUBLIC STREAM   {stream_url}")
        print(f"  local fallback  http://localhost:{a.app_port}")
        print("  Open the public URL -> 📷 Live -> pick a source -> ▶️ Start live")
        print("  Ctrl+C here stops Streamlit and both tunnels.")
        print("=" * 78)
        print(flush=True)

        cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
               "--server.port", str(a.app_port)]
        raise SystemExit(subprocess.call(cmd, cwd=str(ROOT), env=env))
    except KeyboardInterrupt:
        print("\nstopping ...")
    finally:
        for p in procs:
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
