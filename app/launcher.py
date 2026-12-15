"""Start Squirrel Scanner on this computer and show it in its own window.

This is what SquirrelScanner.exe runs. It starts the app's local server on a
free port (only reachable from this computer) and opens a window. If the
window component isn't available, it opens the app in the default browser.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

if getattr(sys, "frozen", False):            # inside the .exe
    os.chdir(Path(sys.executable).parent)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import server  # noqa: E402


def free_port(preferred: int = 8765) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def already_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> None:
    preferred = 8765
    if already_running(preferred):            # second double-click: just show the app again
        webbrowser.open(f"http://127.0.0.1:{preferred}/")
        return
    port = free_port(preferred)
    url = f"http://127.0.0.1:{port}/"
    threading.Thread(target=server.serve, args=("127.0.0.1", port), daemon=True).start()
    for _ in range(100):                      # wait until the server answers
        if already_running(port):
            break
        time.sleep(0.1)
    try:
        import webview  # pywebview: a proper app window (uses Microsoft Edge WebView2 on Windows)

        window = webview.create_window("Squirrel Scanner", url, width=1360, height=900, min_size=(900, 640))
        server.app.window = window            # lets the app show native folder pickers
        webview.start()
    except Exception:
        webbrowser.open(url)
        running_window(url)
    # Window closed: end the whole app at once, even if a scan is busy inside the video reader.
    os._exit(0)


def running_window(url: str) -> None:
    """Without the app window: a small window to reopen the app or quit (closing it stops the app)."""
    try:
        import tkinter as tk
    except Exception:
        while True:
            time.sleep(3600)
    root = tk.Tk()
    root.title("Squirrel Scanner")
    root.configure(bg="#3B0D16")
    root.resizable(False, False)
    tk.Label(root, text="Squirrel Scanner is running", fg="white", bg="#3B0D16",
             font=("Segoe UI", 13, "bold")).pack(padx=24, pady=(18, 4))
    tk.Label(root, text="It opened in your web browser.\nClose this window to stop it.", fg="#EAD6DA",
             bg="#3B0D16", font=("Segoe UI", 10)).pack(padx=24)
    row = tk.Frame(root, bg="#3B0D16"); row.pack(pady=16)
    tk.Button(row, text="Open the app", command=lambda: webbrowser.open(url), bg="#2F5D4A", fg="white",
              relief="flat", padx=14, pady=6).pack(side="left", padx=6)
    tk.Button(row, text="Quit", command=root.destroy, relief="flat", padx=14, pady=6).pack(side="left", padx=6)
    root.mainloop()


if __name__ == "__main__":
    main()
