"""Browser fallback shell: Edge --app window (own profile) or the default browser.

The page posts /api/heartbeat every 15 s; when none arrives for config.ui.auto_exit_s seconds and
no job is running, the app exits. /api/quit or Ctrl+C also end it.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING

from .dialogs import pick_folder_tk

if TYPE_CHECKING:
    from ..app import AppContext

log = logging.getLogger(__name__)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_edge() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe") as k:
                    exe, _ = winreg.QueryValueEx(k, "")
                    if exe and os.path.isfile(exe):
                        return exe
            except OSError:
                continue
    except ImportError:
        pass
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            exe = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if exe.is_file():
                return str(exe)
    return None


def open_app_window(url: str, profile_dir: Path) -> bool:
    edge = find_edge()
    if edge:
        try:
            profile_dir.mkdir(parents=True, exist_ok=True)
            subprocess.Popen([edge, f"--app={url}", f"--user-data-dir={profile_dir}", "--no-first-run",
                              "--no-default-browser-check", "--window-size=1280,860"],
                             creationflags=CREATE_NO_WINDOW)
            return True
        except OSError as exc:
            log.warning("could not start Edge: %s", exc)
    return bool(webbrowser.open(url))


class BrowserBridge:
    def __init__(self, ctx: "AppContext", url: str):
        self._ctx = ctx
        self._url = url

    def pick_folder(self, title: str, initial: str | None) -> str | None:
        return pick_folder_tk(title, initial)

    def focus(self) -> None:
        open_app_window(self._url, self._ctx.paths.run / "edge-profile")

    def quit(self) -> None:
        self._ctx.stop_event.set()


def run_browser(url: str, ctx: "AppContext") -> None:
    """Open the UI and block until /api/quit, Ctrl+C or the heartbeat times out."""
    ctx.shell = BrowserBridge(ctx, url)
    ctx.last_heartbeat = start = time.monotonic()
    if not open_app_window(url, ctx.paths.run / "edge-profile"):
        log.warning("no browser could be opened; open %s manually", ctx.base_url)
    timeout = float(ctx.config.get("ui.auto_exit_s", 90) or 90)
    first_grace = max(timeout, 120.0)  # the first page load may take a while
    try:
        while not ctx.stop_event.wait(1.0):
            idle = time.monotonic() - ctx.last_heartbeat
            limit = timeout if ctx.last_heartbeat != start else first_grace
            if idle > limit and ctx.jobs.active_count() == 0:
                log.info("no heartbeat for %.0f s, exiting", idle)
                break
    except KeyboardInterrupt:
        pass
    finally:
        ctx.shell = None
