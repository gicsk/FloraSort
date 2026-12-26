"""pywebview (EdgeChromium / WebView2) window shell. Import-safe: webview is imported lazily."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from ..app import AppContext

log = logging.getLogger(__name__)

WEBVIEW2_CLIENT = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SAVE_PAGE = "typeof beforeClose === 'function' ? beforeClose(%s) : ''"      # review.html
SAVE_PAGE_S = 15.0           # looking up a name (4 s) and a photo in use that is being moved (7.5 s) come first


def webview2_available() -> bool:
    """WebView2 Runtime registered per machine (WOW6432Node or native) or per user."""
    if sys.platform != "win32":
        return False
    import winreg

    candidates = (
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + WEBVIEW2_CLIENT),
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + WEBVIEW2_CLIENT),
        (winreg.HKEY_CURRENT_USER, "Software\\" + WEBVIEW2_CLIENT),
    )
    for hive, key in candidates:
        try:
            with winreg.OpenKey(hive, key) as k:
                pv, _ = winreg.QueryValueEx(k, "pv")
                if pv and str(pv) != "0.0.0.0":
                    return True
        except OSError:
            continue
    return False


def _confirm(title: str, text: str) -> bool:
    """Native Yes/No box via user32 (safe from any thread, unlike pywebview dialogs in `closing`)."""
    try:
        import ctypes
        MB_YESNO, MB_ICONQUESTION, MB_TOPMOST, IDYES = 0x4, 0x20, 0x40000, 6
        return ctypes.windll.user32.MessageBoxW(0, text, title, MB_YESNO | MB_ICONQUESTION | MB_TOPMOST) == IDYES
    except Exception:
        return True


def reveal_in_explorer(path: str) -> bool:
    path = os.path.normpath(str(path or ""))
    if not path or not os.path.exists(path):
        return False
    if os.path.isdir(path):
        os.startfile(path)  # noqa: S606
    else:
        subprocess.Popen(["explorer", "/select,", path], creationflags=CREATE_NO_WINDOW)
    return True


class WindowBridge:
    """ShellBridge for the pywebview window (also exposed to JS as window.pywebview.api)."""

    def __init__(self, ctx: "AppContext"):
        self._ctx = ctx
        self._window = None

    # -- ShellBridge ------------------------------------------------------------------------------
    def pick_folder(self, title: str = "选择文件夹", initial: str | None = None) -> str | None:
        import webview
        if self._window is None:
            return None
        res = self._window.create_file_dialog(webview.FileDialog.FOLDER, directory=initial or "")
        if not res:
            return None
        return os.path.normpath(res[0] if isinstance(res, (list, tuple)) else res)

    def pick_files(self, title: str = "选择文件", file_types: list[str] | None = None,
                   multiple: bool = True) -> list[str]:
        import webview
        if self._window is None:
            return []
        res = self._window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=bool(multiple),
                                              file_types=tuple(file_types or ()))
        return [os.path.normpath(p) for p in (res or [])]

    def reveal(self, path: str) -> bool:
        return reveal_in_explorer(path)

    def focus(self) -> None:
        w = self._window
        if w is None:
            return
        try:
            w.restore()
            w.show()
            w.on_top = True
            w.on_top = False
        except Exception:
            log.exception("focus failed")

    def on_review_page(self) -> bool:
        w = self._window
        return bool(w and w.events.loaded.is_set() and urlsplit(w.get_current_url() or "").path.startswith("/b/"))

    def save_page(self, timeout: float = SAVE_PAGE_S) -> str:
        """Let the review page save what was chosen last. "" = saved, or nothing to save; else why not.
        Not on the GUI thread: the script runs there. In a thread of its own, as a page that hangs never answers."""
        answer: list[str] = []
        stop = threading.Event()

        def ask():
            try:
                said = self._window.run_js(SAVE_PAGE % "true")
                while said is None and not stop.wait(0.03):         # null: still saving
                    said = self._window.run_js(SAVE_PAGE % "")
                answer.append(str(said or ""))
            except Exception as exc:
                log.exception("the page could not be asked to save")
                answer.append(f"页面没有响应（{type(exc).__name__}）")

        t = threading.Thread(target=ask, name="save-page", daemon=True)
        t.start()
        t.join(timeout)
        stop.set()
        return answer[0] if answer else "页面没有响应"

    def quit(self) -> None:
        if self._window is not None:
            try:
                self._window.destroy()
            except Exception:
                log.exception("window destroy failed")


class _JsApi:
    """Only these three methods are visible to page JavaScript (window.pywebview.api.*)."""

    def __init__(self, bridge: WindowBridge):
        self._bridge = bridge

    def pick_folder(self, title=None, initial=None):
        return self._bridge.pick_folder(title or "选择文件夹", initial)

    def pick_files(self, title=None, file_types=None, multiple=True):
        return self._bridge.pick_files(title or "选择文件", file_types, multiple)

    def reveal(self, path):
        from ..server.api_system import allowed_open_roots
        from ..server.security import is_within
        if not isinstance(path, str) or not is_within(path, allowed_open_roots(self._bridge._ctx)):
            return False
        return self._bridge.reveal(path)


class Closing:
    """What happens when the window is to be closed. A request the page sends while it is torn down does not always
    arrive, so on a review page the window stays until the page has saved; it closes itself after that."""

    def __init__(self, ctx: "AppContext", bridge: WindowBridge):
        self._ctx, self._bridge = ctx, bridge
        self._saving = self._saved = False

    def __call__(self) -> bool:
        """The `closing` event, on the GUI thread: False = not now."""
        if self._saved or self._ctx.stop_event.is_set():
            return True
        if self._saving:                       # clicked again
            return False
        if self._ctx.jobs.active_count() and not _confirm("FloraSort", "还有任务在运行，退出会取消这些任务。确定要退出吗？"):
            return False
        if not self._bridge.on_review_page():
            return True
        self._saving = True
        threading.Thread(target=self._save_and_close, name="save-and-close", daemon=True).start()
        return False

    def _save_and_close(self) -> None:
        why = self._bridge.save_page()
        if why:
            log.warning("closing: the last choices were not saved: %s", why)
        self._saved = not why or _confirm("FloraSort", f"最近的选择没有保存成功：{why}\n\n仍然退出？")
        self._saving = False
        if self._saved:
            self._bridge.quit()


def run_window(url: str, ctx: "AppContext", debug=False) -> None:
    """Open the main window on `url` and block until it is closed."""
    import webview

    bridge = WindowBridge(ctx)
    window = webview.create_window("FloraSort", url, js_api=_JsApi(bridge), width=1280, height=860,
                                   min_size=(900, 600), text_select=True, background_color="#f6f7f4")
    bridge._window = window
    ctx.shell = bridge

    window.events.closing += Closing(ctx, bridge)
    ctx.paths.webview.mkdir(parents=True, exist_ok=True)
    try:
        webview.start(gui="edgechromium", debug=debug, private_mode=False,
                      storage_path=str(ctx.paths.webview))
    finally:
        ctx.shell = None
    ctx.stop_event.set()   # only on a normal close: on an exception run_gui falls back to the browser
