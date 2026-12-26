"""tkinter folder dialog for the browser / headless modes (pywebview has its own)."""
from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger(__name__)

_lock = threading.Lock()


def pick_folder_tk(title: str, initial: str | None) -> str | None:
    """Show a topmost folder picker in a dedicated thread (Tk must live in one thread); None if
    cancelled or tkinter is unavailable. Calls are serialized."""
    result: list[str | None] = [None]

    def run():
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            log.warning("tkinter unavailable: %s", exc)
            return
        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            root.update()
            path = filedialog.askdirectory(parent=root, title=title or "选择文件夹",
                                           initialdir=initial if initial and os.path.isdir(initial) else None,
                                           mustexist=True)
            result[0] = os.path.normpath(path) if path else None
        except Exception:
            log.exception("folder dialog failed")
        finally:
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass

    with _lock:
        t = threading.Thread(target=run, name="pbi-tk-dialog", daemon=True)
        t.start()
        t.join()
    return result[0]
