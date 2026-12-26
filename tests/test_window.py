"""Closing the program's window (shell/window.py) with a fake pywebview window: no GUI."""
import threading
import time
from types import SimpleNamespace

import pytest

from florasort.shell import window as shell


class FakeWindow:
    """run_js answers from a list, the last answer again and again; destroy() asks `closing` as pywebview does."""

    def __init__(self, url, answers=("",)):
        self.url, self.answers, self.scripts, self.destroyed = url, list(answers), [], threading.Event()
        self.events = SimpleNamespace(loaded=threading.Event())
        self.events.loaded.set()

    def get_current_url(self):
        return self.url

    def run_js(self, script):
        self.scripts.append(script)
        said = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(said, Exception):
            raise said
        return said

    def destroy(self):
        if self.closing():
            self.destroyed.set()


@pytest.fixture
def close(monkeypatch):
    asked = []

    def make(url="http://127.0.0.1:5000/b/x-1/", answers=("",), jobs=0, yes=True):
        ctx = SimpleNamespace(stop_event=threading.Event(), jobs=SimpleNamespace(active_count=lambda: jobs))
        bridge = shell.WindowBridge(ctx)
        w = bridge._window = FakeWindow(url, answers)
        w.closing = shell.Closing(ctx, bridge)
        w.asked, w.ctx = asked, ctx
        w.yes = yes
        monkeypatch.setattr(shell, "_confirm", lambda _title, text: (asked.append(text), w.yes)[1])
        return w
    return make


def test_review_page_saves_before_the_window_closes(close):
    w = close(answers=[None, None, ""])                       # saving, saving, saved
    assert w.closing() is False                               # it stays for the moment
    assert w.closing() is False                               # clicked again meanwhile
    assert w.destroyed.wait(5) and w.asked == []
    assert w.scripts == [shell.SAVE_PAGE % "true", shell.SAVE_PAGE % "", shell.SAVE_PAGE % ""]     # begun once


@pytest.mark.parametrize("url", ["http://127.0.0.1:5000/", "http://127.0.0.1:5000/settings.html", None])
def test_other_pages_close_at_once(close, url):
    w = close(url=url)
    assert w.closing() is True and w.scripts == []


def test_page_that_was_never_loaded_closes_at_once(close):
    w = close()
    w.events.loaded.clear()                                   # get_current_url() would wait 20 s for it
    assert w.closing() is True and w.scripts == []


def test_choices_that_cannot_be_saved_are_asked_about(close):
    w = close(answers=["磁盘已满"], yes=False)
    assert w.closing() is False
    for _ in range(100):
        if w.asked and not w.closing._saving:
            break
        time.sleep(0.02)
    assert w.asked == ["最近的选择没有保存成功：磁盘已满\n\n仍然退出？"] and not w.destroyed.is_set()
    w.yes = True                                              # the second time: leave all the same
    assert w.closing() is False and w.destroyed.wait(5) and len(w.asked) == 2


@pytest.mark.parametrize("answer", [None, RuntimeError("gone")])
def test_page_that_does_not_answer(close, answer, monkeypatch):
    w = close(answers=[answer])
    assert w.closing._bridge.save_page(timeout=0.2).startswith("页面没有响应")
    n = len(w.scripts)
    time.sleep(0.15)
    assert len(w.scripts) <= n + 1                            # nobody goes on asking


def test_running_jobs_are_asked_about_first(close):
    w = close(jobs=1, yes=False)
    assert w.closing() is False and w.scripts == [] and "还有任务在运行" in w.asked[0]
    w.yes = True
    assert w.closing() is False and w.destroyed.wait(5) and len(w.asked) == 2      # not a third time by destroy()


def test_quit_of_the_program_does_not_wait(close):
    w = close(answers=[None])
    w.ctx.stop_event.set()
    assert w.closing() is True and w.scripts == []


def test_closing_fits_pywebview():
    """pywebview calls a handler without arguments when its signature has none."""
    import inspect
    assert not inspect.signature(shell.Closing(None, None)).parameters
