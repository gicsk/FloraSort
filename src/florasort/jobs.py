"""In-memory background jobs with per-lane concurrency (frozen contract, SPEC 3.3 / 7.4).

Lanes: compute (serial), download (serial), net (2 at a time). A job function receives its Job
and reports progress through stage() / progress() / warn(); it calls job.check() between units of
work so a cancel request stops it with Cancelled. Job state is never persisted.
"""
from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from typing import Callable

from .errors import Cancelled, PbiError
from .fsutil import now_iso

log = logging.getLogger(__name__)

DEFAULT_LANES = {"compute": 1, "download": 1, "net": 2}
ACTIVE_STATES = ("queued", "running")
_MAX_WARNINGS = 200
_KEEP_FINISHED = 200
_LIST_LIMIT = 50


class Job:
    def __init__(self, job_id: str, kind: str, fn: Callable[["Job"], dict | None], lane: str,
                 title: str, meta: dict | None):
        self.id = job_id
        self.kind = kind
        self.lane = lane
        self.title = title
        self.meta = dict(meta or {})
        self.state = "queued"
        self.message = ""
        self.warnings: list[str] = []
        self.summary: list[str] = []            # what was done, where nothing is wrong
        self.notice = ""            # what the user should know while it runs, e.g. how it goes on without a source
        self.result: dict | None = None
        self.error: dict | None = None
        self.created = now_iso()
        self.started: str | None = None
        self.finished: str | None = None
        self._fn = fn
        self._stages: list[dict] = []   # {"key","label","done","total","t0"}
        self._current: dict | None = None
        self._cancel = threading.Event()
        self._finished = threading.Event()
        self._lock = threading.RLock()

    # -- reporting (called from the job thread) ------------------------------------------------
    def plan(self, stages: list[tuple[str, str]]) -> None:
        """Optionally declare the stages up front so the UI can show them before they start."""
        with self._lock:
            for key, label in stages:
                if self._find(key) is None:
                    self._stages.append({"key": key, "label": label, "done": 0, "total": None, "t0": None})

    def stage(self, key: str, label: str, total: int | None = None) -> None:
        """Start a new stage (or restart a declared one); progress counts from 0."""
        with self._lock:
            st = self._find(key)
            if st is None:
                st = {"key": key, "label": label, "done": 0, "total": total, "t0": None}
                self._stages.append(st)
            st.update(label=label or st["label"], done=0, total=total, t0=time.monotonic())
            self._current = st

    def progress(self, done: int | None = None, *, inc: int = 0, total: int | None = None,
                 message: str | None = None) -> None:
        with self._lock:
            if self._current is None:
                self.stage("main", self.title)
            st = self._current
            if total is not None:
                st["total"] = total
            if done is not None:
                st["done"] = done
            st["done"] += inc
            if message is not None:
                self.message = message

    def warn(self, msg: str) -> None:
        log.warning("job %s (%s): %s", self.id, self.kind, msg)
        with self._lock:
            if len(self.warnings) < _MAX_WARNINGS:
                self.warnings.append(msg)

    def tell(self, msg: str) -> None:
        """A result worth a line that is no warning."""
        log.info("job %s (%s): %s", self.id, self.kind, msg)
        with self._lock:
            self.summary.append(msg)

    def note(self, msg: str) -> None:
        with self._lock:
            self.notice = msg

    def check(self) -> None:
        """Raise Cancelled once a cancel was requested."""
        if self._cancel.is_set():
            raise Cancelled("任务已取消")

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    # -- inspection ------------------------------------------------------------------------------
    def wait(self, timeout: float | None = None) -> bool:
        """Block until the job has finished (any final state); False on timeout."""
        return self._finished.wait(timeout)

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    def eta_s(self) -> int | None:
        """Seconds left in the current stage, from that stage's rate so far."""
        with self._lock:
            st = self._current
            if self.state != "running" or not st or not st["t0"] or not st["total"]:
                return None
            done, total = st["done"], st["total"]
            if done <= 0:
                return None
            if done >= total:
                return 0
            elapsed = time.monotonic() - st["t0"]
            return int(round(elapsed / done * (total - done)))

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "id": self.id, "kind": self.kind, "title": self.title, "lane": self.lane,
                "state": self.state, "stage": self._current["key"] if self._current else None,
                "stages": [{k: st[k] for k in ("key", "label", "done", "total")} for st in self._stages],
                "message": self.message, "eta_s": self.eta_s(), "warnings": list(self.warnings),
                "notice": self.notice, "summary": list(self.summary),
                "result": self.result, "error": self.error, "meta": dict(self.meta),
                "created": self.created, "started": self.started, "finished": self.finished,
            }

    def _find(self, key: str) -> dict | None:
        return next((s for s in self._stages if s["key"] == key), None)

    def __repr__(self) -> str:
        return f"<Job {self.id} {self.kind} {self.state}>"


class JobManager:
    def __init__(self, lanes: dict[str, int] | None = None):
        self._limits = dict(DEFAULT_LANES if lanes is None else lanes)
        self._queues: dict[str, queue.Queue] = {}
        self._jobs: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def submit(self, kind, fn: Callable[[Job], dict | None], *, lane="compute", title="",
               meta=None) -> Job:
        with self._lock:
            job = Job(f"j{next(self._ids)}", kind, fn, lane, title or kind, meta)
            self._jobs[job.id] = job
            self._prune()
            q = self._queues.get(lane)
            if q is None:
                q = self._start_lane(lane)
        q.put(job)
        log.info("job %s queued: %s (%s, lane %s)", job.id, job.title, kind, lane)
        return job

    def get(self, job_id) -> Job | None:
        with self._lock:
            return self._jobs.get(str(job_id))

    def list(self, active_only=False) -> list[Job]:
        """Newest first, at most 50."""
        with self._lock:
            jobs = list(self._jobs.values())
        if active_only:
            jobs = [j for j in jobs if j.active]
        return jobs[::-1][:_LIST_LIMIT]

    def find_active(self, kind=None, **meta) -> Job | None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.active and (kind is None or job.kind == kind) \
                    and all(job.meta.get(k) == v for k, v in meta.items()):
                return job
        return None

    def cancel(self, job_id) -> bool:
        """Request cancellation; a queued job is cancelled at once. False if unknown or finished."""
        job = self.get(job_id)
        if job is None:
            return False
        with job._lock:
            if not job.active:
                return False
            job._cancel.set()
            if job.state == "queued":
                job.state = "cancelled"
                job.finished = now_iso()
                job._fn = None
                job._finished.set()
        log.info("job %s cancel requested", job.id)
        return True

    def cancel_all(self) -> None:
        with self._lock:
            active = [j.id for j in self._jobs.values() if j.active]
        for job_id in active:
            self.cancel(job_id)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.active)

    # -- internals -------------------------------------------------------------------------------
    def _start_lane(self, lane: str) -> queue.Queue:
        n = self._limits.get(lane)
        if n is None:
            log.warning("unknown job lane %r, running it serially", lane)
            n = self._limits[lane] = 1
        q: queue.Queue = queue.Queue()
        self._queues[lane] = q
        for i in range(max(1, int(n))):
            threading.Thread(target=self._worker, args=(q,), name=f"pbi-{lane}-{i}", daemon=True).start()
        return q

    def _worker(self, q: queue.Queue) -> None:
        while True:
            job = q.get()
            try:
                self._run(job)
            except Exception:  # never let a lane thread die
                log.exception("job runner failed for %s", job.id)

    def _run(self, job: Job) -> None:
        with job._lock:
            if job.state != "queued":
                return
            job.state = "running"
            job.started = now_iso()
            fn, job._fn = job._fn, None
        state, result, error = "done", None, None
        try:
            job.check()
            result = fn(job)
        except Cancelled:
            state = "cancelled"
        except PbiError as exc:
            if exc.code == "CANCELLED":
                state = "cancelled"
            else:
                state, error = "error", exc.to_dict()
                log.warning("job %s (%s) failed: %s %s", job.id, job.kind, exc.code, exc.message)
        except Exception as exc:
            state = "error"
            error = {"code": "INTERNAL", "message": "内部错误，详情见日志", "detail": f"{type(exc).__name__}: {exc}"}
            log.exception("job %s (%s) crashed", job.id, job.kind)
        with job._lock:
            job.state, job.error = state, error
            job.result = result if state == "done" else None
            job.finished = now_iso()
        job._finished.set()
        log.info("job %s finished: %s", job.id, state)

    def _prune(self) -> None:
        finished = [jid for jid, j in self._jobs.items() if not j.active]
        for jid in finished[:max(0, len(finished) - _KEEP_FINISHED)]:
            del self._jobs[jid]
