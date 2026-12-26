"""Resumable multi-mirror downloader with sha256 verification (SPEC 5.4 / 8.4 / 8.5).

download() writes <dest>.part, resumes it with HTTP Range, hashes while downloading, switches to the
next mirror when a mirror errors or stays below `min_speed` for SPEED_WINDOW_S seconds, and only
renames the file to <dest> after the size and sha256 match. A cancelled or failed download keeps the
.part file, so the next attempt continues where it stopped (except after a checksum mismatch, which
discards it).
"""
from __future__ import annotations

import collections
import errno
import hashlib
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Callable

import requests

from ..errors import Cancelled, PbiError

log = logging.getLogger(__name__)

CHUNK = 1 << 20                 # 1 MiB per read / per job.check()
SPEED_WINDOW_S = 30.0           # average speed is judged over this window
MAX_RETRIES = 5                 # consecutive attempts that made no progress before giving up
MAX_ATTEMPTS = 200              # absolute cap (a slow but progressing mirror keeps going)
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 60.0
DISK_MARGIN = 1.1
_FATAL_STATUS = (401, 403, 404, 410)
_MB = 1024 * 1024

Progress = Callable[[int, int | None], None]


class _Retry(Exception):
    """Recoverable problem with the current mirror; try the next one."""


class _Dead(Exception):
    """This mirror cannot serve the file (404, wrong size...); drop it from the rotation."""


class _SizeMismatch(_Dead):
    """The mirror's file has a different size than the pinned one."""


class _State:
    def __init__(self, part: Path):
        self.part = part
        self.done = 0
        self.hasher = hashlib.sha256()

    def reset(self) -> None:
        with open(self.part, "wb"):
            pass
        self.done = 0
        self.hasher = hashlib.sha256()


def sha256_file(path: str | os.PathLike, job=None, progress: Progress | None = None) -> str:
    h = hashlib.sha256()
    done = 0
    total = os.path.getsize(path)
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * _MB)
            if not block:
                break
            h.update(block)
            done += len(block)
            if job is not None:
                job.check()
            if progress:
                progress(done, total)
    return h.hexdigest()


def _disk_full(detail: str = "") -> PbiError:
    return PbiError("磁盘空间不足，无法完成下载", code="DISK_FULL", detail=detail)


def _is_disk_full(exc: OSError) -> bool:
    return exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in (112, 39)


def download(urls: list[str], dest: Path, *, size: int | None, sha256: str | None, job=None,
             session=None, min_speed=200_000, progress: Progress | None = None,
             label: str | None = None) -> Path:
    """Download one file from the first working mirror in `urls` to `dest` and return `dest`.

    size / sha256: expected values (None = unknown, not checked). job: polled with job.check()
    between 1 MiB chunks; progress goes to `progress(done, total)` or, without it, to
    job.progress(done=, total=). Raises PbiError with code DISK_FULL, CHECKSUM or DOWNLOAD_FAILED,
    or Cancelled."""
    urls = [u for u in dict.fromkeys(urls or []) if u]
    if not urls:
        raise PbiError("没有可用的下载地址", code="DOWNLOAD_FAILED")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sha256 = sha256.lower() if sha256 else None
    label = label or dest.name
    report = _reporter(progress, job, label, size)

    if dest.is_file() and (size is None or dest.stat().st_size == size):
        if sha256 is None or sha256_file(dest, job) == sha256:
            report(dest.stat().st_size)
            return dest
        log.warning("%s exists but its sha256 differs; downloading again", dest)
    if dest.exists():
        dest.unlink()

    st = _State(dest.with_name(dest.name + ".part"))
    if st.part.is_file():
        have = st.part.stat().st_size
        if size is not None and have > size:
            st.reset()
        elif have:
            with open(st.part, "rb") as fh:          # re-hash what we already have
                while block := fh.read(8 * _MB):
                    st.hasher.update(block)
                    if job is not None:
                        job.check()
            st.done = have
            log.info("resuming %s at %.1f MB", label, have / _MB)
    else:
        st.reset()

    if size is not None:
        need = int((size - st.done) * DISK_MARGIN)
        free = shutil.disk_usage(dest.parent).free
        if free < need:
            raise PbiError(f"磁盘空间不足：下载 {label} 还需要约 {need / _MB:.0f} MB，剩余 {free / _MB:.0f} MB",
                           code="DISK_FULL", detail=str(dest.parent))

    own_session = session is None
    if own_session:
        session = requests.Session()
        session.headers["User-Agent"] = "FloraSort"
    try:
        _run(urls, st, size, job, session, min_speed, report, label)
    finally:
        if own_session:
            session.close()

    if size is not None and st.done != size:
        raise PbiError(f"{label} 大小不符（{st.done} ≠ {size} 字节）", code="CHECKSUM")
    digest = st.hasher.hexdigest()
    if sha256 is not None and digest != sha256:
        try:
            st.part.unlink()
        except OSError:
            pass
        raise PbiError(f"{label} 校验失败（sha256 不符），已删除，请重试", code="CHECKSUM",
                       detail=f"expected {sha256}, got {digest}")
    for delay in (0.05, 0.2, 0.5, 1.0, 0):
        try:
            os.replace(st.part, dest)
            break
        except PermissionError:
            if not delay:
                raise
            time.sleep(delay)
    log.info("downloaded %s (%.1f MB)", label, st.done / _MB)
    return dest


def _reporter(progress: Progress | None, job, label: str, size: int | None) -> Callable[[int], None]:
    if progress is not None:
        return lambda done: progress(done, size)
    if job is None:
        return lambda done: None

    def to_job(done: int) -> None:
        total = f"/{size / _MB:.0f}" if size else ""
        job.progress(done=done, total=size, message=f"下载 {label}：{done / _MB:.0f}{total} MB")
    return to_job


def _run(urls, st: _State, size, job, session, min_speed, report, label) -> None:
    dead: set[str] = set()
    mismatched: set[str] = set()
    errors: list[str] = []
    failures = attempts = i = 0
    report(st.done)
    while size is None or st.done < size:
        live = [u for u in urls if u not in dead]
        if not live:
            break
        if attempts >= MAX_ATTEMPTS or failures > MAX_RETRIES:
            break
        url = live[i % len(live)]
        attempts += 1
        before = st.done
        advance = True                  # round robin; a dropped mirror's slot goes to the next one
        try:
            if job is not None:
                job.check()
            finished = _fetch(url, st, size, job, session, min_speed if len(live) > 1 else 0, report)
            if finished:
                return
            raise _Retry("连接提前结束")
        except Cancelled:
            raise
        except PbiError:
            raise
        except _Dead as exc:
            dead.add(url)
            advance = False
            if isinstance(exc, _SizeMismatch):
                mismatched.add(url)
            errors.append(f"{_host(url)}: {exc}")
            log.warning("mirror dropped for %s: %s (%s)", label, url, exc)
        except (_Retry, requests.RequestException) as exc:
            errors.append(f"{_host(url)}: {type(exc).__name__}: {exc}")
            log.warning("download of %s from %s interrupted: %s", label, _host(url), exc)
        except OSError as exc:
            if _is_disk_full(exc):
                raise _disk_full(str(exc)) from None
            errors.append(f"{_host(url)}: {type(exc).__name__}: {exc}")
            log.warning("download of %s from %s failed: %s", label, _host(url), exc)
        failures = 0 if st.done - before >= CHUNK else failures + 1
        if advance:
            i += 1
        if failures:
            _backoff(failures)
    if size is not None and st.done >= size:
        return
    detail = "; ".join(errors[-8:])
    if mismatched and mismatched == dead == set(urls):
        raise PbiError(f"{label} 的大小与记录不符（下载地址上的文件可能已经更新）", code="CHECKSUM", detail=detail)
    raise PbiError(f"下载 {label} 失败：所有下载地址都无法完成（可在设置里更换下载端点或代理后重试）",
                   code="DOWNLOAD_FAILED", detail=detail)


def _backoff(failures: int) -> None:
    time.sleep(min(0.25 * failures, 2.0))


def _host(url: str) -> str:
    m = re.match(r"^[a-z]+://([^/]+)", url)
    return m.group(1) if m else url[:40]


def _remote_total(r: requests.Response, offset: int) -> int | None:
    cr = r.headers.get("Content-Range", "")
    m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr)
    if m and m.group(3) != "*":
        return int(m.group(3))
    cl = r.headers.get("Content-Length")
    if cl and cl.isdigit():
        return int(cl) + (offset if r.status_code == 206 else 0)
    return None


def _fetch(url, st: _State, size, job, session, min_speed, report) -> bool:
    """Stream from one mirror into st.part. True when the file is complete (size known and
    reached, or size unknown and the server ended the body normally)."""
    headers = {"Accept-Encoding": "identity"}
    if st.done:
        headers["Range"] = f"bytes={st.done}-"
    with session.get(url, headers=headers, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                     allow_redirects=True) as r:
        if r.status_code == 416:
            m = re.match(r"bytes\s+\*/(\d+)", r.headers.get("Content-Range", ""))
            if m and int(m.group(1)) == st.done:
                return True
            st.reset()
            raise _Retry("服务器拒绝断点续传，重新下载")
        if r.status_code in _FATAL_STATUS:
            raise _Dead(f"HTTP {r.status_code}")
        if r.status_code >= 400:
            raise _Retry(f"HTTP {r.status_code}")
        if st.done and r.status_code == 200:
            log.info("%s ignored the Range header; restarting from 0", _host(url))
            st.reset()
        elif r.status_code == 206:
            m = re.match(r"bytes\s+(\d+)-", r.headers.get("Content-Range", ""))
            if not m or int(m.group(1)) != st.done:
                st.reset()
                raise _Retry("Content-Range 与请求不符")
        total = _remote_total(r, st.done)
        if size is not None and total is not None and total != size:
            raise _SizeMismatch(f"文件大小 {total} 与预期 {size} 不符")
        window: collections.deque[tuple[float, int]] = collections.deque()
        t_start = time.monotonic()
        with open(st.part, "ab") as fh:
            for block in r.iter_content(CHUNK):
                if job is not None:
                    job.check()
                if not block:
                    continue
                if size is not None and st.done + len(block) > size:
                    raise _SizeMismatch("服务器返回的数据比预期多")
                fh.write(block)
                st.hasher.update(block)
                st.done += len(block)
                report(st.done)
                if min_speed:
                    now = time.monotonic()
                    window.append((now, st.done))
                    while window and now - window[0][0] > SPEED_WINDOW_S:
                        window.popleft()
                    if now - t_start >= SPEED_WINDOW_S and window:
                        t0, d0 = window[0]
                        span = max(now - t0, 1e-6)
                        if (st.done - d0) / span < min_speed:
                            raise _Retry(f"速度过慢（{(st.done - d0) / span / 1024:.0f} KB/s）")
    if size is None:
        return True
    return st.done >= size
