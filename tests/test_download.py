"""bioclip.download against a local Range server (SPEC 5.4 / 12): full download, Range resume,
mirror switch (dead / dropped / slow / Range ignored), checksum and size mismatch, disk full,
cancel + resume, progress reporting. No network."""
from __future__ import annotations

import hashlib
import os
import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from range_server import RangeServer  # noqa: E402

from florasort.bioclip import download as dl  # noqa: E402
from florasort.errors import Cancelled, PbiError  # noqa: E402

SIZE = 600_000
BLOB = os.urandom(SIZE)
SHA = hashlib.sha256(BLOB).hexdigest()


@pytest.fixture(scope="module")
def srv():
    s = RangeServer({"f.bin": BLOB}).start()
    yield s
    s.stop()


@pytest.fixture(autouse=True)
def reset(srv, monkeypatch):
    srv.log.clear()
    srv.counts.clear()
    monkeypatch.setattr(dl, "CHUNK", 16 * 1024)       # small blocks so mid-file events happen
    monkeypatch.setattr(dl, "_backoff", lambda n: None)     # no back-off delays in tests


class Job:
    def __init__(self, cancel_after: int | None = None):
        self.checks = 0
        self.cancel_after = cancel_after
        self.events: list[tuple] = []
        self.cancel_requested = False

    def check(self):
        self.checks += 1
        if self.cancel_after is not None and self.checks > self.cancel_after:
            self.cancel_requested = True
            raise Cancelled()

    def progress(self, done=None, *, inc=0, total=None, message=None):
        self.events.append((done, total, message))


def test_full_download(srv, tmp_path):
    dest = tmp_path / "sub" / "f.bin"
    job = Job()
    got = dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA.upper(), job=job)
    assert got == dest and dest.read_bytes() == BLOB
    assert not dest.with_name("f.bin.part").exists()
    assert job.checks > 10                                  # checked between blocks
    assert job.events[-1][0] == SIZE and job.events[-1][1] == SIZE and "MB" in job.events[-1][2]


def test_already_downloaded_is_verified_not_fetched(srv, tmp_path):
    dest = tmp_path / "f.bin"
    dest.write_bytes(BLOB)
    assert dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA) == dest
    assert srv.requests() == []
    dest.write_bytes(BLOB[:-1] + bytes([BLOB[-1] ^ 0xFF]))                  # same size, wrong content -> fetched again
    dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB and len(srv.requests()) == 1


def test_resume_from_part_file(srv, tmp_path):
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(BLOB[:250_000])
    dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB
    assert [r[2] for r in srv.requests()] == ["bytes=250000-"]


def test_complete_part_file_needs_no_request(srv, tmp_path):
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(BLOB)
    dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB and srv.requests() == []


def test_oversized_part_file_restarts(srv, tmp_path):
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(BLOB + b"extra")
    dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB and srv.requests()[0][2] is None


def test_dropped_connections_resume_on_same_mirror(srv, tmp_path):
    srv.cut_bytes = 150_000
    dest = tmp_path / "f.bin"
    dl.download([srv.url("cut", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB
    ranges = [r[2] for r in srv.requests("cut")]
    assert ranges[0] is None and len(ranges) >= 4
    assert all(r.startswith("bytes=") for r in ranges[1:])


def test_switches_to_next_mirror(srv, tmp_path):
    srv.cut_bytes = 100_000
    dest = tmp_path / "f.bin"
    urls = [srv.url("missing", "f.bin"), srv.url("cut", "f.bin"), srv.url("ok", "f.bin")]
    dl.download(urls, dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB
    assert len(srv.requests("missing")) == 1               # a 404 mirror is dropped, not retried
    ok = srv.requests("ok")
    assert ok and ok[0][2] and ok[0][2] != "bytes=0-"     # continued where the cut mirror stopped


def test_flaky_server_error_is_retried(srv, tmp_path):
    srv.flaky_failures = 2
    dest = tmp_path / "f.bin"
    dl.download([srv.url("flaky", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB and len(srv.requests("flaky")) == 3


def test_range_ignored_restarts_from_zero(srv, tmp_path):
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(BLOB[:200_000])
    dl.download([srv.url("norange", "f.bin")], dest, size=SIZE, sha256=SHA)
    assert dest.read_bytes() == BLOB


def test_slow_mirror_is_abandoned(srv, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "SPEED_WINDOW_S", 0.3)
    srv.slow_piece, srv.slow_delay = 4096, 0.05         # ~80 KB/s, below min_speed
    dest = tmp_path / "f.bin"
    dl.download([srv.url("slow", "f.bin"), srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA,
                min_speed=200_000)
    assert dest.read_bytes() == BLOB
    ok = srv.requests("ok")
    assert ok and ok[0][2] is not None                  # resumed the slow mirror's partial file


def test_slow_single_mirror_is_kept(srv, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "SPEED_WINDOW_S", 0.2)
    srv.slow_piece, srv.slow_delay = 65536, 0.02
    dest = tmp_path / "f.bin"
    dl.download([srv.url("slow", "f.bin")], dest, size=SIZE, sha256=SHA, min_speed=10**9)
    assert dest.read_bytes() == BLOB and len(srv.requests("slow")) == 1


def test_sha_mismatch_deletes_part(srv, tmp_path):
    dest = tmp_path / "f.bin"
    with pytest.raises(PbiError) as ei:
        dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256="0" * 64)
    assert ei.value.code == "CHECKSUM"
    assert not dest.exists() and not dest.with_name("f.bin.part").exists()


def test_size_mismatch_is_checksum_error(srv, tmp_path):
    dest = tmp_path / "f.bin"
    with pytest.raises(PbiError) as ei:
        dl.download([srv.url("ok", "f.bin"), srv.url("norange", "f.bin")], dest, size=SIZE + 10, sha256=None)
    assert ei.value.code == "CHECKSUM"
    assert not dest.exists()


def test_all_mirrors_dead(srv, tmp_path):
    with pytest.raises(PbiError) as ei:
        dl.download([srv.url("missing", "f.bin"), "http://127.0.0.1:9/f.bin"], tmp_path / "f.bin",
                    size=SIZE, sha256=SHA)
    assert ei.value.code == "DOWNLOAD_FAILED" and "missing" not in ei.value.message
    assert "HTTP 404" in ei.value.detail
    with pytest.raises(PbiError) as ei:
        dl.download([], tmp_path / "f.bin", size=SIZE, sha256=SHA)
    assert ei.value.code == "DOWNLOAD_FAILED"


def test_unknown_size_and_sha(srv, tmp_path):
    dest = tmp_path / "f.bin"
    dl.download([srv.url("ok", "f.bin")], dest, size=None, sha256=None)
    assert dest.read_bytes() == BLOB


def test_disk_full_before_downloading(srv, tmp_path, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda p: Usage(10**9, 10**9 - 1000, 1000))
    with pytest.raises(PbiError) as ei:
        dl.download([srv.url("ok", "f.bin")], tmp_path / "f.bin", size=SIZE, sha256=SHA)
    assert ei.value.code == "DISK_FULL" and ei.value.status == 507
    assert srv.requests() == []


def test_disk_full_while_writing(srv, tmp_path, monkeypatch):
    real_open = open

    class Full:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

        def write(self, b):
            raise OSError(28, "No space left on device")

    def fake_open(path, mode="r", *a, **kw):
        fh = real_open(path, mode, *a, **kw)
        return Full(fh) if mode == "ab" else fh

    monkeypatch.setattr("builtins.open", fake_open)
    with pytest.raises(PbiError) as ei:
        dl.download([srv.url("ok", "f.bin")], tmp_path / "f.bin", size=SIZE, sha256=SHA)
    assert ei.value.code == "DISK_FULL"


def test_cancel_keeps_part_and_resume_finishes(srv, tmp_path):
    dest = tmp_path / "f.bin"
    with pytest.raises(Cancelled):
        dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA, job=Job(cancel_after=8))
    part = dest.with_name("f.bin.part")
    have = part.stat().st_size
    assert 0 < have < SIZE and not dest.exists()
    srv.log.clear()
    dl.download([srv.url("ok", "f.bin")], dest, size=SIZE, sha256=SHA, job=Job())
    assert dest.read_bytes() == BLOB
    assert srv.requests()[0][2] == f"bytes={have}-"


def test_progress_callback_overrides_job(srv, tmp_path):
    seen = []
    job = Job()
    dl.download([srv.url("ok", "f.bin")], tmp_path / "f.bin", size=SIZE, sha256=SHA, job=job,
                progress=lambda done, total: seen.append((done, total)))
    assert seen[0] == (0, SIZE) and seen[-1] == (SIZE, SIZE)
    assert job.events == []


def test_sha256_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(BLOB)
    assert dl.sha256_file(p) == SHA
