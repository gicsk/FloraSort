"""quota.py: quota.json bookkeeping (SPEC 4.5)."""
from __future__ import annotations

import json
import threading
from datetime import date, timedelta

from florasort import quota as quota_mod
from florasort.fsutil import now_iso
from florasort.quota import Quota


def test_fresh_file(tmp_path):
    q = Quota(tmp_path / "quota.json")
    assert q.plantnet_remaining() is None
    assert q.botclip_remaining() == 100
    snap = q.snapshot()
    assert snap["plantnet"] == {"remaining": None, "as_of": None}
    assert snap["botclip"] == {"date": date.today().isoformat(), "used": 0, "exhausted": False}
    assert not (tmp_path / "quota.json").exists()        # reading never writes


def test_plantnet_reported(tmp_path):
    path = tmp_path / "quota.json"
    q = Quota(path)
    q.plantnet_reported(463)
    assert q.plantnet_remaining() == 463
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["plantnet"]["remaining"] == 463
    assert data["plantnet"]["as_of"][:10] == date.today().isoformat()
    q.plantnet_reported("12")
    assert q.plantnet_remaining() == 12
    q.plantnet_reported(-5)
    assert q.plantnet_remaining() == 0
    q.plantnet_reported("not a number")
    assert q.plantnet_remaining() == 0


def test_plantnet_stale_report_is_unknown(tmp_path):
    path = tmp_path / "quota.json"
    yesterday = (date.today() - timedelta(days=2)).isoformat()
    path.write_text(json.dumps({"plantnet": {"remaining": 3, "as_of": yesterday + "T23:00:00"}}), encoding="utf-8")
    assert Quota(path).plantnet_remaining() is None


def test_botclip_counter(tmp_path):
    path = tmp_path / "quota.json"
    q = Quota(path)
    q.botclip_add()
    q.botclip_add(4)
    assert q.botclip_used() == 5
    assert q.botclip_remaining() == 95
    assert q.botclip_remaining(limit=5) == 0
    q.botclip_exhausted()
    assert q.botclip_remaining() == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["botclip"] == {"date": date.today().isoformat(), "used": 5, "exhausted": True}


def test_botclip_resets_on_a_new_day(tmp_path, monkeypatch):
    path = tmp_path / "quota.json"
    q = Quota(path)
    q.botclip_add(100)
    q.botclip_exhausted()
    assert q.botclip_remaining() == 0
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    monkeypatch.setattr(quota_mod, "_today", lambda: tomorrow)
    assert q.botclip_remaining() == 100
    q.botclip_add()
    assert q.snapshot()["botclip"] == {"date": tomorrow, "used": 1, "exhausted": False}


def test_shared_between_instances_and_corrupt_file(tmp_path):
    path = tmp_path / "quota.json"
    a, b = Quota(path), Quota(path)
    a.botclip_add(3)
    b.botclip_add(2)
    assert a.botclip_used() == 5
    path.write_text("{broken", encoding="utf-8")
    assert a.botclip_remaining() == 100
    path.write_text(json.dumps({"plantnet": [], "botclip": {"used": "x", "date": 5}}), encoding="utf-8")
    snap = a.snapshot()
    assert snap["plantnet"]["remaining"] is None and snap["botclip"]["used"] == 0


def test_concurrent_adds(tmp_path):
    q = Quota(tmp_path / "quota.json")
    threads = [threading.Thread(target=q.botclip_add) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert q.botclip_used() == 40


def test_as_of_format(tmp_path):
    q = Quota(tmp_path / "quota.json")
    q.plantnet_reported(1)
    as_of = q.snapshot()["plantnet"]["as_of"]
    assert len(as_of) == len(now_iso()) == 19 and as_of[10] == "T"


def test_plantnet_count_starts_again_at_midnight_utc(tmp_path, monkeypatch):
    """my.plantnet.org/doc/api/quota: 00:00 UTC, whatever the date is here (08:00 in China)."""
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    q = Quota(tmp_path / "quota.json")
    for at, known in ((midnight + timedelta(seconds=1), True), (midnight - timedelta(seconds=1), False)):
        stamp = at.astimezone().replace(tzinfo=None).isoformat(timespec="seconds")
        q._save({"plantnet": {"remaining": 7, "as_of": stamp}})
        assert q.plantnet_remaining() == (7 if known else None)
    text = Quota.plantnet_reset(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc))
    local = datetime(2026, 12, 24, tzinfo=timezone.utc).astimezone()
    assert text.strip().endswith(local.strftime("%H:%M")) and text[:2] in ("今天", "明天")
