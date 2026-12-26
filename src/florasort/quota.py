"""Daily quotas (SPEC 4.5): quota.json.

- Pl@ntNet: whatever the server last reported in `remainingIdentificationRequests`. The count starts
  again at 00:00 UTC (my.plantnet.org/doc/api/quota), 08:00 in China.
- Bot.CLIP: counted locally per local calendar day (100 calls a day); the counter starts again
  at 0 when the date changes. `exhausted` is set when the server refuses because of a limit: it does
  not say until when, so Bot.CLIP is left alone for the rest of the day and then tried again.
- Baidu: free calls are given once, not per day, and the server never says how many are left: only the
  calls made here are counted, for each account (a hash of its API Key). `refused` = when it last said that
  a limit is reached (None after an answer).

The file is re-read before every change, so the GUI and a `florasort-cli` process can share it.
"""
from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .fsutil import now_iso, read_json, write_json

log = logging.getLogger(__name__)

BOTCLIP_DAILY_LIMIT = 100


def _today() -> str:
    return date.today().isoformat()


def _utc_day(stamp: str) -> date | None:
    """UTC date of a local time stamp (fsutil.now_iso)."""
    try:
        return datetime.fromisoformat(stamp).astimezone(timezone.utc).date()
    except ValueError:
        return None


class Quota:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    # -- storage -------------------------------------------------------------------------------
    def _load(self) -> dict:
        raw = read_json(self.path, {})
        data = raw if isinstance(raw, dict) else {}
        pn = data.get("plantnet") if isinstance(data.get("plantnet"), dict) else {}
        bc = data.get("botclip") if isinstance(data.get("botclip"), dict) else {}
        remaining = pn.get("remaining")
        out = {"plantnet": {"remaining": remaining if isinstance(remaining, int) and remaining >= 0 else None,
                            "as_of": pn.get("as_of") if isinstance(pn.get("as_of"), str) else None},
               "botclip": {"date": bc.get("date") if isinstance(bc.get("date"), str) else _today(),
                           "used": bc.get("used") if isinstance(bc.get("used"), int) and bc["used"] >= 0 else 0,
                           "exhausted": bool(bc.get("exhausted", False))}}
        bd = data.get("baidu") if isinstance(data.get("baidu"), dict) else {}
        out["baidu"] = {k: {"used": v["used"] if isinstance(v.get("used"), int) and v["used"] >= 0 else 0,
                            "refused": v["refused"] if isinstance(v.get("refused"), str) else None}
                        for k, v in bd.items() if isinstance(v, dict)}
        if out["botclip"]["date"] != _today():  # a new day: Bot.CLIP starts from 0 again
            out["botclip"] = {"date": _today(), "used": 0, "exhausted": False}
        return out

    def _save(self, data: dict) -> None:
        try:
            write_json(self.path, data)
        except OSError as exc:  # quota bookkeeping must never break identification
            log.warning("cannot write %s: %s", self.path, exc)

    # -- Pl@ntNet ------------------------------------------------------------------------------
    def plantnet_reported(self, remaining: int) -> None:
        """Store the server's `remainingIdentificationRequests`."""
        try:
            value = max(0, int(remaining))
        except (TypeError, ValueError):
            return
        with self._lock:
            data = self._load()
            data["plantnet"] = {"remaining": value, "as_of": now_iso()}
            self._save(data)

    def plantnet_forget(self) -> None:
        """Another key was set: the count belongs to the old one."""
        with self._lock:
            data = self._load()
            data["plantnet"] = {"remaining": None, "as_of": None}
            self._save(data)

    def plantnet_remaining(self) -> int | None:
        """Last reported remaining identifications, or None when unknown or reported before the
        last reset."""
        with self._lock:
            pn = self._load()["plantnet"]
        if pn["remaining"] is None or not pn["as_of"] or _utc_day(pn["as_of"]) != datetime.now(timezone.utc).date():
            return None
        return pn["remaining"]

    @staticmethod
    def plantnet_reset(now: datetime | None = None) -> str:
        """When the count starts again, in local time: "今天 08:00" / "明天 08:00"."""
        now = now or datetime.now(timezone.utc)
        at = datetime.combine(now.astimezone(timezone.utc).date() + timedelta(days=1), datetime.min.time(), timezone.utc)
        here, there = now.astimezone(), at.astimezone()
        return ("今天" if here.date() == there.date() else "明天") + there.strftime(" %H:%M ")

    # -- Bot.CLIP ------------------------------------------------------------------------------
    def botclip_add(self, n=1) -> None:
        """Count n Bot.CLIP calls made today."""
        with self._lock:
            data = self._load()
            data["botclip"]["used"] += max(0, int(n))
            self._save(data)

    def botclip_exhausted(self) -> None:
        """The server refused because of a limit: no more calls today."""
        with self._lock:
            data = self._load()
            data["botclip"]["exhausted"] = True
            self._save(data)

    def botclip_refused(self) -> bool:
        """The server refused today (not: our own count is at the limit)."""
        with self._lock:
            return self._load()["botclip"]["exhausted"]

    def botclip_used(self) -> int:
        with self._lock:
            return self._load()["botclip"]["used"]

    def botclip_remaining(self, limit=BOTCLIP_DAILY_LIMIT) -> int:
        with self._lock:
            bc = self._load()["botclip"]
        if bc["exhausted"]:
            return 0
        return max(0, int(limit) - bc["used"])

    # -- Baidu ---------------------------------------------------------------------------------
    def baidu(self, key: str) -> dict:
        """{"used", "refused"} of one account (sources.baidu.key_id)."""
        with self._lock:
            return self._load()["baidu"].get(key) or {"used": 0, "refused": None}

    def _baidu_set(self, key: str, **new) -> None:
        with self._lock:
            data = self._load()
            data["baidu"][key] = {**self.baidu(key), **new}
            self._save(data)

    def baidu_add(self, n: int, key: str) -> None:
        with self._lock:
            self._baidu_set(key, used=self.baidu(key)["used"] + max(0, int(n)))

    def baidu_exhausted(self, key: str) -> None:
        """The server said that a limit is reached. Only for display: the next run asks again."""
        self._baidu_set(key, refused=now_iso())

    def baidu_ok(self, key: str) -> None:
        with self._lock:
            if self.baidu(key)["refused"]:
                self._baidu_set(key, refused=None)

    # -- all -----------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        """The quota.json content (Bot.CLIP already rolled over to today)."""
        with self._lock:
            return self._load()
