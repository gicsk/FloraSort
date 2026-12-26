"""config.json (SPEC 4.3): defaults, deep merge with type checks, atomic save. No secrets here."""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

from .errors import BadInput
from .fsutil import write_json
from .llm_vendors import EFFORTS, VENDORS, clean_base_url, clean_model

log = logging.getLogger(__name__)

DEFAULTS: dict = {
    "schema": 4,
    "wizard_done": False,
    "ui": {"mode": "window", "auto_exit_s": 90},
    "plantnet": {"project": "k-china", "nb_results": 3, "lang": "zh", "concurrency": 2},
    "bioclip": {"enabled": True, "active_model": None, "device": "auto", "precision": "fp16",
                "python_exe": None, "idle_unload_min": 10, "unload_after_batch": True, "batch_size": 16},
    "baidu": {"enabled": True, "photos_per_group": 2},      # used once its two keys are set
    "botai": {"clip_mode": "fallback", "clip_photos_per_group": 2, "taxonclean": True},
    "grouping": {"level": "normal", "gap_s": 300, "max_n": 30},
    "fusion": {"weights": {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0, "learned": 3.0, "botclip": 1.0,
                           "baidu": 1.0},
               "per_source": 3},
    "names": {"gbif_online": True, "inat_zh": True, "remote_cn_budget": 150, "simplify_cn": True},
    "llm": {"mode": "off", "provider": "agy", "model": "", "effort": "low", "base_url": "", "region": "",
            "photos_per_group": 3, "workers": 2, "timeout_s": 300},
    "filing": {"folder_pattern": "{accepted} {cn}"},
    "network": {"proxy": "system", "proxy_url": "", "timeout_s": 60,
                "hf_endpoints": ["https://hf-mirror.com", "https://huggingface.co"],
                "pypi_index": "https://mirrors.aliyun.com/pypi/simple/",
                "python_mirror": "https://registry.npmmirror.com/-/binary/python-build-standalone"},
    "paths": {"models_dir": None, "runtime_dir": None},
    "default_checklist": None,
    "photo_exts": [".jpg", ".jpeg", ".png", ".heic", ".heif"],
}

# Allowed values for string settings.
ENUMS = {
    "ui.mode": ("window", "browser"),
    "bioclip.device": ("auto", "cuda", "cpu"),
    "bioclip.precision": ("fp16", "fp32"),
    "botai.clip_mode": ("off", "fallback", "uncertain", "all"),
    "grouping.level": ("loose", "normal", "strict"),
    "llm.mode": ("off", "uncertain", "all"),
    "llm.provider": tuple(VENDORS),
    "llm.effort": EFFORTS,
    "network.proxy": ("system", "none", "custom"),
}

# Inclusive numeric ranges.
RANGES = {
    "ui.auto_exit_s": (10, 86400),
    "plantnet.nb_results": (1, 20),
    "plantnet.concurrency": (1, 8),
    "bioclip.idle_unload_min": (0, 1440),
    "bioclip.batch_size": (1, 256),
    "botai.clip_photos_per_group": (1, 5),
    "baidu.photos_per_group": (1, 5),
    "llm.photos_per_group": (1, 5),
    "llm.workers": (1, 8),
    "llm.timeout_s": (30, 900),
    "grouping.gap_s": (0, 86400),
    "grouping.max_n": (1, 100),
    "fusion.per_source": (1, 10),
    "fusion.weights.*": (0.0, 100.0),
    "names.remote_cn_budget": (0, 100000),
    "network.timeout_s": (5, 600),
}

# Settings whose default is None but that hold a string when set.
_ABS_PATHS = ("paths.models_dir", "paths.runtime_dir", "bioclip.python_exe")


class Config:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self._data = copy.deepcopy(DEFAULTS)
        if self.path is not None and self.path.exists():
            loaded = self._load_file(self.path)
            if loaded is not None:
                self._data = merge(DEFAULTS, _migrate(loaded), strict=False)

    def get(self, dotted: str, default=None):
        node: Any = self._data
        with self._lock:
            for part in dotted.split("."):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return copy.deepcopy(node)

    def data(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def update(self, patch: dict) -> dict:
        """Deep-merge `patch`, validate types (BadInput on a bad value), drop unknown keys,
        save atomically and return the full config."""
        if not isinstance(patch, dict):
            raise BadInput("设置必须是 JSON 对象")
        with self._lock:
            new = merge(self._data, patch, strict=True)
            if self.path is not None:
                write_json(self.path, new)
            self._data = new
            return copy.deepcopy(new)

    @staticmethod
    def _load_file(path: Path) -> dict | None:
        try:
            with open(path, encoding="utf-8-sig") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("top level is not an object")
            return data
        except (OSError, ValueError) as exc:
            backup = path.with_name(f"{path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
            log.warning("config %s is unreadable (%s); using defaults, old file kept as %s", path, exc, backup.name)
            try:
                os.replace(path, backup)
            except OSError:
                pass
            return None


def _migrate(loaded: dict) -> dict:
    """Bring an older config.json up to date. The file holds every setting, so a changed default
    would never reach existing users. Schema 3 has another grouping rule: the old numbers
    (pause, similarity to the photo before, at most 5-6 photos) do not fit it and are dropped; a
    similarity the user had raised or lowered becomes the level "strict" or "loose". Schema 4:
    Bot.CLIP's "uncertain" becomes "fallback", which came later and does the same good with fewer
    calls; "off" stays, the user may not want photos sent there."""
    try:
        schema = int(loaded.get("schema") or 1)
    except (TypeError, ValueError):
        schema = 1
    loaded, g, bot = dict(loaded), loaded.get("grouping"), loaded.get("botai")
    if schema < 4 and isinstance(bot, dict) and bot.get("clip_mode") == "uncertain":
        loaded["botai"] = {**bot, "clip_mode": "fallback"}
    if schema < 3:
        sim = g.get("min_sim") if isinstance(g, dict) else None
        sim = sim if isinstance(sim, (int, float)) else 0.6
        level = "strict" if sim > 0.65 else "loose" if sim < 0.55 else "normal"
        loaded["grouping"] = {"level": level}
    return loaded


def merge(base: dict, patch: dict, *, strict: bool, prefix: str = "") -> dict:
    """Return a copy of `base` with `patch` deep-merged in. Keys absent from DEFAULTS are dropped.
    strict=True raises BadInput on an invalid value; strict=False keeps the old value instead."""
    out = copy.deepcopy(base)
    for key, value in patch.items():
        dotted = f"{prefix}{key}"
        default = _default_for(dotted)
        if default is _MISSING or dotted == "schema":
            if default is _MISSING:
                log.debug("dropping unknown config key %s", dotted)
            continue
        if isinstance(default, dict):
            if not isinstance(value, dict):
                _fail(strict, dotted, "应为对象")
                continue
            out[key] = merge(out.get(key) or {}, value, strict=strict, prefix=dotted + ".")
            continue
        try:
            out[key] = _coerce(dotted, default, value)
        except ValueError as exc:
            _fail(strict, dotted, str(exc))
    return out


_MISSING = object()


def _default_for(dotted: str):
    node: Any = DEFAULTS
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _fail(strict: bool, dotted: str, why: str) -> None:
    if strict:
        raise BadInput(f"设置项 {dotted} 无效：{why}", detail=dotted)
    log.warning("ignoring invalid config value for %s: %s", dotted, why)


def _coerce(dotted: str, default, value):
    if default is None:  # optional string
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise ValueError("应为文字或 null")
        value = value.strip().strip('"')
        if dotted in _ABS_PATHS and not os.path.isabs(value):
            raise ValueError("必须是绝对路径")
        return value
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
            return value.lower() in ("true", "1")
        raise ValueError("应为 true 或 false")
    if isinstance(default, (int, float)):
        if isinstance(value, bool):
            raise ValueError("应为数字")
        try:
            num = float(value) if isinstance(value, str) else value
        except ValueError:
            raise ValueError("应为数字") from None
        if not isinstance(num, (int, float)) or not math.isfinite(num):
            raise ValueError("应为数字")
        if isinstance(default, int):
            if float(num) != int(num):
                raise ValueError("应为整数")
            num = int(num)
        else:
            num = float(num)
        lo_hi = RANGES.get(dotted) or RANGES.get(dotted.rsplit(".", 1)[0] + ".*")
        if lo_hi and not (lo_hi[0] <= num <= lo_hi[1]):
            raise ValueError(f"应在 {lo_hi[0]} 到 {lo_hi[1]} 之间")
        return num
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError("应为文字")
        allowed = ENUMS.get(dotted)
        if allowed and value not in allowed:
            raise ValueError(f"只能是 {' / '.join(allowed)}")
        if dotted == "llm.model":
            return clean_model(value)
        if dotted == "llm.base_url":
            return clean_base_url(value)
        return value
    if isinstance(default, list):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError("应为文字列表")
        if dotted == "photo_exts":
            exts = []
            for v in value:
                v = v.strip().lower()
                v = v if v.startswith(".") else "." + v
                if len(v) > 1 and v not in exts:
                    exts.append(v)
            if not exts:
                raise ValueError("至少要有一种扩展名")
            return exts
        return [v.strip() for v in value if v.strip()]
    raise ValueError("类型不支持")
