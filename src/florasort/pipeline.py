"""Batch identification (SPEC 6.1 / 6.2): scan -> embed -> group -> identify -> Bot.CLIP -> LLM -> names.

One folder = one batch. Running a batch again only adds the photos that are not in it yet (by path
or fingerprint); every answer is cached (Pl@ntNet / Baidu / Bot.CLIP in cache.sqlite, image embeddings in
emb_<model>.sqlite), so a cancelled run simply continues where it stopped. `refresh` recomputes the
candidates of groups that have not been moved; `retry` recomputes groups whose Pl@ntNet / Baidu / Bot.CLIP
answer is still pending (quota used up, key or network problem).

Sources per group (internal keys, SPEC 3.5): plantnet, baidu, checklist, bioclip, learned, botclip. Baidu is
asked about every group once its two keys are set; without them nothing about it is stored in a group. The
fusion, confidence and gallery boost are the numpy port of plant-id identify_folder.Identifier.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import __version__, fusion, grouping, imaging, mover, transfer
from .batches import (FINISHED, aside_photos, batch_lock, decision_state, deleted_fps, known_photos, members, moved_group_ids, pending_lists,
                      photos_changed, read_decisions, remap_decisions, taken_out, used_fps)
from .errors import BadInput, Cancelled, Conflict, NotFound, PbiError
from .fsutil import now_iso
from .names.latin import by_chinese_name
from .names.parse import parse_name
from .names.zh import best_cn, clean_cn
from .paths import is_cloud_only, long_path
from .sources.baidu import NO_LATIN, average
from .sources.plantnet import MAX_IMAGES

log = logging.getLogger(__name__)

STAGES = [("scan", "扫描照片"), ("embed", "计算图像特征"), ("group", "分组"), ("identify", "识别"),
          ("botclip", "Bot.CLIP 补查"), ("llm", "LLM 复核"), ("names", "补全中文名")]
SOURCE_ORDER = ("plantnet", "baidu", "checklist", "bioclip", "learned", "botclip")
SOURCE_ZH = {"plantnet": "Pl@ntNet", "baidu": "百度", "bioclip": "BioCLIP", "botclip": "Bot.CLIP", "llm": "LLM"}      # as in a group's status
# fallback: 中 / 低 groups with neither a Pl@ntNet nor a Baidu answer; uncertain: every 中 / 低 group. Bot.CLIP
# can stand in for Pl@ntNet, but adds next to nothing on top of it (fusion.confidence has the numbers).
BOTCLIP_MODES = ("off", "fallback", "uncertain", "all")
BOTCLIP_LATER = ("fallback", "uncertain")     # which groups to ask about is known after fusion
LLM_MODES = ("off", "uncertain", "all")
LLM_LABEL = "LLM"          # evidence key of the candidate the LLM chose
LLM_SHOWN = 5              # candidates the LLM is shown (sources.llm.MAX_CANDIDATES)
RETRY_SOURCES = ("plantnet", "baidu", "botclip", "llm")
SAVE_EVERY = 10
TIME_FMT = "%Y-%m-%d %H:%M:%S"
_PROJECT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
_CJK = re.compile(r"[一-鿿]")
_NO_PLANT = re.compile(r"非植物|不是植物|并非植物|没有植物|无植物")     # in the LLM's name or reason
# errors after which a source should simply be asked again later (status "pending")
_RETRYABLE = {"PLANTNET_QUOTA", "PLANTNET_AUTH", "BAIDU_QUOTA", "BAIDU_AUTH", "BOTAI_LIMIT", "BOTAI_DAILY_LIMIT", "BOTAI_AUTH", "NO_KEY", "NETWORK",
              "UPSTREAM", "LLM_QUOTA", "LLM_AUTH", "LLM_TIMEOUT", "LLM_MODEL", "LLM_REGION"}
# errors that make every further call of that source pointless during this run
_STOPPING = {"PLANTNET_QUOTA", "PLANTNET_AUTH", "BAIDU_QUOTA", "BAIDU_AUTH", "BOTAI_LIMIT", "BOTAI_DAILY_LIMIT", "BOTAI_AUTH", "NO_KEY", "LLM_QUOTA", "LLM_AUTH",
             "LLM_MODEL", "LLM_REGION"}
LLM_MAX_NETWORK_FAILURES = 3        # in a row: the connection is down, stop asking
BAIDU_MAX_FAILURES = 3              # in a row: no connection, or errors of the server


# -- options -----------------------------------------------------------------------------------------
def _reused_text(paths: list[str]) -> str:
    names = "、".join(os.path.basename(p) for p in paths[:3]) + (" 等" if len(paths) > 3 else "")
    return f"{len(paths)} 张照片和已经移走的照片同名（{names}），不会识别；请先给它们改名"


def _bot_wanted(mode: str, level: str, answered: bool) -> bool:
    """Should Bot.CLIP look at a group with this confidence? answered: by Pl@ntNet or Baidu."""
    if mode == "all":
        return level != ""              # "": the user names this group
    return level in ("中", "低") and (mode == "uncertain" or (mode == "fallback" and not answered))


def drop_baidu_waits(groups: list[dict]) -> bool:
    """Baidu is switched off for the batch: nothing waits for it any more."""
    waits = [g for g in groups if (g.get("status") or {}).get("baidu") in ("pending", "error")]
    for g in waits:
        g["status"].pop("baidu")
        (g.get("errors") or {}).pop("baidu", None)
    return bool(waits)


def _answered(g: dict) -> bool:
    """Pl@ntNet answered, or Baidu gave a name that photos can be filed under."""
    label = fusion.SOURCE_LABELS["baidu"]
    return (g.get("status") or {}).get("plantnet") == "done" or any(label in (c.get("evidence") or {}) for c in g.get("candidates") or [])


@dataclass
class BatchOptions:
    checklist_id: str | None = None
    project: str = "k-china"
    use_bioclip: bool = True
    layer_id: str | None = None
    use_baidu: bool = True              # when its keys are set
    botclip_mode: str = "off"
    llm_mode: str = "off"
    level: str = "normal"
    gap_s: float = grouping.MAX_GAP_S
    max_n: int = grouping.MAX_N
    refresh: bool = False
    retry: list[str] = field(default_factory=list)
    aside: list[str] | None = None      # identify these photos that were set aside, not the folder's new ones
    aside_one: bool = False             # ... as one group instead of grouping them
    changed: bool = False               # also recompute the groups whose photos were changed by hand
    group_only: bool = False            # new photos are only grouped, the user names the groups

    def validate(self) -> "BatchOptions":
        if self.botclip_mode not in BOTCLIP_MODES:
            raise BadInput("Bot.CLIP 档位只能是 off / fallback / uncertain / all")
        if self.llm_mode not in LLM_MODES:
            raise BadInput("LLM 复核档位只能是 off / uncertain / all")
        if not isinstance(self.project, str) or not _PROJECT_RE.match(self.project):
            raise BadInput("Pl@ntNet 范围参数不对（例如 k-china、all、none）")
        bad = [s for s in self.retry if s not in RETRY_SOURCES]
        if bad:
            raise BadInput(f"retry 只能包含 plantnet / baidu / botclip / llm：{bad}")
        try:
            self.gap_s, self.max_n = float(self.gap_s), int(self.max_n)
        except (TypeError, ValueError):
            raise BadInput("分组参数必须是数字") from None
        if not (0 <= self.gap_s <= 86400 and 1 <= self.max_n <= 100):
            raise BadInput("分组参数超出范围：间隔 0–86400 秒，每组 1–100 张")
        if self.level not in grouping.LEVELS:
            raise BadInput("分组松紧只能是 loose / normal / strict")
        if self.aside is not None and not (isinstance(self.aside, (list, tuple)) and all(isinstance(p, str) for p in self.aside)):
            raise BadInput("aside 必须是照片路径的列表")
        for name in ("checklist_id", "layer_id"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, str) or not v.strip()):
                setattr(self, name, None)
        return self

    @classmethod
    def from_dict(cls, data: dict | None, *, settings: dict | None = None, config=None) -> "BatchOptions":
        """Options from an API body. Keys the body leaves out come from the batch's stored
        settings (continuing / retrying a batch), then from config defaults."""
        data = data or {}
        settings = settings or {}
        if not isinstance(data, dict):
            raise BadInput("请求体必须是 JSON 对象")

        def cfg(key, default):
            return config.get(key, default) if config is not None else default

        def pick(key, stored_key, default):
            if key in data:
                return data[key]
            if stored_key and stored_key in settings and settings[stored_key] is not None:
                return settings[stored_key]
            return default

        g_req = data.get("grouping") if isinstance(data.get("grouping"), dict) else {}
        g_set = settings.get("grouping") if isinstance(settings.get("grouping"), dict) else {}
        if "level" not in g_set:        # stored by an early test version: numbers of another rule
            g_set = {}
        g_cfg = cfg("grouping", {}) or {}

        def gpick(key, default):
            for src in (g_req, data, g_set, g_cfg):
                if key in src and src[key] is not None:
                    return src[key]
            return default

        use_bioclip = pick("use_bioclip", "use_bioclip", None)
        if use_bioclip is None:
            use_bioclip = bool(cfg("bioclip.enabled", True)) if not settings else settings.get("model_id") is not None
        retry = data.get("retry") or []
        if isinstance(retry, str):
            retry = [s.strip() for s in retry.split(",") if s.strip()]
        opts = cls(
            checklist_id=data["checklist_id"] if "checklist_id" in data else settings.get("checklist_id",
                                                                                     cfg("default_checklist", None)),
            project=pick("project", "project", cfg("plantnet.project", "k-china")) or "none",
            use_bioclip=bool(use_bioclip),
            layer_id=data["layer_id"] if "layer_id" in data else settings.get("layer_id"),
            use_baidu=bool(pick("use_baidu", "use_baidu", cfg("baidu.enabled", True))),
            botclip_mode=pick("botclip_mode", "botclip_mode", cfg("botai.clip_mode", "off")) or "off",
            llm_mode=pick("llm_mode", "llm_mode", cfg("llm.mode", "off")) or "off",
            level=gpick("level", "normal"), gap_s=gpick("gap_s", grouping.MAX_GAP_S),
            max_n=gpick("max_n", grouping.MAX_N),
            refresh=bool(data.get("refresh", False)),
            retry=list(retry) if isinstance(retry, (list, tuple)) else [],
            aside=data.get("aside"), aside_one=bool(data.get("aside_one", False)), changed=bool(data.get("changed", False)),
            group_only=bool(pick("group_only", "group_only", False)),
        )
        return opts.validate()

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def only_groups(self) -> bool:
        """This run asks nobody about a species. Groups that are to be identified again still are."""
        return self.group_only and not (self.retry or self.refresh or self.changed)

    def used(self) -> "BatchOptions":
        """The options this run works with. Those of the sources are kept in the batch for a later run."""
        return replace(self, project="none", layer_id=None, use_baidu=False, botclip_mode="off", llm_mode="off") if self.only_groups else self

    @property
    def wants_baidu(self) -> bool:
        """Also when it is switched off for the batch but a retry asks for it."""
        return self.use_baidu or "baidu" in self.retry

    @property
    def wants_botclip(self) -> bool:
        """Also with the mode off when a retry was asked for: then only the groups that are waiting."""
        return self.botclip_mode != "off" or "botclip" in self.retry


# -- small fallbacks so a missing component degrades instead of failing -----------------------------
class _NullResolver:
    """Used when the name resolver is unavailable: every name is its own species."""

    def prefetch(self, names, **_kw) -> None:
        pass

    def accepted(self, name: str) -> dict:
        return {"name": name, "family": "", "genus": name.split()[0] if name else "", "source": ""}

    def same_species_keys(self, name: str) -> set[str]:
        return {"n:" + name}

    def canonical_key(self, name: str) -> str:
        return "n:" + name

    def chinese_family(self, family: str) -> str:
        return ""

    def remote_cn(self, names, budget, **kw) -> dict:
        return {}


class _NullLibrary:
    species: list[str] = []
    photos: list[dict] = []

    def index_of(self, sci):
        return None

    def cn_name(self, sci) -> str:
        return ""

    def target_folder(self, sci, cn):
        return "", False, ""

    def gallery(self, model_id, emb):
        return None


def _usable(component) -> bool:
    """False for None and for app.Placeholder stand-ins (falsy)."""
    return component is not None and bool(component)


def _call(fn: Callable, default=None, what: str = ""):
    try:
        return fn()
    except Cancelled:
        raise
    except Exception as exc:
        if what:
            log.info("%s failed: %s", what, exc)
        return default


def engine_state(ctx) -> tuple[Any | None, str]:
    """(engine, "") when BioCLIP can be used now, else (None, Chinese reason)."""
    engine = getattr(ctx, "engine", None)
    if not _usable(engine):
        return None, "本地 BioCLIP 组件不可用"
    try:
        ok, reason = engine.available()
    except Exception as exc:
        return None, f"本地 BioCLIP 不可用：{getattr(exc, 'message', exc)}"
    return (engine, "") if ok else (None, reason or "本地 BioCLIP 不可用")


def baidu_ready(ctx) -> bool:
    """Baidu can be asked: both keys are set."""
    client = getattr(ctx, "baidu", None)
    return _usable(client) and _usable(getattr(ctx, "latin", None)) and bool(_call(client.configured, False))


def clean_folder(folder: str) -> str:
    """Pasted paths often carry quotes or spaces."""
    f = str(folder or "").strip().strip('"').strip("'").strip()
    if not f:
        raise BadInput("请选择照片文件夹")
    return os.path.normpath(os.path.abspath(f))


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _fmt_time(t: datetime) -> str:
    return t.strftime(TIME_FMT)


class _CheckOnly:
    """A job for a step that is no stage of its own: its counts are not shown, everything else is."""

    def __init__(self, job):
        self._job, self.check, self.warn = job, job.check, job.warn

    def progress(self, *a, message: str | None = None, **kw) -> None:
        if message:
            self._job.progress(message=message)


# -- Identifier ----------------------------------------------------------------------------------------
class Identifier:
    """Everything needed to identify one group of photos: sources, checklist, gallery, layer."""

    def __init__(self, ctx, folder, opts: BatchOptions, engine, checklist: tuple | None, gallery, layer,
                 thumbs_dir: Path, *, job=None, model_calibrated: bool | None = None):
        self.ctx, self.folder, self.opts, self.engine = ctx, folder, opts, engine
        self.gallery, self.layer, self.thumbs_dir, self.job = gallery, layer, Path(thumbs_dir), job
        cfg = ctx.config
        self.resolver = ctx.names if _usable(getattr(ctx, "names", None)) else _NullResolver()
        self.library = ctx.library if _usable(getattr(ctx, "library", None)) else _NullLibrary()
        self.per_source = int(cfg.get("fusion.per_source", 3) or 3)
        self.weights = {**fusion.DEFAULT_WEIGHTS, **(cfg.get("fusion.weights") or {})}
        if layer is not None:
            self.weights["learned"] = float(layer.weight)
        self.pattern = cfg.get("filing.folder_pattern") or mover.DEFAULT_PATTERN
        self.nb_results = max(int(cfg.get("plantnet.nb_results", 3) or 3), 1)
        self.lang = cfg.get("plantnet.lang", "zh") or "zh"
        self.simplify = bool(cfg.get("names.simplify_cn", True))
        self.converted: set[str] = set()     # species whose Pl@ntNet name was Traditional Chinese
        self.clip_k = int(cfg.get("botai.clip_photos_per_group", 2) or 2)
        self.baidu_k = max(1, int(cfg.get("baidu.photos_per_group", 2) or 2))
        self.gp = self._gallery_params(engine)
        if model_calibrated is not None:
            self.gp.calibrated = bool(model_calibrated)
        if engine is not None:      # the model's own checklist / bioclip weights (BioCLIP 2: none)
            self.weights = self.gp.weights(self.weights)

        plantnet = getattr(ctx, "plantnet", None)
        self.old_project: str | None = None     # the batch's flora in its last run (set by _Run)
        self.use_plantnet = opts.project != "none" and _usable(plantnet) and bool(_call(plantnet.configured, False))
        # no key this run: answers cached earlier are still used (re-identifying costs nothing)
        self.pn_cache_only = opts.project != "none" and _usable(plantnet) and not self.use_plantnet
        self.use_baidu = opts.wants_baidu and baidu_ready(ctx)
        _call(lambda: ctx.latin.fresh(), what="names of Baidu")
        botai = getattr(ctx, "botai", None)
        self.botclip_mode = opts.botclip_mode
        self.use_botclip = opts.wants_botclip and _usable(botai) and bool(_call(botai.configured, False))

        # checklist: names, Chinese names by species key, keys for the in/out flag
        self.cl_names: list[str] = []
        self.cl_cn: dict[str, str] = {}
        self.cl_keys: set[str] = set()
        if checklist:
            names, cn_of = checklist
            self.cl_names = list(names)
            # GBIF keys of every checklist name (they bridge synonyms across sources). Usually
            # cached when the checklist was imported; otherwise shown on the 识别 row, cancellable.
            got = _call(lambda: self.resolver.prefetch(self.cl_names, job=job, stage=("identify", "核对名录学名（GBIF）")),
                        what="prefetch checklist")
            if job is not None and isinstance(got, dict) and got.get("failed"):
                job.warn(f"GBIF 暂时连不上：名录里有 {got['failed']} 个名字没查到异名关系，"
                         "名录内 / 名录外的标记可能漏掉几个（下次识别会再查）")
            for s in self.cl_names:
                keys = self._keys(s)
                self.cl_keys |= keys
                self.cl_keys.add(self._canonical(s))
                if cn_of.get(s):
                    for k in keys:
                        self.cl_cn.setdefault(k, cn_of[s])

        # BioCLIP label matrices [D, n]
        self.s = float(getattr(engine, "logit_scale", 100.0) or 100.0) if engine is not None else 100.0
        self.E_cl = self.E_arch = None
        self.cl_gal_idx: list[int | None] = []
        self.gal_pos: dict[str, int] = {}
        if gallery is not None:
            self.gal_pos = {s: i for i, s in enumerate(gallery.species)}
        if engine is not None:
            if self.cl_names:
                aliases = self._aliases(self.cl_names)
                self.E_cl, missing = self._label_matrix(self.cl_names, aliases)
                self.E_cl = np.asarray(self.E_cl, dtype=np.float32)
                self.cl_gal_idx = [self._gallery_index(n) for n in self.cl_names]
                log.info("checklist: %d species (%d text-encoded)", len(self.cl_names), len(missing or []))
            if gallery is not None and len(gallery.species):
                self.E_arch, _ = self._label_matrix(list(gallery.species), self._aliases(list(gallery.species)))
                self.E_arch = np.asarray(self.E_arch, dtype=np.float32)

        self.active = [s for s, on in (("plantnet", self.use_plantnet), ("baidu", self.use_baidu), ("checklist", bool(self.cl_names) and engine is not None),
                                       ("bioclip", engine is not None), ("learned", layer is not None and engine is not None),
                                       ("botclip", self.use_botclip)) if on]

        # Pl@ntNet: requests run ahead in a thread pool; answers are kept per photo set
        self._pn_pool: ThreadPoolExecutor | None = None
        self._pn: dict[tuple, Any] = {}
        self._pn_key: dict[str, tuple] = {}         # photo fp -> the request of this run it was sent with
        self.pn_skip: set[tuple] = set()            # not asked: today's quota is kept for less certain groups
        self._bio: dict[tuple, tuple] = {}          # BioCLIP answers worked out before identify() needs them
        self._pn_lock = threading.Lock()
        self.pn_stopped: PbiError | None = None
        self.bot_stopped: PbiError | None = None
        # Baidu: as Pl@ntNet, the requests run ahead
        self._bd_pool: ThreadPoolExecutor | None = None
        self._bd: dict[tuple, Future] = {}          # photo fps -> the request under way
        self.bd_stopped: PbiError | None = None
        self.bd_failures = 0                        # in a row
        self.bd_missed: PbiError | None = None      # why a group got no answer in this run
        self.closed = False                         # the run is over: nothing more is asked in the background
        self.no_wikidata: set[str] = set()          # Chinese names Wikidata could not be asked about
        self._own_names: list[dict[str, set[str]]] | None = None
        self._own_lock = threading.Lock()
        self.on_stop: Callable[[], None] | None = None      # called when one of them is set
        self._lib_fp: dict[str, str] | None = None

    # -- helpers -----------------------------------------------------------------------------------
    def _label_matrix(self, names: list[str], aliases: dict[str, str]):
        """engine.label_matrix, passing the job (only to be cancelled: it counts names, the stage groups)
        when the engine takes one."""
        try:
            return self.engine.label_matrix(names, aliases, job=self.job and _CheckOnly(self.job))
        except TypeError as exc:
            if "job" not in str(exc):
                raise
            return self.engine.label_matrix(names, aliases)

    def _gallery_params(self, engine) -> fusion.GalleryParams:
        models = getattr(self.ctx, "models", None)
        mid = getattr(engine, "model_id", None) if engine is not None else None
        if mid and _usable(models):
            gp = _call(lambda: models.gallery_params(mid), None, "gallery_params")
            if gp is not None:
                return gp
        return fusion.GalleryParams()

    def _keys(self, name: str) -> set[str]:
        return set(_call(lambda: self.resolver.same_species_keys(name), None) or {"n:" + name})

    def _canonical(self, name: str) -> str:
        return _call(lambda: self.resolver.canonical_key(name), None) or "n:" + name

    def _accepted(self, name: str) -> dict:
        acc = _call(lambda: self.resolver.accepted(name), None)
        if not isinstance(acc, dict) or not acc.get("name"):
            acc = {"name": name, "family": "", "genus": name.split()[0] if name else "", "source": ""}
        return acc

    def _aliases(self, names: list[str]) -> dict[str, str]:
        out = {}
        for n in names:
            acc = self._accepted(n)["name"]
            if acc and acc != n:
                out[n] = acc
        return out

    def _lib_index(self, sci: str) -> int | None:
        return _call(lambda: self.library.index_of(sci), None)

    def _gallery_index(self, sci: str) -> int | None:
        """Index into gallery.species (which may be a subset of library.species)."""
        if self.gallery is None:
            return None
        if sci in self.gal_pos:
            return self.gal_pos[sci]
        i = self._lib_index(sci)
        if i is None:
            return None
        species = _call(lambda: self.library.species, []) or []
        return self.gal_pos.get(species[i]) if 0 <= i < len(species) else None

    def _wait(self, fut: Future):
        """Future result, staying responsive to a cancel request."""
        while True:
            if self.job is not None:
                self.job.check()
            try:
                return fut.result(timeout=0.5)
            except FutureTimeout:
                continue

    # -- Pl@ntNet ----------------------------------------------------------------------------------
    def pn_photos(self, paths, fps, prev: dict | None = None) -> tuple[list[str], list[str]]:
        """The photos Pl@ntNet gets, at most 5: those it got before for this group (or was asked about
        in this run) while the group still has them all, else spread evenly over the group. In a blind
        test on 111 groups of 6-30 photos the first 5, 5 spread evenly and the 5 most different sharp
        ones did equally well (41 / 42 / 43 right); spread, leaf backs and fruits shot last are not
        left out."""
        paths, fps, prev = list(paths), list(fps), prev or {}
        here = {f for p, f in zip(paths, fps) if os.path.exists(long_path(p))}
        before = self._pn_sent(prev) if prev.get("plantnet_fps") or (prev.get("status") or {}).get("plantnet") == "done" else []
        with self._pn_lock:
            asked = next((self._pn_key[f] for f in fps if f in self._pn_key), ())
        for sent in (list(before), list(asked)):
            if sent and all(sent) and len(sent) == min(MAX_IMAGES, len(fps)) and set(sent) <= set(fps) \
                    and (set(sent) <= here or self._pn_known(sent)):
                return [paths[fps.index(f)] for f in sent], sent
        got = [(p, f) for p, f in zip(paths, fps) if f in here] or list(zip(paths, fps))
        return grouping.pick_photos([p for p, _ in got], [f for _, f in got], MAX_IMAGES)

    @staticmethod
    def _pn_sent(prev: dict | None) -> list[str]:
        """The photos prev's Pl@ntNet answer was made with ([] when unknown)."""
        prev = prev or {}
        sent = prev.get("plantnet_fps") or [p.get("fp") for p in prev.get("photos") or []][:MAX_IMAGES]     # early test versions
        return list(sent) if sent and all(sent) else []

    def _pn_spoilt(self, prev: dict | None) -> bool:
        """prev's answer was made with a photo that has been taken out since: another plant."""
        out = set((prev or {}).get("taken_out") or ())
        return bool(out and (not self._pn_sent(prev) or out & set(self._pn_sent(prev))))

    def _pn_known(self, fps: list[str]) -> bool:
        """There is an answer for these photos, or the request is under way."""
        got = self._pn.get(tuple(fps))
        if isinstance(got, dict) or (isinstance(got, Future) and
                                     not (got.done() and (got.cancelled() or got.exception() is not None))):
            return True
        return _call(lambda: self.ctx.plantnet.cached(fps, self.opts.project, self.nb_results, self.lang, True), None) is not None

    def prefetch_plantnet(self, items: list[tuple[list[str], list[str]]]) -> None:
        """Queue the Pl@ntNet requests of these photo sets (paths, fps; see pn_photos) in the background."""
        if not self.use_plantnet or not items:
            return
        if self._pn_pool is None:
            workers = int(self.ctx.config.get("plantnet.concurrency", 2) or 2)
            self._pn_pool = ThreadPoolExecutor(max(1, workers), thread_name_prefix="pbi-plantnet")
        with self._pn_lock:
            for paths, fps in items:
                key = tuple(fps)
                if key and key not in self._pn and key not in self.pn_skip:
                    self._pn[key] = self._pn_pool.submit(self._pn_request, paths, fps)
                    self._pn_key.update(dict.fromkeys(key, key))

    def _pn_request(self, paths, fps) -> dict:
        if self.pn_stopped is not None:
            raise self.pn_stopped
        return self.ctx.plantnet.identify(paths, fps, self.opts.project, nb_results=self.nb_results,
                                          lang=self.lang, related_images=True)

    def _stop_plantnet(self, exc: PbiError) -> None:
        if self.pn_stopped is None:
            self.pn_stopped = exc
            log.warning("Pl@ntNet stopped for this run: %s", exc.code)
            if self.on_stop:
                self.on_stop()
        pool = self._pn_pool
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    def _plantnet(self, paths, fps, cached_only: bool) -> tuple[dict | None, str, str]:
        """(answer, status, error message) for one group's pn_photos."""
        key = tuple(fps)
        with self._pn_lock:
            got = self._pn.get(key)
        if isinstance(got, dict):
            return got, "done", ""
        pn = self.ctx.plantnet
        skip = key in self.pn_skip
        if got is None and (cached_only or skip or self.pn_stopped is not None):
            hit = _call(lambda: pn.cached(fps, self.opts.project, self.nb_results, self.lang, True), None)
            if hit is not None:
                return hit, "done", ""
            if cached_only:
                return None, "", ""
            return None, "pending", self.pn_stopped.message if self.pn_stopped else "今日额度不够，先给了把握较小的组"
        try:
            res = self._wait(got) if isinstance(got, Future) else self._pn_request(paths, fps)
        except Cancelled:
            raise
        except CancelledError:
            return None, "pending", (self.pn_stopped.message if self.pn_stopped else "Pl@ntNet 请求已取消")
        except PbiError as exc:
            if exc.code in _STOPPING:
                self._stop_plantnet(exc)
            return None, ("pending" if exc.code in _RETRYABLE else "error"), exc.message
        except Exception as exc:
            log.exception("Pl@ntNet request failed")
            return None, "error", f"Pl@ntNet 出错：{type(exc).__name__}"
        with self._pn_lock:
            self._pn[key] = res
        return res, "done", ""

    def _plantnet_lists(self, res: dict) -> tuple[list[tuple[str, float]], dict, dict]:
        """An answer as (ranking, reference images, common names)."""
        pn = type(self.ctx.plantnet)
        return [(c[0], float(c[1])) for c in pn.candidates(res)[:self.per_source] if c[0]], pn.related(res), pn.common_names(res)

    def _plantnet_before(self, g: dict) -> tuple[dict | None, list, dict]:
        """The Pl@ntNet answer group g already has, whatever flora this run was started with: (cached
        answer or None, [(sci, score)], fields to keep). Without the cached answer the ranking is taken
        back from the group's own candidates."""
        sent = g.get("plantnet_fps") or [p.get("fp") for p in g.get("photos") or []][:5]
        project = g.get("plantnet_project") or self.old_project or self.opts.project
        keep = {k: g[k] for k in ("plantnet_fps", "plantnet_project") if g.get(k)}
        if sent and all(sent) and project != "none":
            res = _call(lambda: self.ctx.plantnet.cached(sent, project, self.nb_results, self.lang, True), None)
            if res is not None:
                return res, [], {"plantnet_fps": sent, "plantnet_project": project}
        cands = g.get("candidates") or []
        pairs = (g.get("sources") or {}).get(fusion.SOURCE_LABELS["plantnet"]) or []
        return None, [(cands[i]["sci"], float(p)) for i, p in pairs if 0 <= i < len(cands)], keep

    # -- Baidu -----------------------------------------------------------------------------------------
    def _baidu_known(self, fp: str) -> bool:
        return _call(lambda: self.ctx.baidu.cached(fp), None) is not None

    def _baidu_before(self, prev: dict | None) -> list[tuple[str, str]]:
        """The photos the group's answer was made with, also when they were deleted since, but not when they
        turned out to be another plant."""
        out = set((prev or {}).get("taken_out") or ())
        return [("", f) for f in ((prev or {}).get("baidu") or {}).get("fps") or () if f not in out and self._baidu_known(f)]

    def baidu_photos(self, paths, fps, prev: dict | None = None) -> list[tuple[str, str]]:
        """The photos Baidu gets, at most baidu_k: those it has seen, then the group's first ones. A group that
        has its answer (prev) keeps to the photos it was made with, or to others it has seen: another call
        would be paid for."""
        pairs = list(zip(paths, fps))
        if prev is not None and (before := self._baidu_before(prev)):
            return before
        seen = [x for x in pairs if self._baidu_known(x[1])]
        rest = [] if prev is not None and seen else [x for x in pairs if x not in seen and os.path.exists(long_path(x[0]))]
        return (seen + rest)[:self.baidu_k]

    @staticmethod
    def _baidu_answered(prev: dict | None) -> dict | None:
        """prev when it has Baidu's answer and is not identified anew ("重新识别"), else None."""
        return prev if prev and (prev.get("status") or {}).get("baidu") == "done" and not prev.get("renew") else None

    def _asks_baidu(self, prev: dict | None) -> bool:
        """A retry of other sources sends no photos of the groups there are."""
        retry = self.opts.retry
        return self.use_baidu and (prev is None or bool(prev.get("renew")) or not retry or "baidu" in retry)

    def prefetch_baidu(self, items: list[tuple[list[str], list[str], dict | None]]) -> None:
        """Queue the requests of these groups (paths, fps, the group as it was) in the background. Also when
        every photo was seen before: the names may have to be looked up."""
        if not self.use_baidu or not items:
            return
        self._bd_pool = self._bd_pool or ThreadPoolExecutor(2, thread_name_prefix="pbi-baidu")
        for paths, fps, prev in items:
            photos = self.baidu_photos(paths, fps, self._baidu_answered(prev)) if self._asks_baidu(prev) else []
            key = frozenset(f for _p, f in photos)      # the order changes when one of them is answered meanwhile
            if key and key not in self._bd:
                self._bd[key] = self._bd_pool.submit(self._baidu_request, photos, prev)

    def _baidu_request(self, photos: list[tuple[str, str]], prev: dict | None = None) -> tuple[list[tuple[str, float]], dict[str, str], dict]:
        """(ranking, {scientific name: Chinese name}, what the group keeps: "fps" and "names"). A name without a
        scientific one stands in the ranking as NO_LATIN + name: the names after it are not better for that.
        A photo that cannot be asked, or is refused, is left out; an error only when there is no answer at all."""
        per_photo, fps, error = [], [], None
        for p, f in photos:
            if self.closed:
                raise CancelledError
            known = self._baidu_known(f)
            if not known and (self.bd_stopped or getattr(error, "code", "") == "NETWORK"):
                error = error or self.bd_stopped
                continue
            try:
                if rows := self.ctx.baidu.photo(p, f):
                    per_photo.append(rows)
                    fps.append(f)
            except PbiError as exc:
                error = exc if error is None or exc.code in _RETRYABLE else error
                self._baidu_failed(exc)
            else:
                if not known:
                    self.bd_failures = 0
        if not fps:
            raise error or PbiError("百度没有接受这组的照片，没有结果")
        # only what can be among the first candidates is looked up
        best = [n.removeprefix(NO_LATIN) for n, _ in average(per_photo, {})[0][:2 * self.per_source]]
        texts = dict.fromkeys(best, "")
        for r in (r for rows in per_photo for r in rows):
            if r["name"] in texts:              # the text does not come with every answer
                texts[r["name"]] = texts[r["name"]] or r.get("text") or ""
        before = {cn: {sci} for cn, sci in (((prev or {}).get("baidu") or {}).get("names") or {}).items()}
        sci_of, unasked = self.ctx.latin.lookup(texts, [*self._names_known(), before])
        self.no_wikidata.update(unasked)
        sci_of = self.ctx.latin.one_name(sci_of)
        ranked, cn_of = average(per_photo, sci_of)
        ranked = ranked[:self.per_source]
        return ranked, cn_of, {"fps": fps, "names": {cn: sci for cn, sci in sci_of.items() if any(n == sci for n, _ in ranked)}}

    def _names_known(self) -> list[dict[str, set[str]]]:
        """Chinese names -> scientific ones that are known here: the user's own, then those looked up before."""
        with self._own_lock:
            if self._own_names is None:
                own = by_chinese_name(_call(lambda: self.ctx.checklists.cn_names(), None, "checklist names") or {})
                for cn, sci in (_call(lambda: self.library.cn_to_sci(), None, "library names") or {}).items():
                    own.setdefault(cn, set()).add(sci)
                seen = _call(lambda: self.resolver.known_names(), None, "known names") or {}
                self._own_names = [own, by_chinese_name(seen)]
            return self._own_names

    def _baidu_failed(self, exc: PbiError) -> None:
        """Stop asking at once when it is pointless, and after a few failures in a row: each costs time, and
        those the server answered cost a call."""
        if exc.code in ("NETWORK", "UPSTREAM"):
            self.bd_failures += 1
        if self.bd_stopped is None and (exc.code in _STOPPING or self.bd_failures >= BAIDU_MAX_FAILURES):
            self.bd_stopped = exc
            log.warning("Baidu stopped for this run: %s (%s)", exc.code, exc.detail)
            if self.on_stop:
                self.on_stop()

    def _baidu(self, paths, fps, prev: dict | None, cached_only: bool) -> tuple[tuple | None, str, str]:
        """(answer of _baidu_request, status, error message); (None, "", "") = there is none, and none was asked for."""
        photos, before = self.baidu_photos(paths, fps, self._baidu_answered(prev)), self._baidu_before(prev)
        if cached_only:
            photos = [x for x in photos if self._baidu_known(x[1])] or before
            if not photos:
                return None, "", ""
        if not photos:
            return None, "error", "照片不在原来的位置，没有发送"
        got = self._bd.get(frozenset(f for _p, f in photos))
        try:
            res = self._wait(got) if got is not None and not got.cancelled() else self._baidu_request(photos, prev)
        except (Cancelled, CancelledError):
            raise
        except PbiError as exc:
            if before:                      # identified anew, but it cannot be asked now
                return self._baidu_request(before, prev), "done", ""
            if exc.code not in _RETRYABLE:
                return None, "error", exc.message
            self.bd_missed = exc
            return None, "pending", exc.message
        except Exception as exc:
            log.exception("Baidu request failed")
            return None, "error", f"百度出错：{type(exc).__name__}"
        return res, "done", ""

    # -- Bot.CLIP ------------------------------------------------------------------------------------
    def _bot_cached(self, fp: str) -> bool:
        return _call(lambda: self.ctx.botai.cached_clip(fp), None) is not None

    def _botclip(self, paths, fps) -> tuple[list | None, dict, str, str]:
        k = max(1, self.clip_k)
        if self.bot_stopped is not None and not all(self._bot_cached(fp) for fp in fps[:k]):
            return None, {}, "pending", self.bot_stopped.message
        try:
            ranked, info = self.ctx.botai.clip_group(list(paths[:k]), list(fps[:k]))
        except Cancelled:
            raise
        except PbiError as exc:
            if exc.code in _STOPPING:
                self.bot_stopped = exc
                if self.on_stop:
                    self.on_stop()
            return None, {}, ("pending" if exc.code in _RETRYABLE else "error"), exc.message
        except Exception as exc:
            log.exception("Bot.CLIP request failed")
            return None, {}, "error", f"Bot.CLIP 出错：{type(exc).__name__}"
        return [(s, float(p)) for s, p in ranked], info or {}, "done", ""

    # -- one group -----------------------------------------------------------------------------------
    def _bioclip(self, fps, emb: np.ndarray | None) -> tuple[dict[str, list[tuple[str, float]]], Any, Any]:
        """({source: ranking}, gallery similarities, gallery photos) from the group's embeddings."""
        if self.engine is None or emb is None or not len(emb):
            return {}, None, None
        key = tuple(fps)
        if key in self._bio:                    # worked out by unsure() a moment ago
            return self._bio.pop(key)
        PER, sources, gal_sims, gal_refs = self.per_source, {}, None, None
        emb = np.asarray(emb, dtype=np.float32)
        x = _unit(emb.mean(0))
        s = self.s
        if self.gallery is not None:
            gal_sims, gal_refs = self.gallery.gallery_sims(emb)
            gal_sims = np.asarray(gal_sims, dtype=np.float32)
        open_top, log_z = self.engine.rank_tol(x[None], k=PER)
        open_top0 = [(n, float(p)) for n, p in open_top[0]]
        if self.gallery is not None and self.E_arch is not None:
            arch_log_p = s * (x @ self.E_arch) - float(np.asarray(log_z).reshape(-1)[0])
            sources["bioclip"] = fusion.open_with_gallery(open_top0, arch_log_p, list(self.gallery.species),
                                                          gal_sims, self.gp.open_s0, self.gp.open_w, k=PER)
        else:
            sources["bioclip"] = open_top0
        if self.E_cl is not None:
            logits = s * (x @ self.E_cl)
            sims = np.array([gal_sims[i] if (gal_sims is not None and i is not None) else -1.0
                             for i in self.cl_gal_idx], dtype=np.float32)
            sources["checklist"] = fusion.top_k(self.cl_names, fusion.boosted_softmax(
                logits, sims, self.gp.checklist_s0, self.gp.checklist_w, self.gp.checklist_temperature), PER)
        if self.layer is not None:
            r = self._learned(x, gal_sims)
            if r:
                sources["learned"] = [(n, float(p)) for n, p in r]
        return sources, gal_sims, gal_refs

    def _learned(self, x: np.ndarray, gal_sims) -> list[tuple[str, float]]:
        """The layer's answer, if the group looks like that species: like its row, the mean of all its photos, or
        like one of them (open_s0: where the gallery boost begins too). A plant photographed twice on one trip
        is often near one photo only (0.90, with 0.75 for the row)."""
        r = self.layer.predict(x, self.s, self.gp.learned_min_sim)
        if r or gal_sims is None:
            return r
        r = self.layer.predict(x, self.s)
        if not r:
            return r
        key = self._canonical(r[0][0])          # the library may have it under two names, the layer has one row
        near = max((float(gal_sims[i]) for n, i in self.gal_pos.items() if self._canonical(n) == key), default=-1.0)
        return r if near >= self.gp.open_s0 else []

    def unsure(self, fps, emb: np.ndarray | None) -> float:
        """How much a group needs Pl@ntNet, from BioCLIP alone: 3 = nothing known, 2 低, 1 中, 0 高 (less
        its share, so that the least certain come first within a level). Blind test, 205 groups: adding
        Pl@ntNet gained nothing on the 41 高 groups (39 right with and without), 3 on the 43 低 ones."""
        got = self._bioclip(fps, emb)
        if not got[0]:
            return 3.0
        self._bio[tuple(fps)] = got
        ranked = fusion.fuse(got[0], self._canonical, self.weights)
        level, _ok = fusion.confidence(ranked[0] if ranked else None, list(got[0]), self.gp)
        share = ranked[0]["score"] / (sum(c["score"] for c in ranked) or 1.0) if ranked else 0.0
        return {"低": 2.0, "中": 1.0}.get(level, 0.0) - 0.99 * share

    def identify(self, paths, fps, emb: np.ndarray | None, *, botclip: bool | None = None,
                 plantnet_cached_only: bool = False, prev: dict | None = None) -> dict:
        """The group fields except id and photos (SPEC 6.2). botclip: force Bot.CLIP on/off for this
        group (default: only in "all" mode); plantnet_cached_only: re-fuse without new Pl@ntNet
        requests, keeping prev's Pl@ntNet status when nothing is cached."""
        prev_status = (prev or {}).get("status") or {}
        prev_errors = (prev or {}).get("errors") or {}
        sources: dict[str, list[tuple[str, float]]] = {}
        status = {"plantnet": "off", "bioclip": "off", "botclip": "off"}
        errors = {"plantnet": "", "botclip": ""}
        extra: dict[str, Any] = {}
        gal_sims = gal_refs = None

        if self.engine is not None:
            bio, gal_sims, gal_refs = self._bioclip(fps, emb)
            sources.update(bio)
            status["bioclip"] = "done" if bio else "error"

        pn_related: dict[str, list[str]] = {}
        pn_common: dict[str, list[str]] = {}
        spoilt = prev_status.get("plantnet") == "done" and self._pn_spoilt(prev)
        # a run without Pl@ntNet (for new photos, say) takes nothing from the groups there are, unless they are
        # identified anew ("重新识别")
        keep_pn = self.opts.project == "none" and not (prev or {}).get("renew")
        if prev_status.get("plantnet") == "done" and not spoilt and (plantnet_cached_only or self.pn_cache_only or keep_pn):
            # only re-fused, or no key to ask again: the answer the group has stays
            res, before, extra = self._plantnet_before(prev)
            status["plantnet"] = "done"
            if res is not None:
                sources["plantnet"], pn_related, pn_common = self._plantnet_lists(res)
            else:
                sources["plantnet"] = before
                names_of = {c.get("sci"): c for c in prev.get("candidates") or []}
                pn_related = {n: names_of[n]["related"] for n, _ in before if names_of[n].get("related")}
                pn_common = {n: [names_of[n]["cn"]] for n, _ in before if names_of[n].get("cn_source") == "plantnet"}
        elif self.use_plantnet or self.pn_cache_only:
            pn_paths, sent = self.pn_photos(paths, fps, prev)
            res, st, err = self._plantnet(pn_paths, sent, plantnet_cached_only or not self.use_plantnet)
            if st == "error" and not all(os.path.exists(long_path(p)) for p in pn_paths):
                # a photo was removed after the request was queued: ask with those still there
                pn_paths, sent = self.pn_photos(paths, fps, prev)
                res, st, err = self._plantnet(pn_paths, sent, not self.use_plantnet)
            if res is None and prev_status.get("plantnet") == "done" and not spoilt:
                # photos deleted since then: the answer for the photos that were sent is still good
                sent = self._pn_sent(prev)
                if sent:
                    res = _call(lambda: self.ctx.plantnet.cached(sent, self.opts.project, self.nb_results,
                                                                 self.lang, True), None)
                    if res is not None:
                        st, err = "done", ""
            if res is not None:
                extra.update(plantnet_fps=sent, plantnet_project=self.opts.project)
            if res is None and not st:  # only cached answers were allowed and there is none
                was = prev_status.get("plantnet")
                if was in ("pending", "error", "off"):
                    st, err = was, prev_errors.get("plantnet", "")
                elif was == "done" or (was is None and self.use_plantnet):
                    st, err = "pending", ""
                else:                   # a new group without a key: Pl@ntNet is not used
                    st, err = "off", ""
            status["plantnet"], errors["plantnet"] = st, err
            if res is not None:
                sources["plantnet"], pn_related, pn_common = self._plantnet_lists(res)
        elif (self.opts.project != "none" or keep_pn) and (spoilt or prev_status.get("plantnet") in ("pending", "error")):
            # wanted but not possible this run (no key, or a run for new photos without it): still to be asked
            status["plantnet"] = "pending" if spoilt else prev_status["plantnet"]
            errors["plantnet"] = "" if spoilt else prev_errors.get("plantnet", "")

        # Baidu: the group's fields only mention it when it was asked or is to be asked
        bd_cn: dict[str, str] = {}
        bd_was, renew = prev_status.get("baidu"), bool((prev or {}).get("renew"))
        asks = self._asks_baidu(prev)
        if asks or (bd_was == "done" and (self.opts.wants_baidu or not renew)):
            # switched off, or no key any more: an answer the group has stays until it is identified anew
            res, st, err = self._baidu(paths, fps, prev, plantnet_cached_only or not asks)
            if res is not None:
                sources["baidu"], bd_cn, extra["baidu"] = res[0], res[1], dict(res[2])
            elif not st and bd_was and (self.use_baidu or (self.opts.wants_baidu and not renew)):
                # only known answers were allowed and there is none
                st, err = "error" if bd_was == "error" else "pending", prev_errors.get("baidu", "")
            if st:
                status["baidu"], errors["baidu"] = st, err
        elif bd_was in ("pending", "error") and self.opts.wants_baidu and not renew:
            status["baidu"], errors["baidu"] = bd_was, prev_errors.get("baidu", "")

        named = any(not n.startswith(NO_LATIN) for n, _ in sources.get("baidu", ()))

        bot_info: dict = {}
        want_bot = (self.botclip_mode == "all") if botclip is None else bool(botclip)
        # Asked before: the answers of those photos are used again (another photo may be the first one
        # now, after a deletion). That costs no quota and needs no key. Only "重新识别" with Bot.CLIP
        # switched off drops them.
        keep = botclip is None and prev_status.get("botclip") == "done" \
            and (self.botclip_mode != "off" or not self.opts.refresh)
        asked = [(p, f) for p, f in zip(paths, fps) if self._bot_cached(f)] if keep else []
        if asked or (self.use_botclip and want_bot):
            got = ([p for p, _ in asked], [f for _, f in asked]) if asked else (paths, fps)
            ranked, bot_info, status["botclip"], errors["botclip"] = self._botclip(*got)
            if ranked is not None:
                sources["botclip"] = ranked
        elif self.use_botclip and botclip is None and self.botclip_mode in BOTCLIP_LATER:
            status["botclip"] = ""    # decided after fusion: only 中 / 低 groups are sent
        elif self.botclip_mode == "off" and status["plantnet"] == "done" and prev_status.get("plantnet") in ("pending", "error"):
            status["botclip"] = "skipped"       # it waited only because Pl@ntNet was missing
        elif self.botclip_mode == "fallback" and named and prev_status.get("botclip") in ("pending", "error"):
            status["botclip"] = "skipped"       # Baidu stands in
        elif prev_status.get("botclip") in ("pending", "error") and self.opts.wants_botclip:
            status["botclip"], errors["botclip"] = prev_status["botclip"], prev_errors.get("botclip", "")

        names = {n for lst in sources.values() for n, _ in lst if not n.startswith(NO_LATIN)}
        _call(lambda: self.resolver.prefetch(names), what="prefetch")
        everything = fusion.fuse(sources, lambda n: n if n.startswith(NO_LATIN) else self._canonical(n), self.weights)
        ranked = [c for c in everything if not c["names"][0].startswith(NO_LATIN)]      # photos cannot be filed under the others
        active = [s for s in SOURCE_ORDER if s in sources]
        level, rule_ok = fusion.confidence(ranked[0] if ranked else None, active, self.gp)
        model_cal = self.gp.calibrated if "bioclip" in sources else True
        calibrated = fusion.group_calibrated(rule_ok, model_cal, active)
        if status["botclip"] == "":
            wanted = _bot_wanted(self.botclip_mode, level, status["plantnet"] == "done" or named)
            status["botclip"] = "pending" if wanted else "skipped"

        total = sum(c["score"] for c in everything) or 1.0
        cands = [self._candidate(c, total, active, pn_related, pn_common, bot_info, bd_cn, gal_sims, gal_refs)
                 for c in ranked]
        cand_of = {self._canonical(n): i for i, c in enumerate(ranked) for n in c["names"]}
        raw = {fusion.SOURCE_LABELS[s]: [[cand_of[self._canonical(n)], round(p, 3)] for n, p in sources[s] if not n.startswith(NO_LATIN)]
               for s in active}
        no_latin = [[n.removeprefix(NO_LATIN), round(p, 3)] for n, p in sources.get("baidu", ()) if n.startswith(NO_LATIN)]
        if no_latin:
            extra["baidu"]["no_latin"] = no_latin       # shown on the review page
        return {"confidence": level, "calibrated": calibrated, "status": status, "errors": errors,
                "plantnet_error": errors["plantnet"], "candidates": cands, "sources": raw, **extra}

    def _candidate(self, c, total, active, pn_related, pn_common, bot_info, bd_cn, gal_sims, gal_refs) -> dict:
        in_lib = [n for n in c["names"] if self._lib_index(n) is not None]
        sci = in_lib[0] if in_lib else c["names"][0]
        acc = self._accepted(sci)
        cn, cn_source = self._chinese_name(sci, c["names"], pn_common, bot_info, bd_cn)
        family = acc.get("family") or ""
        gi = self._gallery_index(sci)
        gallery_ref, gallery_sim = "", None
        if gi is not None and gal_sims is not None:
            gallery_sim = round(float(gal_sims[gi]), 3)
            if gal_sims[gi] > 0 and gal_refs is not None:
                gallery_ref = self._gallery_thumb(str(gal_refs[gi]))
        if self.cl_names:
            keys = set().union(*(self._keys(n) for n in c["names"]))
            in_checklist = bool(keys & self.cl_keys) or any(self._canonical(n) in self.cl_keys for n in c["names"])
        else:
            in_checklist = None
        cand = {
            "sci": sci, "aliases": [n for n in c["names"] if n != sci], "cn": cn, "cn_source": cn_source,
            "family": family,
            "family_cn": (_call(lambda: self.resolver.chinese_family(family), "") or "") if family else "",
            "accepted": acc["name"] if acc["name"] != sci else "",
            "share": round(c["score"] / total, 3),
            "evidence": {fusion.SOURCE_LABELS[s]: {"p": round(c["probs"][s], 3), "rank": c["ranks"][s]}
                         for s in active if s in c["probs"]},
            "in_checklist": in_checklist,
            "gallery_ref": gallery_ref, "gallery_sim": gallery_sim,
            "related": next((pn_related[n] for n in c["names"] if pn_related.get(n)), []),
        }
        cand.update(self.targets(sci, cn))
        return cand

    def targets(self, sci: str, cn: str) -> dict:
        """target / target_exists (species folder next to the photos) and the archive suggestion."""
        target, exists = _call(lambda: mover.source_species_folder(self.folder, sci, cn, self.resolver, self.pattern),
                               (os.path.join(self.folder, mover.safe_folder_name(sci)), False), "species folder")
        arch = _call(lambda: self.library.target_folder(sci, cn), ("", False, ""), "archive target")
        if not isinstance(arch, (tuple, list)) or len(arch) != 3:
            arch = ("", False, "")
        return {"target": target, "target_exists": bool(exists), "archive_target": arch[0] or "",
                "target_note": arch[2] or ""}

    def _chinese_name(self, sci, names, pn_common, bot_info, bd_cn=None) -> tuple[str, str]:
        """checklist > library > Pl@ntNet common names (with Chinese characters; a Taiwan name only when Baidu
        has none) > Baidu > Bot.CLIP > "". The user's own names are taken as they are; remote ones are tidied (names.zh)."""
        if self.cl_cn:
            for k in self._keys(sci):
                if self.cl_cn.get(k):
                    return self.cl_cn[k], "checklist"
        cn = _call(lambda: self.library.cn_name(sci), "") or ""
        if cn:
            return cn, "library"
        common = [x for n in names for x in pn_common.get(n, []) or []]
        cn = best_cn(common, simplify=self.simplify)
        converted = bool(cn) and cn not in [clean_cn(x, simplify=False) for x in common]
        baidu = best_cn([(bd_cn or {}).get(n) for n in names], simplify=self.simplify)
        if baidu and (converted or not cn):
            return baidu, "baidu"
        if cn:
            if converted:
                self.converted.add(sci)      # a Taiwan name: a mainland one is preferred if there is any
            return cn, "plantnet"
        cn = best_cn([(bot_info.get(n) or {}).get("zh_name") for n in names], simplify=self.simplify)
        return (cn, "botclip") if cn else ("", "")

    def _gallery_thumb(self, path: str) -> str:
        if not path:
            return ""
        if self._lib_fp is None:
            photos = _call(lambda: self.library.photos, []) or []
            self._lib_fp = {p.get("path"): p.get("fp") for p in photos if isinstance(p, dict) and p.get("fp")}
        fp = self._lib_fp.get(path)
        try:
            if fp is None:
                if not os.path.exists(long_path(path)) or is_cloud_only(path):
                    return ""
                fp = self._lib_fp[path] = imaging.fingerprint(path)
            if (self.thumbs_dir / imaging.thumb_name(fp)).exists():
                return "thumbs/" + imaging.thumb_name(fp)
            if not os.path.exists(long_path(path)) or is_cloud_only(path):
                return ""
            return imaging.make_thumb(path, self.thumbs_dir, fp)
        except Exception as exc:
            log.info("gallery thumbnail failed for %s: %s", path, exc)
            return ""

    def close(self) -> None:
        self.closed = True
        for pool in (self._pn_pool, self._bd_pool):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)


# -- one run of a batch --------------------------------------------------------------------------------
class _Run:
    def __init__(self, runner: "BatchRunner", batch_id: str, folder: str, opts: BatchOptions, job):
        self.ctx = ctx = runner.ctx
        self.cfg, self.store, self.job, self.opts, self.given = ctx.config, ctx.batches, job, opts.used(), opts
        self.instead = "按颜色和拍摄时间分组" if self.opts.only_groups else "只用其他来源"         # without BioCLIP
        self.batch_id = batch_id
        self.bdir = self.store.dir(batch_id)
        self.thumbs = self.bdir / "thumbs"
        self.old: dict = {}
        if (self.bdir / "results.json").is_file():
            self.old = self.store.load_results(batch_id)
        self.folder = self.old.get("folder") or folder  # keep the stored spelling
        self.groups: list[dict] = list(self.old.get("groups") or [])
        self.touched: set[int] = set()
        self.added = self.refreshed = 0
        self.emb_of: dict[int, tuple[list[str], np.ndarray | None]] = {}   # group -> (fps, embeddings)
        self.engine = None
        self.model_id: str | None = None        # the model this run used (the engine may be released)
        self.ident: Identifier | None = None
        old_settings = self.old.get("settings") or {}
        self.similarity = (old_settings.get("grouping") or {}).get("similarity")
        self.checklist_name = None
        self.checklist_id, self.layer_id = opts.checklist_id, opts.layer_id     # None once they are gone
        self.layer_used = None
        self.refresh_left: set[int] = set()     # groups a refresh still has to recompute
        self.dirty = False
        self.idle = False   # True when this run found nothing to (re)compute (the LLM may still review)
        self.reviewed = False       # the LLM looked at groups in this run
        self.pn_ok = False          # Pl@ntNet can be asked in this run
        self.bd_ok = False          # Baidu can be asked in this run
        self.new: list[dict] = []   # photos of this run that were in no group
        self.bot_left = 0           # groups the stand-in left to Pl@ntNet or Baidu
        self.bot_held = 0           # groups Bot.CLIP did not get because BioCLIP is unavailable
        self.held_ids: set[int] = set()     # groups hold() has told the user about
        self.llm_ok = False         # the LLM review is on and can be asked
        self.claimed: list[str] = []        # new photos that are in no saved group yet (mover.claim)
        self.llm_kept: set[int] = set()     # re-identified groups that keep the LLM's answer
        self.left_out = False       # new photos were left to a run that only groups
        self.hold_bioclip = False   # BioCLIP wanted but not available: keep groups that have its answer

    # -- photo helpers -------------------------------------------------------------------------------
    def _current(self, path: str) -> str:
        return mover.current_path(self.bdir, path)

    def _photos(self, g: dict) -> list[dict]:
        """The photos that are in the group now (the review page works during a run)."""
        return members(g, read_decisions(self.bdir).get(str(g["id"])))

    def _prev(self, g: dict) -> dict:
        """The group as it was identified, with the fingerprints of photos that turned out to be another plant."""
        decisions = read_decisions(self.bdir)
        out = taken_out(g, decisions.get(str(g["id"])), set())
        out = out and out - deleted_fps(self.groups, decisions)
        return {**g, **({"taken_out": sorted(out)} if out else {}), "renew": g["id"] in self.refresh_left}

    @staticmethod
    def _renewed(prev: dict, res: dict, fps: list[str]) -> dict:
        """The group with its new answers (prev: _prev), and which photos they were made with."""
        g = {**prev, **res}
        out = set(g.pop("taken_out", ()))
        g.pop("renew", None)
        if "baidu" not in res:
            g.pop("baidu", None)
        if "plantnet_fps" not in res and out & set(g.get("plantnet_fps") or ()):
            g.pop("plantnet_fps")           # that answer is gone
            g.pop("plantnet_project", None)
        g.pop("used", None)
        if fps != [p.get("fp") for p in g.get("photos") or []]:     # photos taken out, put in or deleted since
            g["used"] = list(fps)
        return g

    def _waiting(self, source: str) -> int:
        """Groups that still wait for this source (not those that are finished)."""
        done = moved_group_ids(self.bdir)
        return sum((g.get("status") or {}).get(source) == "pending" and str(g["id"]) not in done for g in self.groups)

    def _fp(self, photo: dict) -> str | None:
        if photo.get("fp"):
            return photo["fp"]
        path = self._current(photo["path"])
        try:
            if os.path.exists(long_path(path)) and not is_cloud_only(path):
                photo["fp"] = imaging.fingerprint(path)
                return photo["fp"]
        except OSError:
            pass
        return None

    # -- stages --------------------------------------------------------------------------------------
    def scan(self) -> list[dict]:
        job = self.job
        try:
            photos = imaging.list_photos(self.folder, self.cfg.get("photo_exts") or imaging.PHOTO_EXTS)
        except OSError as exc:
            raise BadInput(f"无法读取文件夹：{self.folder}", detail=str(exc)) from None
        _call(lambda: mover.restore_deleted(self.bdir), False, "restored photos")
        # deleted photos do not count: another photo may use such a name now, and a copy (or the photo
        # itself under another name) that is in the folder is wanted there. Those set aside do count.
        listed = known_photos(self.groups, read_decisions(self.bdir))
        known_paths = {_norm(p["path"]) for p in listed}
        known_fps = {p["fp"] for p in listed if p.get("fp")}
        job.stage("scan", "扫描照片", total=len(photos))
        new, cloud, unreadable = [], 0, 0
        for path in photos:
            job.check()
            job.progress(inc=1)
            if _norm(path) in known_paths:
                continue
            if is_cloud_only(path):
                cloud += 1
                continue
            try:
                fp = imaging.fingerprint(path)
                if fp in known_fps:
                    continue
                meta = imaging.photo_meta(path)
            except OSError as exc:
                log.warning("cannot read %s: %s", path, exc)
                unreadable += 1
                continue
            known_fps.add(fp)
            new.append({"path": path, "fp": fp, "time": meta["time"], "gps": meta.get("gps"),
                        "timed": meta.get("time_source") != "mtime"})
        with batch_lock(self.bdir):         # one may have come back to its group meanwhile
            known_paths = {_norm(p["path"]) for p in known_photos(self.groups, read_decisions(self.bdir))}
            new = [p for p in new if _norm(p["path"]) not in known_paths]
            self.claimed = [p["path"] for p in new]
            mover.claim(self.bdir, self.claimed)
        if cloud:
            job.warn(f"{cloud} 张照片只在云端（OneDrive 占位文件），已跳过；在资源管理器里设为“始终保留在此设备上”后再继续")
        if unreadable:
            job.warn(f"{unreadable} 张照片无法读取，已跳过")
        same = _call(lambda: mover.reused_names(self.bdir), []) or []
        if same:
            job.warn(_reused_text(same))
        if not photos:
            job.warn("文件夹里没有照片（只处理文件夹根目录下的照片）")
        return new

    def scan_aside(self) -> list[dict]:
        """The chosen photos that are set aside, as new ones: they become groups of their own."""
        job, want = self.job, {_norm(p) for p in self.opts.aside or []}
        _call(lambda: mover.restore_deleted(self.bdir), False, "restored photos")
        photos = [p for p in aside_photos(self.groups, read_decisions(self.bdir)) if _norm(p["path"]) in want]
        job.stage("scan", "读取未分组的照片", total=len(photos))
        new, skipped = [], 0
        for p in photos:
            job.check()
            job.progress(inc=1)
            path = p["path"]
            try:
                if not os.path.exists(long_path(path)) or is_cloud_only(path):
                    raise OSError("not on this disk")
                meta = imaging.photo_meta(path)
                new.append({"path": path, "fp": imaging.fingerprint(path), "time": meta["time"], "gps": meta.get("gps"),
                            "timed": meta.get("time_source") != "mtime"})
            except OSError as exc:
                log.info("cannot read %s: %s", path, exc)
                skipped += 1
        if skipped:
            job.warn(f"{skipped} 张照片读不到（不在原位置，或只在云端），已跳过")
        with batch_lock(self.bdir):         # from here on they cannot be put into a group or deleted
            still = {_norm(p["path"]) for p in aside_photos(self.groups, read_decisions(self.bdir))}
            new = [p for p in new if _norm(p["path"]) in still]
            self.claimed = [p["path"] for p in new]
            mover.claim(self.bdir, self.claimed)
        if len(want) > len(new) + skipped:
            job.warn(f"{len(want) - len(new) - skipped} 张照片已经不在“未分组”里，没有重新识别")
        return new

    def redo_groups(self, plantnet_ok: bool = True) -> list[dict]:
        """Existing groups to recompute: refresh -> every unmoved group whose photos are still there;
        changed -> those whose photos were changed by hand since; retry plantnet / baidu -> groups whose answer
        of that source is pending (or failed). Bot.CLIP
        retries happen in the botclip stage. A refresh that was cancelled goes on with the groups it
        had not reached (refresh_left)."""
        moved, decisions = moved_group_ids(self.bdir), read_decisions(self.bdir)
        left = set(self.old.get("refresh_left") or [])
        deleted = deleted_fps(self.groups, decisions) if self.opts.changed else set()
        if self.opts.aside is not None or self.opts.only_groups:     # a cancelled refresh goes on when the batch is continued, not here
            self.refresh_left, left = left, set()
        retry = [s for s, ok in (("plantnet", plantnet_ok), ("baidu", self.bd_ok)) if ok and s in self.opts.retry]
        out = []
        for g in self.groups:
            if str(g["id"]) in moved:
                continue
            status = g.get("status") or {}
            want = self.opts.refresh or g["id"] in left or any(status.get(s) in ("pending", "error") for s in retry) \
                or (self.opts.changed and g.get("confidence") != "" and photos_changed(g, decisions.get(str(g["id"])), deleted))
            if not want:
                continue
            if any(os.path.exists(long_path(self._current(p["path"]))) for p in self._photos(g)):
                out.append(g)
                if self.opts.refresh or g["id"] in left:
                    self.refresh_left.add(g["id"])
        return out

    def _embed(self, paths: list[str], fps: list[str]) -> tuple[np.ndarray, np.ndarray]:
        emb, ok = self.engine.embed(paths, fps, self.job)
        return np.asarray(emb, dtype=np.float32), np.asarray(ok, dtype=bool)

    def embed(self, new: list[dict], redo: list[dict]) -> np.ndarray | None:
        """Embeddings of the new photos (rows aligned with `new`; failed photos are dropped from
        `new` in place); redo groups' embeddings go to self.emb_of."""
        if self.engine is None:
            return None
        redo_photos = [(g["id"], p) for g in redo for p in self._photos(g)]
        redo_paths = [self._current(p["path"]) for _, p in redo_photos]
        redo_fps = [self._fp(p) for _, p in redo_photos]
        keep = [i for i, f in enumerate(redo_fps) if f]
        paths = [p["path"] for p in new] + [redo_paths[i] for i in keep]
        fps = [p["fp"] for p in new] + [redo_fps[i] for i in keep]
        job = self.job
        job.stage("embed", "计算图像特征", total=len(paths))
        if not paths:
            return np.zeros((0, int(getattr(self.engine, "dim", 0) or 0)), dtype=np.float32)
        try:
            emb, ok = self._embed(paths, fps)
        except Cancelled:
            raise
        except PbiError as exc:
            if exc.code == "CANCELLED":
                raise
            job.warn(f"BioCLIP 计算特征失败（{exc.message}），本次改为{self.instead}")
            self.engine = None
            return None
        job.progress(len(paths))
        n_new = len(new)
        failed = [new[i]["path"] for i in range(n_new) if not ok[i]]
        if failed:
            job.warn(f"{len(failed)} 张照片无法计算图像特征，已跳过：" + "、".join(os.path.basename(p) for p in failed[:5])
                     + ("…" if len(failed) > 5 else ""))
        new_emb = emb[:n_new][ok[:n_new]]
        new[:] = [p for i, p in enumerate(new) if ok[i]]
        rows: dict[int, list[np.ndarray]] = {}
        asked: dict[int, list[str]] = {}
        for j, i in enumerate(keep):
            asked.setdefault(redo_photos[i][0], []).append(redo_fps[i])
            if ok[n_new + j]:
                rows.setdefault(redo_photos[i][0], []).append(emb[n_new + j])
        for g in redo:
            r = rows.get(g["id"])
            self.emb_of[g["id"]] = (asked.get(g["id"], []), np.stack(r) if r else None)
        return new_emb

    def group(self, new: list[dict], emb: np.ndarray | None) -> list[list[int]]:
        job = self.job
        job.stage("group", "分组", total=1)
        if not new:
            job.progress(1)
            return []
        times, opts = [p["time"] for p in new], self.opts
        if opts.aside is not None and opts.aside_one:       # the user says they show one plant
            job.progress(1)
            return [sorted(range(len(new)), key=lambda i: (times[i], new[i]["path"]))]
        if emb is not None and len(emb) == len(new):
            self.similarity, vecs, rule = "bioclip", emb, grouping.RULES.get(self.model_id)
        else:
            self.similarity, rule = "color", grouping.RULES["color"]
            vecs = grouping.color_vectors([p["path"] for p in new])
        if rule is not None:
            groups = grouping.group_plants(times, vecs, rule, opts.level, opts.gap_s, opts.max_n,
                                           timed=[p["timed"] for p in new])
        else:                       # a BioCLIP model whose similarities have not been calibrated
            gap, min_sim, most = grouping.OLD_RULE
            groups = grouping.group_photos(times, grouping.cosine(vecs), min(gap, opts.gap_s), min_sim, min(most, opts.max_n))
        job.progress(1, message=f"{len(new)} 张新照片分成 {len(groups)} 组")
        return groups

    def prepare(self) -> Identifier:
        ctx, opts, job = self.ctx, self.opts, self.job
        engine = self.engine
        checklist = None
        if opts.checklist_id:
            store = getattr(ctx, "checklists", None)
            try:
                checklist = store.load(opts.checklist_id)
                info = _call(lambda: store.get(opts.checklist_id), {}) or {}
                self.checklist_name = info.get("name") or opts.checklist_id
            except Cancelled:
                raise
            except Exception as exc:
                job.warn(f"名录 {opts.checklist_id} 无法读取（{getattr(exc, 'message', exc)}），本次不用名录")
                checklist = None
                if isinstance(exc, NotFound):
                    self.checklist_id = None
        gallery = None
        lib = getattr(ctx, "library", None)
        if engine is not None and _usable(lib):
            gallery = _call(lambda: lib.gallery(engine.model_id, engine.emb_cache()), None, "library gallery")
        layer = None
        if opts.layer_id:
            if engine is None:
                if not self.idle:
                    job.warn("学习层需要本地 BioCLIP，本次未使用")
            else:
                try:
                    layer = ctx.layers.load(opts.layer_id)
                except NotFound:
                    self.layer_id = None
                    job.warn(f"学习层 {opts.layer_id} 已不存在，本次不用学习层")
                if layer is not None and layer.model_id != engine.model_id:
                    made, now = (_call(lambda: ctx.models.name(m), m) for m in (layer.model_id, engine.model_id))
                    raise PbiError(f"学习层“{layer.name}”是为 {made} 生成的，当前模型是 {now}，两者不能一起用", code="MODEL_MISMATCH")
                self.layer_used = opts.layer_id if layer is not None else None
        try:
            ident = Identifier(ctx, self.folder, opts, engine, checklist, gallery, layer, self.thumbs, job=job)
        except PbiError as exc:
            if engine is None or exc.code in ("CANCELLED", "MODEL_MISMATCH"):
                raise
            # the worker failed while encoding the checklist / library names: carry on without it
            job.warn(f"BioCLIP 出错（{exc.message}），本次只用其他来源")
            self.engine, self.layer_used = None, None
            ident = Identifier(ctx, self.folder, opts, None, checklist, None, None, self.thumbs, job=job)
        ident.old_project = (self.old.get("settings") or {}).get("project")
        if opts.project != "none" and not ident.use_plantnet:
            job.warn("还没有设置 Pl@ntNet API Key，本次不用 Pl@ntNet")
        ident.on_stop = self._note_quota
        if opts.wants_botclip and opts.botclip_mode != "fallback" and not ident.use_botclip:
            job.warn("还没有设置 BotAI API Key，本次不用 Bot.CLIP")     # as the default stand-in it is not missed
        llm = getattr(ctx, "llm", None)
        if opts.llm_mode != "off":
            ok, reason = llm.state() if _usable(llm) else (False, "LLM 组件不可用")
            self.llm_ok = ok
            if not ok:
                job.warn(f"LLM 复核不可用（{reason}），需要复核的组会标记待补跑")
        return ident

    def _note_quota(self, done: bool = False) -> None:
        """In sight while the run goes on: which quota is used up, what is used instead, when to ask again.
        Afterwards (done): how many groups wait, and what they were identified with."""
        ident, note = self.ident, getattr(self.job, "note", None)
        if ident is None or note is None:
            return
        pn_out = getattr(ident.pn_stopped, "code", "") == "PLANTNET_QUOTA"
        bd_out = getattr(ident.bd_stopped, "code", "") == "BAIDU_QUOTA"
        moved = moved_group_ids(self.bdir) if done else ()
        asked = ("plantnet", "baidu", "botclip") if ident.use_baidu else ("plantnet", "botclip")
        wait_ = [(st, bool(g.get("candidates"))) for g in self.groups if (st := g.get("status") or {}) and str(g["id"]) not in moved
                 and any(st.get(s) == "pending" for s in asked)] if done else []
        if done and not any(st.get("baidu") == "pending" for st, _ in wait_):
            bd_out = False                      # the groups made do with the photos that were answered
        bot_code = getattr(ident.bot_stopped, "code", "")
        bot_out = bot_code == "BOTAI_DAILY_LIMIT"
        short = bool(ident.pn_skip) and not pn_out
        used_up = "、".join(n for n, on in (("Pl@ntNet", pn_out), ("Bot.CLIP", bot_out)) if on)
        head = "，".join(x for x in ("Pl@ntNet 今日额度不够全部组使用" if short else "", f"{used_up} 今日额度已用完" if used_up else "",
                                "百度的识别次数已用完" if bd_out else "",        # these servers do not say until when
                                "Bot.CLIP 已达上限" if bot_code == "BOTAI_LIMIT" else "") if x)
        when = f"{self.ctx.quota.plantnet_reset().strip()} 额度恢复后" if pn_out or short else "明天额度恢复后" if bot_out \
            else "在百度控制台开通付费后" if bd_out else "额度恢复后"
        text = ""
        if head and done:
            have = [st for st, named in wait_ if named]
            by = "、".join(n for s, n in SOURCE_ZH.items() if any(st.get(s) == "done" for st in have))
            parts = [f"{len(have)} 组先用 {by} 识别，可以先审核" if by else "",
                     f"{len(wait_) - len(have)} 组暂时没有结果" if len(have) < len(wait_) or not by else ""]
            if wait_:
                text = f"{head}。{'；'.join(p for p in parts if p)}；{when}点“补跑”。"
                if len(have) == len(wait_) and all(st.get("bioclip") == st.get("baidu") == "done" and st.get("plantnet") == "pending"
                                                   and st.get("botclip") != "pending" for st in have):
                    text += "这些组已有 BioCLIP 和百度的结果，盲测里补上 Pl@ntNet 后准确率几乎不变，不补跑也可以。"
                if bd_out:
                    text += "不想付费的话，在批次页点“不再等百度”。"
        elif head:
            bot_on = ident.use_botclip and ident.bot_stopped is None and _call(lambda: self.ctx.quota.botclip_remaining(), None) != 0
            rest = "、".join(SOURCE_ZH[s] for s, on in (("plantnet", ident.use_plantnet and ident.pn_stopped is None and not short),
                                                       ("baidu", ident.use_baidu and ident.bd_stopped is None),
                                                       ("bioclip", self.engine is not None), ("botclip", bot_on), ("llm", self.llm_ok)) if on)
            text = head + (f"，继续用 {rest} 识别，不用等待" if rest else "，没有其他可用的来源") + f"；缺的结果 {when}可以补跑。"
        note(text)

    def _photo_entries(self, photos: list[dict]) -> list[dict]:
        out = []
        for p in photos:
            try:
                thumb = imaging.make_thumb(p["path"], self.thumbs, p["fp"])
            except Exception as exc:
                log.warning("thumbnail failed for %s: %s", p["path"], exc)
                thumb = ""
            out.append({"path": p["path"], "fp": p["fp"], "thumb": thumb, "time": _fmt_time(p["time"]),
                        "gps": list(p["gps"]) if p.get("gps") else None})
        return out

    def identify(self, new: list[dict], new_groups: list[list[int]], new_emb: np.ndarray | None,
                 redo: list[dict]) -> None:
        job, ident = self.job, self.ident
        next_id = max((g["id"] for g in self.groups), default=0) + 1
        todo: list[tuple] = []   # (kind, gid, payload)
        for g in redo:
            todo.append(("redo", g["id"], g))
        for n, members in enumerate(new_groups):
            todo.append(("new", next_id + n, members))

        def paths_fps(item) -> tuple[list[str], list[str]]:
            kind, _gid, payload = item
            if kind == "new":
                return [new[i]["path"] for i in payload], [new[i]["fp"] for i in payload]
            photos = [p for p in self._photos(payload) if self._fp(p)]
            return [self._current(p["path"]) for p in photos], [p["fp"] for p in photos]

        asks = [ident.pn_photos(*paths_fps(it), it[2] if it[0] == "redo" else None) for it in todo]
        left, need = self._plantnet_need(asks)
        if left is not None and 0 < left < len(need) and self.engine is not None:
            embs = [(new_emb[it[2]] if new_emb is not None else None) if it[0] == "new" else self._group_emb(it[2]) for it in todo]
            unsure = [ident.unsure(paths_fps(it)[1], e) for it, e in zip(todo, embs)]
            # not enough for every group: the ones BioCLIP is least sure of get them
            need.sort(key=lambda i: -unsure[i])
            ident.pn_skip = {tuple(asks[i][1]) for i in need[left:]}
            job.warn(f"Pl@ntNet 今日只剩 {left} 次，不够 {len(need)} 组用：优先查 BioCLIP 把握较低的 {left} 组")
            self._note_quota()
        ident.prefetch_plantnet(asks)
        ident.prefetch_baidu([(*paths_fps(it), self._prev(it[2]) if it[0] == "redo" else None) for it in todo])
        job.stage("identify", "整理照片" if self.opts.only_groups else "识别", total=len(todo))
        index = {g["id"]: i for i, g in enumerate(self.groups)}
        for n, item in enumerate(todo):
            job.check()
            kind, gid, payload = item
            if kind == "redo" and self._moved_now(gid):   # confirmed on the review page meanwhile
                job.progress(inc=1, message=self._describe(payload))
                continue
            paths, fps = paths_fps(item)
            if kind == "new":
                emb = new_emb[payload] if new_emb is not None else None
                self.emb_of[gid] = (fps, emb)
                photos = self._photo_entries([new[i] for i in payload])
                res = ident.identify(paths, fps, emb)
                g = {"id": gid, "photos": photos, **res}
                if self.opts.only_groups:
                    g.update(confidence="", calibrated=None)        # nobody was asked: the user names it
                index[gid] = len(self.groups)
                self.groups.append(g)
                self.added += 1
            else:
                prev = self._prev(payload)
                g = self._renewed(prev, ident.identify(paths, fps, self._group_emb(payload), prev=prev), fps)
                self._keep_llm(payload, g, fps)
                self.groups[index[gid]] = g
                self.refresh_left.discard(gid)
                self.refreshed += 1
            self.touched.add(gid)
            self.dirty = True
            job.progress(inc=1, message=self._describe(g))
            if (n + 1) % SAVE_EVERY == 0:
                self.save(incomplete=True)
        if ident.pn_stopped is not None or ident.pn_skip:
            quota, code = True, getattr(ident.pn_stopped, "code", "")
            if code == "PLANTNET_QUOTA":
                what = f"今日额度用完（{self.ctx.quota.plantnet_reset()}恢复）"
            elif ident.pn_skip:
                what = f"今日额度不够（{self.ctx.quota.plantnet_reset()}恢复）"
            else:
                what, quota = ident.pn_stopped.message, False
            pending = self._waiting("plantnet")
            if pending:
                job.warn(f"Pl@ntNet {what}，{pending} 组待补跑" + ("；可以先审核，补跑时不会重复用 LLM" if quota and self.engine is not None else ""))

        if (why := ident.bd_stopped or ident.bd_missed) and (pending := self._waiting("baidu")):
            job.warn(f"{why.message}，{pending} 组待补跑")
        if ident.no_wikidata:
            job.warn(f"连不上 Wikidata，百度给的 {len(ident.no_wikidata)} 个中文名没有查到学名，不能选作候选："
                     f"{'、'.join(sorted(ident.no_wikidata)[:5])}{'…' if len(ident.no_wikidata) > 5 else ''}。"
                     "网络恢复后重新识别会再查，不会重复用百度的次数")

    def _plantnet_need(self, asks: list[tuple[list[str], list[str]]]) -> tuple[int | None, list[int]]:
        """(identifications left today or None, indexes of the photo sets that would use one)."""
        if not self.ident.use_plantnet:
            return None, []
        return (_call(lambda: self.ctx.quota.plantnet_remaining(), None),
                [i for i, (_p, fps) in enumerate(asks) if fps and not self.ident._pn_known(fps)])

    def _group_emb(self, g: dict) -> np.ndarray | None:
        """Embeddings of the group's photos as they are now (one may have been deleted during the run;
        the vectors are cached per photo)."""
        photos = [p for p in self._photos(g) if self._fp(p)]
        fps, emb = self.emb_of.get(g["id"]) or (None, None)
        if fps == [p["fp"] for p in photos]:
            return emb
        if self.engine is None or not photos:
            return None
        try:
            emb, ok = self._embed([self._current(p["path"]) for p in photos], [p["fp"] for p in photos])
        except Cancelled:
            raise
        except PbiError as exc:
            if exc.code == "CANCELLED":
                raise
            return None
        got = emb[ok] if ok.any() else None
        self.emb_of[g["id"]] = ([p["fp"] for p in photos], got)
        return got

    def _held(self, g: dict) -> bool:
        """Re-fusing this group now would drop its BioCLIP answer (engine unavailable this run)."""
        return self.hold_bioclip and (g.get("status") or {}).get("bioclip") == "done" \
            and (self.opts.use_bioclip or g["id"] not in self.refresh_left)      # "重新识别" without BioCLIP was wanted

    def forget_baidu(self) -> None:
        self.dirty = drop_baidu_waits(self.groups) or self.dirty

    def hold(self, redo: list[dict]) -> list[dict]:
        """Called when BioCLIP is unavailable or was switched off for this run: groups identified with
        BioCLIP before are left as they are (recomputing them would lose that answer)."""
        self.hold_bioclip = True
        self.held_ids |= {g["id"] for g in redo if self._held(g)}
        keep = [g for g in redo if not self._held(g)]
        held = len(redo) - len(keep)
        if held:
            self.job.warn(f"本地 BioCLIP 当前不可用：{held} 组保持原样，等 BioCLIP 可用后再补跑" if self.opts.use_bioclip
                          else f"本次没有用 BioCLIP：{held} 组有它的结果，保持原样")
        return keep

    def _moved_now(self, gid) -> bool:
        """True when the group was moved (or its photos deleted) while this run is going (the review page works live).
        Its candidates must then stay as they were: the decision's cand:N points into them."""
        return str(gid) in moved_group_ids(self.bdir)

    def botclip_todo(self) -> list[int]:
        """Indexes of the groups Bot.CLIP should still look at: not moved, not answered yet, and wanted
        by the mode (or pending when retry includes botclip). As a stand-in it leaves the groups alone
        that Pl@ntNet or Baidu can answer again: they wait for "补跑" (self.bot_left: how many)."""
        mode = self.opts.botclip_mode
        self.bot_left = self.bot_held = 0
        if not self.opts.wants_botclip:
            return []
        moved = moved_group_ids(self.bdir)
        forced = "botclip" in self.opts.retry
        pn_back = mode == "fallback" and not forced and self.pn_ok \
            and not (self.ident is not None and self.ident.pn_stopped is not None) \
            and _call(lambda: self.ctx.quota.plantnet_remaining(), None) != 0
        bd_back = mode == "fallback" and not forced and self.bd_ok and not (self.ident is not None and self.ident.bd_stopped is not None)
        todo = []
        for i, g in enumerate(self.groups):
            status = g.get("status") or {}
            st = status.get("botclip")
            if str(g["id"]) in moved or st == "done":
                continue
            eligible = _bot_wanted(mode, g.get("confidence"), _answered(g)) or (forced and st == "pending")
            if not eligible or not any(os.path.exists(long_path(self._current(p["path"]))) for p in self._photos(g)):
                continue
            if (pn_back and status.get("plantnet") == "pending" or bd_back and status.get("baidu") == "pending") and g["id"] not in self.touched:
                self.bot_left += 1
            elif self._held(g):
                self.bot_held += g["id"] not in self.held_ids
            else:
                todo.append(i)
        return todo

    def warn_bot_left(self) -> None:
        if self.bot_left:
            self.job.warn(f"{self.bot_left} 组还在等 {'Pl@ntNet 或百度' if self.bd_ok else 'Pl@ntNet'}，没有用 Bot.CLIP 代替；请在批次页点“补跑”")

    def botclip(self) -> None:
        """Bot.CLIP for groups that still need it (_bot_wanted; in "all" mode those identified with
        Bot.CLIP just now are done already); then re-fuse."""
        ident, job = self.ident, self.job
        if not ident.use_botclip:
            job.stage("botclip", "Bot.CLIP 补查", total=0)
            return
        todo = self.botclip_todo()
        job.stage("botclip", "Bot.CLIP 补查", total=len(todo))
        if not self.idle:
            self.warn_bot_left()
            if self.bot_held:
                job.warn(f"本地 BioCLIP 当前不可用：{self.bot_held} 组保持原样，没有查 Bot.CLIP，等 BioCLIP 可用后再补跑" if self.opts.use_bioclip
                         else f"本次没有用 BioCLIP：{self.bot_held} 组有它的结果，保持原样，没有查 Bot.CLIP")
        for i in todo:
            job.check()
            g = self.groups[i]
            if self._moved_now(g["id"]):   # confirmed on the review page meanwhile: keep its candidates
                job.progress(inc=1, message=self._describe(g))
                continue
            photos = [p for p in self._photos(g) if self._fp(p)]
            paths, fps = [self._current(p["path"]) for p in photos], [p["fp"] for p in photos]
            if ident.bot_stopped is not None:
                g.setdefault("status", {})["botclip"] = "pending"
                g.setdefault("errors", {})["botclip"] = ident.bot_stopped.message
            else:
                prev = self._prev(g)
                res = ident.identify(paths, fps, self._group_emb(g), botclip=True, plantnet_cached_only=True, prev=prev)
                self.groups[i] = new = self._renewed(prev, res, fps)
                self._keep_llm(g, new, fps)
                g = new
                self.touched.add(g["id"])
            self.dirty = True
            job.progress(inc=1, message=self._describe(g))
        if ident.bot_stopped is not None:
            pending = self._waiting("botclip")
            what = "今日额度用完" if ident.bot_stopped.code == "BOTAI_DAILY_LIMIT" else ident.bot_stopped.message.removeprefix("BotAI ")
            job.warn(f"Bot.CLIP {what}，{pending} 组待补跑")

    # -- LLM review ------------------------------------------------------------------------------------
    def _keep_llm(self, old: dict, g: dict, fps: list[str]) -> None:
        """A group re-identified because a source was missing: use the answer the LLM gave for the same
        photos again, on the new candidates, instead of asking (and paying) a second time. On 68 blind
        groups first reviewed without Pl@ntNet, keeping it and asking again came out the same (45 right
        each, with Hydrogen and with Helium). "重新识别" asks anew."""
        g.pop("llm", None)
        ans, was = old.get("llm"), (old.get("status") or {}).get("llm")
        if was in ("pending", "error"):         # still to be asked (llm_todo)
            g["status"]["llm"] = was
        if isinstance(ans, dict) and was == "done" and not self.opts.refresh \
                and g["id"] not in self.refresh_left and set(fps) == set(used_fps(old)):
            self._apply_llm(g, ans)
            g["status"]["llm"] = "done"
            self.llm_kept.add(g["id"])

    def llm_todo(self) -> list[int]:
        """Indexes of the groups the LLM should look at: not moved, eligible for
        the mode ("uncertain": 中 / 低, "all": every group), and either re-identified in this run
        (fresh candidates) or not answered yet. A retry ("补跑 LLM 复核") takes every group that is
        still waiting for its answer, whatever its confidence and the mode chosen since."""
        forced = "llm" in self.opts.retry
        mode = self.opts.llm_mode
        if mode == "off" and not forced:
            return []
        moved = moved_group_ids(self.bdir)
        todo = []
        for i, g in enumerate(self.groups):
            if str(g["id"]) in moved:
                continue
            st = (g.get("status") or {}).get("llm")
            if st == "done" and (g["id"] not in self.touched or g["id"] in self.llm_kept):
                continue
            eligible = (mode == "all" and g.get("confidence") != "") or (mode == "uncertain" and g.get("confidence") in ("中", "低")) \
                or (forced and st in ("pending", "error"))
            if eligible and self._readable(g):
                todo.append(i)
        return todo

    def _readable(self, g: dict) -> list[tuple[str, str]]:
        """(path, fp) of the group's photos that are on this disk now."""
        out = []
        for p in self._photos(g):
            path = self._current(p["path"])
            if os.path.exists(long_path(path)) and not is_cloud_only(path) and self._fp(p):
                out.append((path, p["fp"]))
        return out

    def llm(self) -> None:
        """LLM review (experimental). On 低 groups the candidate the LLM chose moves to the top; on 中
        and 高 groups nothing is reordered, a disagreement is only flagged (blind tests: see
        sources/llm.py). A species outside the list is added at the end."""
        job, mode = self.job, self.opts.llm_mode
        client = getattr(self.ctx, "llm", None)
        todo = self.llm_todo()
        todo_ids = {self.groups[i]["id"] for i in todo}
        for g in self.groups:   # re-identified groups have fresh candidates: an earlier answer is stale
            if g["id"] in self.touched and g["id"] not in todo_ids and g["id"] not in self.llm_kept:
                g.pop("llm", None)
                g.setdefault("status", {})["llm"] = "off" if mode == "off" else "skipped"
        if not todo:
            job.stage("llm", "LLM 复核", total=0)
            return
        ok, reason = (client.state() if _usable(client) else (False, "LLM 组件不可用"))
        if not ok:
            for i in todo:
                g = self.groups[i]
                g.setdefault("status", {})["llm"] = "pending"
                g.setdefault("errors", {})["llm"] = reason
            self.dirty = True
            job.stage("llm", "LLM 复核", total=0)
            job.warn(f"LLM 复核没有运行（{reason}），{len(todo)} 组待补跑")
            return
        job.stage("llm", f"LLM 复核（{client.describe()}）", total=len(todo))
        self.reviewed = True
        # no candidates (BioCLIP not installed, quotas used up): it names the species on its own
        work = {self.groups[i]["id"]: [dict(c) for c in (self.groups[i].get("candidates") or [])[:LLM_SHOWN]] for i in todo}
        index = {g["id"]: i for i, g in enumerate(self.groups)}

        def ask(gid):       # the photos as they are when its turn comes: some may be deleted by then
            photos = self._readable(self.groups[index[gid]])
            return client.review([p for p, _fp in photos], [fp for _p, fp in photos], work[gid])

        pool = ThreadPoolExecutor(max(1, min(client.workers, len(todo))), thread_name_prefix="pbi-llm")
        futures = {pool.submit(ask, gid): gid for gid in work}
        pending = set(futures)
        stopped: PbiError | None = None
        done_n = answered = changed = dissent = unnamed = offline = 0
        failures: Counter = Counter()
        usd = 0.0
        try:
            while pending:
                job.check()
                finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in finished:
                    gid = futures[f]
                    g = self.groups[index[gid]]
                    done_n += 1
                    if self._moved_now(gid):   # confirmed on the review page meanwhile: leave it
                        job.progress(done=done_n, message=self._describe(g))
                        continue
                    st, errs = g.setdefault("status", {}), g.setdefault("errors", {})
                    try:
                        ans = f.result()
                    except CancelledError:
                        continue
                    except PbiError as exc:
                        log.warning("LLM review of group %s failed: %s %s (%s)", gid, exc.code, exc.message, exc.detail)
                        st["llm"], errs["llm"] = ("pending" if exc.code in _RETRYABLE else "error"), exc.message
                        failures[exc.message] += 1
                        offline = offline + 1 if exc.code == "NETWORK" else 0
                        if (exc.code in _STOPPING or offline >= LLM_MAX_NETWORK_FAILURES) and stopped is None:
                            stopped, self.llm_ok = exc, False
                            self._note_quota()
                            for other in pending:
                                other.cancel()
                    except Exception as exc:
                        log.exception("LLM review failed")
                        st["llm"], errs["llm"] = "error", f"LLM 出错：{type(exc).__name__}"
                        failures[errs["llm"]] += 1
                    else:
                        answered, offline = answered + 1, 0
                        info = self._apply_llm(g, ans)
                        st["llm"], errs["llm"] = "done", ""
                        changed += bool(info["reordered"])
                        dissent += bool(info["dissent"])
                        unnamed += bool(info["none"])
                        usd += 0.0 if ans.get("cached") else float(ans.get("usd") or 0)
                        self.touched.add(gid)
                    self.dirty = True
                    job.progress(done=done_n, message=self._describe(g))
                    if done_n % SAVE_EVERY == 0:
                        self.save(incomplete=True)
        except BaseException:
            for f in futures:                # first the queue, or a freed thread starts the next group
                f.cancel()
            if hasattr(client, "cancel"):
                client.cancel()              # calls in progress would go on for minutes and use quota
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if stopped is not None:
            for gid in work:
                g = self.groups[index[gid]]
                if (g.get("status") or {}).get("llm") not in ("done", "pending", "error"):
                    g.setdefault("status", {})["llm"] = "pending"
                    g.setdefault("errors", {})["llm"] = stopped.message
            left = self._waiting("llm")
            job.warn(f"LLM 复核提前停止：{stopped.message}（{left} 组待补跑）")
        if answered:
            parts = [f"{changed} 组改了首选" if changed else "", f"{dissent} 组有异议（未改顺序）" if dissent else "",
                     f"{unnamed} 组未能识别" if unnamed else "", f"按 API 价格约 ${usd:.2f}" if usd else ""]
            job.tell(f"LLM 复核了 {answered} / {len(todo)} 组" + "".join("，" + p for p in parts if p))
        if failures and stopped is None:
            job.warn(f"LLM 复核有 {sum(failures.values())} 组没有结果（{failures.most_common(1)[0][0]}）")

    def _same(self, name: str, cand: dict) -> bool:
        parsed = parse_name(name)             # drops authors, "x" / "×" and infraspecific ranks
        keys = self.ident._keys(parsed["species"] if parsed else name)
        return any(keys & self.ident._keys(n) for n in [cand.get("sci", ""), *(cand.get("aliases") or [])] if n)

    def _apply_llm(self, g: dict, ans: dict) -> dict:
        cands = g.setdefault("candidates", [])
        no_plant = self._no_plant(ans)
        if not ans["species"] or no_plant:    # "cannot be identified": shown as a hint, changes nothing
            g["llm"] = {**{k: ans.get(k) for k in ("species", "cn", "confidence", "reason", "provider", "model", "usd",
                                                   "cached")},
                        "pick": 0, "agree": False, "reordered": False, "dissent": False, "extra": False, "none": True,
                        "no_plant": no_plant}
            return g["llm"]
        # it saw the first LLM_SHOWN candidates, but may name one further down the list
        pick = next((i for i, c in enumerate(cands) if self._same(ans["species"], c)), None)
        weak = g.get("confidence") == "低"       # only here is its choice better than the fused order
        info = {k: ans.get(k) for k in ("species", "cn", "confidence", "reason", "provider", "model", "usd", "cached")}
        info.update(pick=(pick + 1) if pick is not None else 0, agree=pick == 0, reordered=False,
                    dissent=not weak and pick != 0, extra=False, none=False)
        if pick is not None:
            if weak and pick > 0:
                self._reorder(g, [pick] + [i for i in range(len(cands)) if i != pick])
                info["reordered"] = True
                pick = 0
            g["candidates"][pick].setdefault("evidence", {})[LLM_LABEL] = {"p": None, "rank": 1}
        else:
            extra = self._llm_candidate(ans)
            if extra is not None:
                g["candidates"].append(extra)
                info["extra"] = True
        g["llm"] = info
        return info

    def _no_plant(self, ans: dict) -> bool:
        """The LLM named the dog or toad in the photo: nothing to file the photos under."""
        parsed = parse_name(ans.get("species") or "")
        return bool(parsed and _NO_PLANT.search(f"{ans.get('cn') or ''} {ans.get('reason') or ''}")
                    and self.ident._accepted(parsed["species"]).get("source") != "WCVP")

    @staticmethod
    def _reorder(g: dict, order: list[int]) -> None:
        """Candidates in a new order; the per-source rankings point into the list, so they follow."""
        new_of = {old: new for new, old in enumerate(order)}
        g["candidates"] = [g["candidates"][i] for i in order]
        g["sources"] = {label: [[new_of.get(ci, ci), p] for ci, p in (lst or [])]
                        for label, lst in (g.get("sources") or {}).items()}

    def _llm_candidate(self, ans: dict) -> dict | None:
        """A candidate for a species the LLM named outside the list (added last, share 0)."""
        ident = self.ident
        parsed = parse_name(ans["species"])
        if not parsed:                        # "Rubus sp.", a genus only, ...
            return None
        sci = parsed["species"]
        acc = ident._accepted(sci)
        cn, cn_source = ident._chinese_name(sci, [sci], {}, {})
        if not cn and ans.get("cn") and _CJK.search(ans["cn"]):
            cn, cn_source = clean_cn(ans["cn"], simplify=ident.simplify), "llm"
        family = acc.get("family") or ""
        in_checklist = None
        if ident.cl_names:
            in_checklist = bool(ident._keys(sci) & ident.cl_keys) or ident._canonical(sci) in ident.cl_keys
        cand = {"sci": sci, "aliases": [], "cn": cn, "cn_source": cn_source, "family": family,
                "family_cn": (_call(lambda: ident.resolver.chinese_family(family), "") or "") if family else "",
                "accepted": acc["name"] if acc["name"] != sci else "", "share": 0.0,
                "evidence": {LLM_LABEL: {"p": None, "rank": 1}}, "in_checklist": in_checklist,
                "gallery_ref": "", "gallery_sim": None, "related": [], "llm_extra": True}
        cand.update(ident.targets(sci, cn))
        return cand

    def names(self) -> None:
        """Remote Chinese names for candidates that still have none (TaxonClean, then iNaturalist)."""
        job = self.job
        # also in groups of earlier runs (a refused TaxonClean call, the limit per run, a cancel)
        moved = moved_group_ids(self.bdir)
        ranked = [(i, c) for g in self.groups if str(g["id"]) not in moved
                  for i, c in enumerate(g.get("candidates", [])) if not c.get("cn") and c.get("sci")]
        # the lookups are limited per run: first candidates of every group before second ones, ...
        targets = [c for _i, c in sorted(ranked, key=lambda x: x[0])]
        names = list(dict.fromkeys(c["sci"] for c in targets))
        job.stage("names", "补全中文名", total=len(names))
        if names:
            self._fill_names(targets, names)
        self._mainland_names()

    def _mainland_names(self) -> None:
        """TaxonClean's name instead of a converted Taiwan one ("里白悬钩子" -> "粗叶悬钩子")."""
        ident = self.ident
        ask = getattr(ident.resolver, "taxonclean_names", None)
        if getattr(ident.resolver, "taxonclean_error", ""):     # refused a moment ago: not again
            return
        todo = [c for g in self.groups if g["id"] in self.touched for c in g.get("candidates", [])
                if c.get("cn_source") == "plantnet" and c.get("sci") in ident.converted]
        if ask is None or not todo:
            return
        got = _call(lambda: ask(list(dict.fromkeys(c["sci"] for c in todo))), {}, "mainland names") or {}
        for c in todo:
            if got.get(c["sci"]):
                c["cn"], c["cn_source"] = clean_cn(got[c["sci"]], simplify=ident.simplify), "taxonclean"
                c.update(ident.targets(c["sci"], c["cn"]))
                self.dirty = True

    def _fill_names(self, targets: list[dict], names: list[str]) -> None:
        job, ident = self.job, self.ident
        budget = int(self.cfg.get("names.remote_cn_budget", 150) or 0)
        resolver = ident.resolver
        if hasattr(resolver, "taxonclean_error"):
            resolver.taxonclean_error = ""
        try:
            try:
                got = resolver.remote_cn(names, budget, job=job)
            except TypeError as exc:   # a resolver without the job keyword
                if "job" not in str(exc):
                    raise
                got = resolver.remote_cn(names, budget)
        except Cancelled:
            raise
        except Exception as exc:
            if getattr(exc, "code", "") == "CANCELLED":
                raise
            job.warn(f"补全中文名失败：{getattr(exc, 'message', exc)}")
            return
        if getattr(resolver, "taxonclean_error", ""):
            job.warn(f"TaxonClean 没能补中文名（{resolver.taxonclean_error}），改用 iNaturalist，"
                     f"每次最多查 {budget} 个；其余候选暂时没有中文名，之后再运行一次会接着补")
        got = {n: hit for n, hit in (got or {}).items() if hit and hit[0]}
        rest = {c["sci"]: c.get("accepted") or c["sci"] for c in targets if c["sci"] not in got}
        if rest and budget and self.cfg.get("names.inat_zh", True):
            more = _call(lambda: self.ctx.latin.chinese([n for pair in rest.items() for n in pair]), {}, "Wikidata names") or {}
            got.update({n: (cn, "wikidata") for n, acc in rest.items() if (cn := more.get(n) or more.get(acc))})
        for c in targets:
            hit = got.get(c["sci"])
            if hit:
                c["cn"], c["cn_source"] = clean_cn(hit[0], simplify=ident.simplify), hit[1] or ""
                c.update(ident.targets(c["sci"], c["cn"]))
                self.dirty = True
        filled = {id(c) for c in targets if c.get("cn")}
        self.touched.update(g["id"] for g in self.groups if any(id(c) in filled for c in g.get("candidates", [])))
        job.progress(len(names), message=f"补全了 {sum(1 for c in targets if c.get('cn'))} 个中文名")

    @staticmethod
    def _describe(g: dict) -> str:
        c = (g.get("candidates") or [None])[0]
        if not c:
            return f"#{g['id']} 没有候选（{g.get('confidence', '低')}）" if g.get("confidence") != "" else f"#{g['id']}"
        return f"#{g['id']} {c['sci']} {c.get('cn', '')}".rstrip() + f"（{g.get('confidence', '')}）"

    # -- results -------------------------------------------------------------------------------------
    def settings(self) -> dict:
        opts, ident, only = self.given, self.ident, self.opts.only_groups
        was = self.old.get("settings") or {}
        if only and self.old.get("sources"):        # identified before: these options are out of sight in this mode
            opts = replace(opts, **{k: was[k] for k in ("project", "use_baidu", "botclip_mode", "llm_mode", "layer_id") if k in was})
        if self.idle and isinstance(self.old.get("settings"), dict) and self.old["settings"]:
            s = dict(self.old["settings"])      # nothing was (re)computed: the batch is as before
            if self.reviewed and opts.llm_mode != "off":
                s["llm_mode"] = opts.llm_mode
            # say how to go on, nothing about the groups there are: while none is identified the batch stays "仅分组"
            s.update(botclip_mode=opts.botclip_mode, use_baidu=opts.use_baidu,
                     group_only=opts.group_only or (bool(s.get("group_only")) and not self.old.get("sources")))
            return s
        model_id = self.model_id if self.engine is not None else None
        if model_id is None and (only or not self.touched):       # BioCLIP was unavailable and every group stayed as it was
            model_id = was.get("model_id")
        before = was.get("project") if was.get("project") not in (None, "none") else was.get("project_before")
        return {**({"project_before": before} if opts.project == "none" and before else {}),       # for a later retry
                "checklist_id": self.checklist_id,
                "checklist_name": self.checklist_name,
                "project": opts.project, "model_id": model_id, "layer_id": opts.layer_id if only else self.layer_id,
                "use_baidu": opts.use_baidu, "botclip_mode": opts.botclip_mode, "llm_mode": opts.llm_mode, "use_bioclip": opts.use_bioclip,
                "group_only": opts.group_only,
                "grouping": {"level": opts.level, "gap_s": opts.gap_s, "max_n": opts.max_n,
                             "similarity": self.similarity or ("bioclip" if model_id else "color")},
                "sources": was.get("sources") or [] if only else list(ident.active) if ident else []}

    def _source_labels(self) -> list[str]:
        """Labels of the sources this batch's groups were identified with: this run's active
        sources plus those of earlier runs (incremental runs may differ), in the usual order."""
        now = {fusion.SOURCE_LABELS[s] for s in (self.ident.active if self.ident else [])}
        before = [x for x in (self.old.get("sources") or []) if isinstance(x, str)]
        order = [fusion.SOURCE_LABELS[s] for s in SOURCE_ORDER]
        return [x for x in order if x in now or x in before] + [x for x in before if x not in order]

    def _ungrouped(self) -> list[str]:
        """Photos of an unfinished run that are in no group yet. Baidu is asked ahead of the groups: the batch
        record takes its answers about them along."""
        if self.ident is None or not self.ident.use_baidu or self.opts.aside is not None:
            return self.old.get("ungrouped") or []
        grouped = {p.get("fp") for g in self.groups for p in g["photos"]}
        return [p["fp"] for p in self.new if p["fp"] not in grouped]

    def save(self, incomplete: bool) -> None:
        ident = self.ident
        if self.opts.aside is not None:     # says nothing about the photos of the folder
            incomplete, left = bool(self.old.get("incomplete")), self.old.get("identify_left")
        elif self.opts.only_groups:
            asked = self.old.get("identify_left") or not (self.old.get("settings") or {}).get("group_only")
            left = bool(self.old.get("incomplete") and self.old.get("groups") and asked)
            incomplete = incomplete or left
        elif self.left_out:                 # what was unfinished before still is
            incomplete, left = incomplete or bool(self.old.get("incomplete")), incomplete or self.old.get("identify_left")
        else:
            left = incomplete
        use_plantnet = bool(ident and ident.use_plantnet)
        results = {k: v for k, v in self.old.items() if k not in ("groups", "draft", "n_photos", "refresh_left", "ungrouped", "identify_left")}
        if left:                            # groups whose identification was cut short
            results["identify_left"] = True
        if incomplete and self.refresh_left:
            results["refresh_left"] = sorted(self.refresh_left)
        if incomplete and (ungrouped := self._ungrouped()):
            results["ungrouped"] = ungrouped
        results.update({
            "schema": 2, "app_version": __version__, "batch_id": self.batch_id, "folder": self.folder,
            "created": self.old.get("created") or now_iso(), "updated": now_iso(), "incomplete": incomplete,
            "settings": self.settings(), "groups": self.groups,
        })
        # nothing was identified by this run: what the groups were identified with, if with anything, is as before
        only_grouped = self.idle and (self.old.get("settings") or {}).get("group_only")
        if not ((self.idle or self.opts.only_groups) and self.old.get("sources") or only_grouped):
            results.update({
                "project": self.opts.project if use_plantnet or self.opts.project == "none" else None,
                "checklist": self.checklist_name, "learn": bool(self.layer_used),
                "sources": self._source_labels(),
            })
        with batch_lock(self.bdir):
            self.store.save_results(self.batch_id, results)
            made = self.groups[len(self.groups) - self.added:]      # an old group may still list a photo taken out of it
            saved = {_norm(p["path"]) for g in made for p in g["photos"]}
            self.claimed = [p for p in self.claimed if _norm(p) not in saved]
            mover.claim(self.bdir, self.claimed)        # the review page can work with the groups saved now
        self.old.setdefault("created", results["created"])


def release_engine(ctx, engine, job) -> None:
    """Unload BioCLIP when no other batch / model job is waiting for it (the setting
    bioclip.unload_after_batch; otherwise it goes after idle_unload_min minutes)."""
    if engine is None or not hasattr(engine, "release") or not ctx.config.get("bioclip.unload_after_batch", True):
        return
    if not [j for j in ctx.jobs.list(active_only=True) if j.lane == "compute" and j.id != getattr(job, "id", None)]:
        _call(engine.release, what="release BioCLIP")


def build_layer(ctx, engine, name: str, job, **params) -> dict:
    """A learning layer from the reference library: the features that are still missing first, the memory back afterwards."""
    try:
        if ctx.library.photos:
            ctx.library.embed(engine, job)
        return ctx.layers.build_prototype(ctx.library, engine, name, job=job, **params)
    finally:
        release_engine(ctx, engine, job)


class BatchRunner:
    def __init__(self, ctx):
        self.ctx = ctx
        self._lock = threading.Lock()

    # -- preview -----------------------------------------------------------------------------------
    def preview(self, folder: str) -> dict:
        """What a run would do (SPEC 7.5); group count from shooting times only."""
        ctx = self.ctx
        folder = clean_folder(folder)
        cfg = ctx.config
        out: dict[str, Any] = {"folder": folder, "exists": os.path.isdir(folder), "batch_id": None,
                               "photos": 0, "new_photos": 0, "heic": 0, "no_exif": 0,
                               "cloud_only": 0, "date_range": [], "est_groups": 0,
                               "plantnet": {"calls": 0, "remaining": None}, "baidu": {"calls": 0}, "botclip": {"calls": 0, "calls_existing": 0, "remaining": None},
                               "bioclip": {"available": False, "model_id": None, "reason": ""}, "warnings": []}
        warnings = out["warnings"]
        engine, reason = engine_state(ctx)
        # the active one: the engine can still have the one before loaded
        model_id = _call(lambda: ctx.models.active(), None) or getattr(engine, "model_id", None)
        out["bioclip"] = {"available": engine is not None, "model_id": model_id, "reason": reason}
        bid = _call(lambda: ctx.batches.find_by_folder(folder), None)
        out["batch_id"] = bid or _call(lambda: ctx.batches.new_id(folder), None)
        out["existing"] = bool(bid)
        out["record"] = out["moved_from"] = None        # a batch record in the folder; a batch that was made with it elsewhere
        if not out["exists"]:
            warnings.append("文件夹不存在")
            return out
        try:
            photos = imaging.list_photos(folder, cfg.get("photo_exts") or imaging.PHOTO_EXTS)
        except OSError as exc:
            warnings.append(f"无法读取文件夹：{exc}")
            return out
        rec = _call(lambda: transfer.find_record(folder), None, "batch record")
        has = bool(bid) and bool((_call(lambda: ctx.batches.load_results(bid), {}) or {}).get("groups"))    # not only saved
        if not bid:
            out["moved_from"] = _call(lambda: transfer.moved_folder(ctx.batches, folder), None, "moved folder")
        mine = bid if has else (out["moved_from"] or {}).get("batch_id")
        if rec and (not mine or rec["changed"] > transfer._changed(ctx.batches.dir(mine))):
            out["record"] = rec
        known: set[str] = set()
        k = int(cfg.get("botai.clip_photos_per_group", 2) or 2)
        bot_old = 0                 # Bot.CLIP calls the 中 / 低 groups of this batch may still need
        if bid:
            if _call(lambda: mover.restore_deleted(ctx.batches.dir(bid)), False, "restored photos"):
                _call(lambda: ctx.batches.refresh_summary(bid))
            same = _call(lambda: mover.reused_names(ctx.batches.dir(bid)), []) or []
            if same:
                warnings.append(_reused_text(same))
            res = _call(lambda: ctx.batches.load_results(bid), {}) or {}
            decisions = _call(lambda: ctx.batches.load_decisions(bid), {}) or {}
            known = {_norm(p["path"]) for p in known_photos(res.get("groups", []), decisions)}
            for g in res.get("groups", []):
                d = decisions.get(str(g["id"]))
                live = members(g, d)
                if decision_state(d) not in FINISHED and g.get("confidence") in ("中", "低") \
                        and (g.get("status") or {}).get("botclip") != "done":
                    bot_old += min(k, len(live))
        new = [p for p in photos if _norm(p) not in known]
        out["photos"], out["new_photos"] = len(photos), len(new)
        raws = _call(lambda: mover.raw_files(folder), {}) or {}
        names = {("", os.path.basename(p).lower()) for p in photos}         # .dng can be among photo_exts
        found = {(s, f) for v in raws.values() for s, f in v if (s, f.lower()) not in names}
        out["raw"] = len(found & {r for p in photos for r in mover.raw_of(p, raws)})    # x.jpg and x.heic share one
        raw_only = len(found) - out["raw"]
        if raw_only > 0:
            warnings.append(f"{raw_only} 个 RAW 文件没有同名的照片，不会识别（只识别 JPG、PNG、HEIC）；请先导出成 JPG")
        out["heic"] = sum(1 for p in new if imaging.is_heic(p))
        times, timed = [], []
        for p in new:
            if is_cloud_only(p):
                out["cloud_only"] += 1
                continue
            t = _call(lambda: imaging.exif_time(p), None)
            real = t is not None
            if t is None:
                out["no_exif"] += 1
                t = _call(lambda: datetime.fromtimestamp(os.path.getmtime(long_path(p))).replace(microsecond=0), None)
            if t is not None:
                times.append(t)
                timed.append(real)
        if times:
            out["date_range"] = [_fmt_time(min(times)), _fmt_time(max(times))]
        g = cfg.get("grouping") or {}
        est = grouping.estimate_groups(times, float(g.get("gap_s", grouping.MAX_GAP_S)),
                                       int(g.get("max_n", grouping.MAX_N)), timed) if times else 0
        out["est_groups"] = est
        pn_ok = _usable(getattr(ctx, "plantnet", None)) and bool(_call(ctx.plantnet.configured, False))
        pn_left = _call(lambda: ctx.quota.plantnet_remaining(), None)
        out["plantnet"] = {"calls": est if pn_ok else 0, "remaining": pn_left, "configured": pn_ok}
        bd_ok = baidu_ready(ctx)
        out["baidu"] = {"calls": min(est * max(1, int(cfg.get("baidu.photos_per_group", 2) or 2)), len(times)) if bd_ok else 0, "configured": bd_ok}
        bot_ok = _usable(getattr(ctx, "botai", None)) and bool(_call(ctx.botai.configured, False))
        out["botclip"] = {"calls": min(est * k, len(times)) if bot_ok else 0,        # new photos, all groups
                          "calls_existing": bot_old if bot_ok else 0, "remaining": _call(lambda: ctx.quota.botclip_remaining(), None),
                          "configured": bot_ok}
        if not photos:
            warnings.append("文件夹根目录下没有照片（子文件夹里的照片不处理）")
        if out["cloud_only"]:
            warnings.append(f"{out['cloud_only']} 张照片只在云端（OneDrive），会被跳过。要识别它们，请先在资源管理器里右键文件夹，选“始终保留在此设备上”")
        if out["no_exif"]:
            warnings.append(f"{out['no_exif']} 张照片没有拍摄时间（EXIF），按文件修改时间分组")
        # a missing key, a BioCLIP that cannot be used and a quota that is too small are shown by the page at
        # the options concerned; what is used in the end depends on what is chosen there
        if not pn_ok and engine is None:
            local = "安装本地 BioCLIP" if cfg.get("bioclip.enabled", True) else "在“设置”里打开本地 BioCLIP"
            warnings.append(out.setdefault("no_source", f"现在只有{'百度' if not bot_ok else '百度和 Bot.CLIP '}可用，结果只有中、低置信。建议再填 Pl@ntNet key，或{local}" if bd_ok
                            else f"现在只有 Bot.CLIP 可用：每天约 {100 // max(1, k)} 组，结果只有中、低置信。建议先填 Pl@ntNet key，或{local}" if bot_ok
                            else f"还没有可用的识别来源：请先填 Pl@ntNet key，或{local}；如只需分组并手动命名，可以选择“仅分组”"))
        return out

    # -- start / run -------------------------------------------------------------------------------
    def start(self, folder: str, opts: BatchOptions) -> tuple[str, Any]:
        """Queue a run (compute lane). Conflict(code=BATCH_BUSY) when this batch already runs."""
        ctx = self.ctx
        opts.validate()
        folder = clean_folder(folder)
        if not os.path.isdir(folder):
            raise BadInput(f"文件夹不存在：{folder}")
        with self._lock:
            bid = ctx.batches.find_by_folder(folder) or ctx.batches.new_id(folder)
            running = ctx.jobs.find_active("batch", batch_id=bid)
            if running is not None:
                raise Conflict("这个批次正在识别中", code="BATCH_BUSY", detail=running.id)
            old = ctx.batches.load_results(bid) if ctx.batches.exists(bid) else {}
            if not old.get("groups"):   # new or only saved: show it in the list, with these options
                ctx.batches.save_results(bid, {**self._blank(bid, folder, opts),
                                               "created": old.get("created") or now_iso()})
            self._as_waited(opts, old)
            name = os.path.basename(os.path.normpath(folder)) or bid
            job = ctx.jobs.submit("batch", lambda j: self.run(bid, folder, opts, j), lane="compute",
                                  title=f"{'分组' if opts.only_groups else '识别'} {name}", meta={"batch_id": bid, "folder": folder, "aside": opts.aside is not None})
        return bid, job

    def _as_waited(self, opts: BatchOptions, old: dict) -> None:
        """A retry asks as the groups were to be asked, also when a later run of the batch (for new photos)
        was made without Pl@ntNet or without BioCLIP."""
        groups, settings = old.get("groups") or [], old.get("settings") or {}
        if "plantnet" in opts.retry and opts.project == "none":
            asked = Counter(g["plantnet_project"] for g in groups if g.get("plantnet_project"))
            usual = self.ctx.config.get("plantnet.project") or "none"
            opts.project = settings.get("project_before") or (asked.most_common(1)[0][0] if asked else "") or (usual if usual != "none" else "k-china")
        if not opts.use_bioclip and any((g.get("status") or {}).get("bioclip") == "done" and
                                        (opts.changed or any((g.get("status") or {}).get(s) == "pending" for s in opts.retry if s != "llm")) for g in groups):
            opts.use_bioclip = True         # computing them again without it would lose that answer

    def create(self, folder: str, opts: BatchOptions) -> str:
        """Save a batch with its options without identifying anything ("只保存，稍后识别"); start()
        runs it later. Saving again replaces the options; a batch that already has groups is
        refused, because its settings describe how those groups were made."""
        ctx = self.ctx
        opts.validate()
        folder = clean_folder(folder)
        if not os.path.isdir(long_path(folder)):
            raise BadInput(f"文件夹不存在：{folder}")
        with self._lock:
            bid = ctx.batches.find_by_folder(folder) or ctx.batches.new_id(folder)
            running = ctx.jobs.find_active("batch", batch_id=bid)
            if running is not None:
                raise Conflict("这个批次正在识别中", code="BATCH_BUSY", detail=running.id)
            old = ctx.batches.load_results(bid) if ctx.batches.exists(bid) else {}
            if old.get("groups"):
                raise Conflict("这个批次已经识别过，不能只保存选项；请用“追加照片 / 重新识别”", code="BATCH_HAS_GROUPS")
            photos = _call(lambda: imaging.list_photos(folder, ctx.config.get("photo_exts") or imaging.PHOTO_EXTS), [])
            ctx.batches.save_results(bid, {**self._blank(bid, folder, opts), "draft": True, "n_photos": len(photos),
                                           "created": old.get("created") or now_iso()})
        log.info("batch %s saved without starting", bid)
        return bid

    def no_baidu(self, bid: str) -> None:
        """"不再等百度": it is switched off for this batch, and no group waits for it any more."""
        store = self.ctx.batches
        with self._lock:
            running = self.ctx.jobs.find_active("batch", batch_id=bid)
            if running is not None:
                raise Conflict("这个批次正在识别，请等它完成或先取消", code="BATCH_BUSY", detail=running.id)
            with batch_lock(store.dir(bid)):
                results = store.load_results(bid)
                drop_baidu_waits(results.get("groups") or [])
                results["settings"] = {**(results.get("settings") or {}), "use_baidu": False}
                store.save_results(bid, results)

    def _blank(self, bid: str, folder: str, opts: BatchOptions) -> dict:
        """results.json of a batch without groups yet; settings = the options it is to run with."""
        store = getattr(self.ctx, "checklists", None)
        name = None
        if opts.checklist_id and _usable(store):
            name = (_call(lambda: store.get(opts.checklist_id), {}) or {}).get("name")
        settings = {"checklist_id": opts.checklist_id, "checklist_name": name, "project": opts.project,
                    "layer_id": opts.layer_id, "use_baidu": opts.use_baidu, "botclip_mode": opts.botclip_mode, "llm_mode": opts.llm_mode,
                    "use_bioclip": opts.use_bioclip, "group_only": opts.group_only,
                    "grouping": {"level": opts.level, "gap_s": opts.gap_s, "max_n": opts.max_n}}
        return {"schema": 2, "app_version": __version__, "batch_id": bid, "folder": folder, "created": now_iso(),
                "updated": now_iso(), "incomplete": True, "settings": settings, "project": opts.project,
                "checklist": name, "learn": False, "sources": [], "groups": []}

    def run(self, batch_id: str, folder: str, opts: BatchOptions, job) -> dict:
        ctx = self.ctx
        opts.validate()
        imaging.register_heif()
        r = _Run(self, batch_id, folder, opts, job)
        opts = r.opts
        if hasattr(job, "plan"):
            job.plan(STAGES[:3] + [("identify", "整理照片")] if opts.only_groups else STAGES)
        if not os.path.isdir(long_path(r.folder)):
            raise BadInput(f"文件夹不存在：{r.folder}")
        engine, reason = (engine_state(ctx) if opts.use_bioclip else (None, ""))
        pn_ok = opts.project != "none" and _usable(getattr(ctx, "plantnet", None)) and bool(_call(ctx.plantnet.configured, False))
        bot_ok = opts.wants_botclip and _usable(getattr(ctx, "botai", None)) and bool(_call(ctx.botai.configured, False))
        bd_ok = opts.wants_baidu and baidu_ready(ctx)
        r.pn_ok, r.bd_ok = pn_ok, bd_ok
        if opts.use_bioclip and engine is None:
            others = "、".join(n for n, on in (("Pl@ntNet", pn_ok), ("百度", bd_ok), ("Bot.CLIP", bot_ok)) if on)
            job.warn(f"本地 BioCLIP 不可用（{reason}）" + (f"，本次只用 {others}" if others else f"，本次{r.instead}" if opts.only_groups else ""))
        if engine is None and not (pn_ok or bd_ok or bot_ok or opts.only_groups):
            raise PbiError("没有可用的识别来源：请在设置里填写 Pl@ntNet API Key，或安装本地 BioCLIP 模型",
                           code="NO_KEY")
        try:
            r.new = new = r.scan() if opts.aside is None else r.scan_aside()
            if new and opts.group_only and not opts.only_groups and opts.aside is None:      # this run asks: they wait for one that only groups
                job.warn(f"{len(new)} 张新照片没有处理：此批次为“仅分组”，请点“追加照片”")
                r.new, r.claimed, r.left_out = [], [], True
                new = r.new
                with batch_lock(r.bdir):
                    mover.claim(r.bdir, [])
            if "plantnet" in opts.retry and not pn_ok:
                job.warn("Pl@ntNet 没有设置 Key，本次无法补跑 Pl@ntNet")
            if "baidu" in opts.retry and not bd_ok:
                job.warn("百度没有设置 Key，本次无法补跑百度")
            if not (opts.wants_baidu or opts.only_groups):
                r.forget_baidu()
            redo = r.redo_groups(pn_ok)
            job.check()
            # an LLM review alone does not need BioCLIP: such a run counts as idle here
            r.idle = not (new or redo or (bot_ok and r.botclip_todo()))
            if r.idle:
                r.warn_bot_left()       # the stage itself has nothing to do then
            if engine is not None and not r.idle:
                job.stage("embed", "加载 BioCLIP 模型")
                try:
                    engine.ensure_loaded(job)
                    r.engine = engine
                    r.model_id = getattr(engine, "model_id", None)
                except Cancelled:
                    raise
                except PbiError as exc:
                    if exc.code == "CANCELLED":
                        raise
                    job.warn(f"BioCLIP 加载失败（{exc.message}），本次{r.instead}")
            if r.engine is not None:
                new_emb = r.embed(new, redo)
            else:
                new_emb = None
                job.stage("embed", "计算图像特征（未使用 BioCLIP）", total=0)
            if r.engine is None:
                redo = r.hold(redo)
            if r.engine is None and not (pn_ok or bd_ok or bot_ok or opts.only_groups) and not r.idle:
                raise PbiError("BioCLIP 不可用，也没有设置 Pl@ntNet、百度或 BotAI 的 Key，无法识别", code="NO_KEY")
            new_groups = r.group(new, new_emb)
            if opts.only_groups:
                r.engine = None             # it has done its part
            had = r.engine is not None
            r.ident = r.prepare()
            if had and r.engine is None:        # it failed while encoding the checklist / library names
                redo = r.hold(redo)
            try:
                r.identify(new, new_groups, new_emb, redo)
                if not opts.only_groups:
                    r.botclip()
                    release_engine(self.ctx, engine, job)     # the LLM review and the names do not need it
                    r.llm()
                    r.names()
            finally:
                r.ident.close()
            r.save(incomplete=False)
            r._note_quota(done=True)
        except BaseException:
            if hasattr(job, "note"):
                job.note("")                # it does not go on
            if r.dirty or not r.old:
                try:
                    r.save(incomplete=True)
                except Exception:
                    log.exception("cannot save the interrupted batch %s", batch_id)
            raise
        finally:
            with batch_lock(r.bdir):
                mover.claim(r.bdir, [])
            release_engine(self.ctx, engine, job)
        if r.touched:
            try:
                remap_decisions(r.bdir, [g for g in r.groups if g["id"] in r.touched], r.ident.resolver)
            except (PbiError, OSError) as exc:
                why = getattr(exc, "message", None) or getattr(exc, "strerror", None) or exc
                job.warn(f"重新识别的组里，之前选好的物种没能对应到新的候选（{why}）；移动前请再看一眼")
        moved = moved_group_ids(r.bdir)
        pending = {s: len(ids) for s, ids in pending_lists(g for g in r.groups if str(g["id"]) not in moved).items()}
        if not bd_ok:
            pending["baidu"] = 0            # switched off, or no keys: the pages do not mention it either
        return {"batch_id": batch_id, "groups_added": r.added, "groups_refreshed": r.refreshed,
                "added_ids": [g["id"] for g in r.groups[len(r.groups) - r.added:]] if r.added else [],
                "groups": len(r.groups), "pending": pending}
