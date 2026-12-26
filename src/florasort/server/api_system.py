"""System endpoints (SPEC 7.2): status, hardware, folder dialog, open, focus, heartbeat, quit,
diagnostics."""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import logging
import os
import platform
import re
import sys
import threading
import time
import zipfile
from pathlib import Path

import bottle

from .. import __version__, logs
from ..checklists import has_cjk
from ..errors import BadInput, NotFound, PbiError
from ..names.inat import TYPING_TIMEOUT
from ..names.parse import parse_name
from ..names.zh import clean_cn
from ..sources.baidu import API_KEY, key_id
from .http import json_body, send
from .security import is_within

log = logging.getLogger(__name__)

BOTCLIP_LIMIT = 100
_HW_TTL = 300.0
_hw_cache: dict = {}
_hw_lock = threading.Lock()


def _safe(fn, default=None):
    try:
        return fn()
    except Exception as exc:
        log.debug("status probe failed: %s", exc)
        return default


def status_dict(ctx) -> dict:
    """GET /api/status payload; every section degrades to defaults when a component is missing."""
    quota = _safe(lambda: ctx.quota.snapshot(), {}) or {}
    pn_quota = quota.get("plantnet") or {}
    bc = quota.get("botclip") or {}
    today = _dt.date.today().isoformat()
    used_today = int(bc.get("used") or 0) if bc.get("date") == today else 0
    eng = _safe(lambda: ctx.engine.status(), {}) or {}
    rt = _safe(lambda: ctx.runtime.status(), {}) or {}
    return {
        "app": "FloraSort", "version": __version__, "pid": os.getpid(), "mode": ctx.mode,
        "data_dir": str(ctx.paths.root), "wizard_done": bool(ctx.config.get("wizard_done", False)),
        "plantnet": {
            "configured": bool(_safe(lambda: ctx.plantnet.configured(),
                                     bool(ctx.secrets.get("plantnet_api_key")))),
            "remaining": _safe(lambda: ctx.quota.plantnet_remaining(), pn_quota.get("remaining")),
            "as_of": pn_quota.get("as_of"), "reset": _safe(lambda: ctx.quota.plantnet_reset().strip(), ""),
        },
        "baidu": {
            "configured": bool(_safe(lambda: ctx.baidu.configured(), False)),
            "enabled": bool(ctx.config.get("baidu.enabled", True)), "photos": ctx.config.get("baidu.photos_per_group", 2),
            **_safe(lambda: ctx.quota.baidu(key_id(ctx.secrets.get(API_KEY))), {"used": 0, "refused": None}),
        },
        "botai": {
            "configured": bool(_safe(lambda: ctx.botai.configured(), bool(ctx.secrets.get("botai_api_key")))),
            "clip_used_today": used_today, "clip_limit": BOTCLIP_LIMIT,
            "clip_exhausted": bool(bc.get("exhausted")) if bc.get("date") == today else False,
        },
        "bioclip": {
            "runtime": rt.get("state", "none"),
            "active_model": _safe(lambda: ctx.models.active()),
            "enabled": bool(ctx.config.get("bioclip.enabled", True)),
            "available": bool(_safe(lambda: ctx.engine.available()[0], False)),
            "installed": _safe(lambda: list(ctx.models.installed()), []) or [],
            "worker": eng.get("worker", "stopped"),
            "device": eng.get("device"),
            "device_name": eng.get("device_name"),
        },
        "llm": _safe(lambda: ctx.llm.status(), None) or {"available": False, "reason": "LLM 组件不可用", "mode": "off"},
        "wcvp": bool(_safe(lambda: ctx.wcvp.available, False)),
        "library": {"photos": _safe(lambda: len(ctx.library.photos), 0) or 0,
                    "species": _safe(lambda: len(ctx.library.species), 0) or 0},
        "jobs": {"active": ctx.jobs.active_count()},
        "unavailable": dict(getattr(ctx, "unavailable", {}) or {}),
    }


def hardware_dict(refresh: bool = False) -> dict:
    with _hw_lock:
        if not refresh and _hw_cache and time.monotonic() - _hw_cache["t"] < _HW_TTL:
            return dict(_hw_cache["data"])
        try:
            from ..bioclip import hardware
        except ImportError as exc:
            raise PbiError("硬件检测模块暂不可用", status=503, detail=str(exc)) from None
        hw = hardware.detect()
        data = dict(hw, recommend=hardware.recommend(hw))
        _hw_cache.update(t=time.monotonic(), data=data)
        return dict(data)


# Files /api/open may hand to their default program (exports, logs, photos). Anything else -
# a program, script or shortcut that happens to sit in a photo folder - is only shown in Explorer.
OPEN_FILE_EXTS = frozenset({".csv", ".txt", ".log", ".json", ".zip", ".jpg", ".jpeg", ".png", ".heic", ".heif",
                            ".tif", ".tiff", ".webp", ".bmp", ".gif"})


def allowed_open_roots(ctx) -> list[str]:
    roots = [str(ctx.paths.root), str(ctx.paths.models), str(ctx.paths.runtime)]
    for b in _safe(lambda: ctx.batches.list(), []) or []:
        if isinstance(b, dict) and b.get("folder"):
            roots.append(b["folder"])
    lib = _safe(lambda: ctx.library.config(), {}) or {}
    roots += [r for r in lib.get("roots") or [] if r]
    if lib.get("archive_root"):
        roots.append(lib["archive_root"])
    return roots


def register(app: bottle.Bottle, ctx) -> None:
    @app.get("/api/status")
    def get_status():
        return send(status_dict(ctx))

    def genus_called(cn: str) -> str:
        """"榕属" -> "Ficus sp.", from what Wikidata has just been asked."""
        if not cn.endswith("属"):
            return ""
        hits = _safe(lambda: ctx.latin.wikidata([cn])[0].get(cn), None) or []
        genera = {n for _label, n in hits if " " not in n and ctx.names.genus_family(n)}           # plants
        if len(genera) > 1:
            genera &= {n for label, n in hits if label}
        return f"{genera.pop()} sp." if len(genera) == 1 else ""

    @app.get("/api/names")
    def find_names():
        """?q= a part of a species' name -> {"names": [{"sci", "cn"}]}. checklist= its id: each species also says
        whether it is "listed" there, and for a Chinese name those come first. online=1: a Chinese name that no species
        here has is looked up at iNaturalist; online=all: at Wikidata too, when that has none with just this name
        ("failed": true when one of them could not be asked and nothing was found)."""
        query = bottle.request.query
        q = " ".join(query.getunicode("q", "").split())
        if not ctx.names:
            return send({"names": []})
        extra = {sci: cn for cn, sci in (_safe(lambda: ctx.library.cn_to_sci(), {}) or {}).items()}
        extra.update(_safe(lambda: ctx.checklists.cn_names(), {}) or {})
        found, failed = ctx.names.find(q, extra), False
        online = query.get("online")
        if online and not any(n["cn"] == q for n in found):
            try:
                have = {x for n in found for x in (n["sci"], n.get("accepted"))}
                found = [*found, *(n for n in ctx.names.find_online(q) if n["sci"] not in have)]
            except Exception as exc:
                log.info("iNaturalist search failed for %r: %s", q, exc)
                failed = True
            if online == "all" and has_cjk(q) and ctx.config.get("names.inat_zh", True) and not any(n["cn"] == q for n in found):
                got, unasked = _safe(lambda: ctx.latin.lookup({q: ""}, timeout=TYPING_TIMEOUT), ({}, [q]))
                sci = (ctx.names.accepted(got[q])["name"] or got[q]) if q in got else "" if unasked else genus_called(q)
                if sci:
                    found, failed = [*(n for n in found if n["sci"] != sci), {"sci": sci, "cn": q}], False
                failed = failed or bool(unasked)
        cid = query.getunicode("checklist", "")
        keys = _safe(lambda: ctx.checklists.species_keys(cid), None) if cid else None
        if keys:
            for n in found:
                if not n.get("genus"):
                    n["listed"] = "n:" + n["sci"] in keys or (ctx.names.in_wcvp(n["sci"]) and ctx.names.canonical_key(n["sci"]) in keys)
        if has_cjk(q):
            found = sorted(found, key=lambda n: (n["cn"] != q, n.get("listed") is False))[:8]
        return send({"names": found, **({"failed": True} if failed else {})})

    @app.get("/api/names/cn")
    def chinese_name():
        """?sci= one scientific name, or a genus ("Ficus sp.") -> {"cn"}, looked up online when it is not known yet."""
        sci = bottle.request.query.getunicode("sci", "").strip().lower()
        name = re.sub(r"[a-z]", lambda m: m.group(0).upper(), sci, count=1)
        parsed = parse_name(name)
        cn, also = "", []
        if parsed and ctx.names:
            cn = _safe(lambda: ctx.names.chinese_name(parsed["species"])[0], "")
            also = [parsed["species"], _safe(lambda: ctx.names.accepted(parsed["species"])["name"], "")]
        elif ctx.names and (g := ctx.names.genus_label(name)):
            cn = _safe(lambda: ctx.names.chinese_genus(g["genus"]), "")
            also = [g["genus"]]
        if not cn and also and ctx.config.get("names.inat_zh", True):
            got = _safe(lambda: ctx.latin.chinese(also, timeout=TYPING_TIMEOUT), {})
            cn = next((got[n] for n in also if got.get(n)), "")
        return send({"cn": clean_cn(cn, simplify=ctx.config.get("names.simplify_cn", True)) if cn else ""})

    @app.get("/api/hardware")
    def get_hardware():
        return send(hardware_dict(refresh=bottle.request.query.get("refresh") == "1"))

    @app.get("/api/llm/providers")
    def llm_providers():
        """What the settings page offers: CLIs (installed or not) and API vendors."""
        client = getattr(ctx, "llm", None)
        return send({"providers": client.providers() if client else []})

    @app.post("/api/llm/test")
    def llm_test():
        """Check the saved LLM settings; nothing is billed. {"trial": true}: one real call with a small
        bundled picture instead. A failed check is {"ok": false, ...}, not an HTTP error."""
        trial = bool(json_body().get("trial"))
        client = getattr(ctx, "llm", None)
        if not client:
            raise PbiError("LLM 组件不可用", status=503)
        try:
            return send(client.trial() if trial else client.test())
        except PbiError as exc:
            if exc.status == 503:
                raise
            return send({"ok": False, "code": exc.code, "message": exc.message, "detail": exc.detail})

    @app.post("/api/dialog/folder")
    def dialog_folder():
        body = json_body()
        title = str(body.get("title") or "选择文件夹")
        initial = body.get("initial") or None
        if initial is not None and not isinstance(initial, str):
            raise BadInput("initial 必须是路径")
        if ctx.shell is not None and hasattr(ctx.shell, "pick_folder"):
            path = ctx.shell.pick_folder(title, initial)
        else:
            from ..shell.dialogs import pick_folder_tk
            path = pick_folder_tk(title, initial)
        return send({"path": os.path.normpath(path) if path else None})

    @app.post("/api/open")
    def open_path():
        body = json_body()
        path = str(body.get("path") or "").strip().strip('"')
        if not path or not os.path.isabs(path):
            raise BadInput("需要绝对路径")
        if not is_within(path, allowed_open_roots(ctx)):
            raise BadInput("只能打开数据目录、批次照片文件夹或参考图库里的路径")
        if not os.path.exists(path):
            raise NotFound("路径不存在")
        if not hasattr(os, "startfile"):
            raise PbiError("当前系统不支持打开文件夹", status=501)
        if os.path.isdir(path) or os.path.splitext(path)[1].lower() in OPEN_FILE_EXTS:
            os.startfile(path)  # noqa: S606 - restricted to the allowed roots and file types above
            return send({})
        from ..shell.window import reveal_in_explorer
        reveal_in_explorer(path)   # never run it: select it in Explorer
        return send({"revealed": True})

    @app.post("/api/system/focus")
    def focus():
        if ctx.shell is not None:
            try:
                ctx.shell.focus()
            except Exception:
                log.exception("focus failed")
        return send({})

    @app.post("/api/heartbeat")
    def heartbeat():
        ctx.last_heartbeat = time.monotonic()
        return send({})

    @app.post("/api/quit")
    def quit_app():
        threading.Timer(0.5, ctx.request_quit).start()
        return send({})

    @app.post("/api/diagnostics")
    def diagnostics():
        body = json_body()
        path = write_diagnostics(ctx, anonymize=bool(body.get("anonymize_paths", True)))
        return send({"path": str(path)})


# -- diagnostics bundle -------------------------------------------------------------------------
_CJK = re.compile(r"[\u4e00-\u9fff]")
# In logs and in JSON (where a backslash is doubled). Folder names contain spaces and brackets: a path goes on
# to a quote, a colon or the end of the line. Hiding too much does no harm.
_REST = r"(?:[^\"'<>|*?:\r\n]|'(?=\w))*"
_PATHS = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)|(?<![\\/\w:>])(?:(?:\\\\){1,2}|//)(?=[\w.$\-]))" + _REST)
_BELOW = re.compile(r"(<(?:批次文件夹|图库根目录)\d+>|<用户目录>)((?:\\\\|\\|/)" + _REST + ")")
_LONG = re.compile(r"\\{2,}\?\\+(?:UNC(\\+))?")           # \\?\C:\... and \\?\UNC\server\..., as long_path makes them
_TITLE = re.compile(r"(?<=(?:识别|分组) )[^\"\r\n]{1,300}?(?= \(batch\b|\")")
_EXCLUDED = re.compile(r"(?<=root\(s\), exclude )\[.*\]")    # written by early test versions
_END = r"(?=[\\/\"'<>|:*?\r\n]| -> |\)?$)"                 # a known path ends here, it is not the start of a longer name
# A batch id (batches.batch_id: at most 40 characters and a hash). The lengths are bounded: without a limit a long
# Chinese text would take minutes.
_ID = r"[\w\-.()]{1,40}-[0-9a-f]{6}\b"
_BATCHES = (re.compile(r"(?:(?<=batch )|(?<=/b/)|(?<=/batches/)|(?<=\\batches\\)|(?<=\\batches\\\\))" + _ID),
            re.compile(_ID))                             # anywhere, when there is Chinese in it
_HASH = re.compile(r"-[0-9a-f]{6}\b")


def _anonymizer(ctx, enabled: bool):
    if not enabled:
        return lambda s: s
    known: dict[str, str] = {}              # paths
    names: dict[str, str] = {}              # batch ids and folder names in running text
    titles: dict[str, str] = {}             # folder names as they are in the job titles
    for i, b in enumerate(_safe(lambda: ctx.batches.list(), []) or [], 1):
        if isinstance(b, dict) and b.get("folder"):
            known[b["folder"].rstrip("\\/")] = titles_to = f"<批次文件夹{i}>"        # "E:\\" -> "E:"
            name = os.path.basename(os.path.normpath(b["folder"]))
            titles[name] = titles_to
            if len(name) >= 3 and _CJK.search(name):
                names[name] = titles_to
            if b.get("batch_id"):
                names[b["batch_id"]] = f"<批次{i}>"
    lib = _safe(lambda: ctx.library.config(), {}) or {}
    for i, r in enumerate(lib.get("roots") or [], 1):
        known[r.rstrip("\\/")] = f"<图库根目录{i}>"
    known[str(ctx.paths.root)] = "<数据目录>"
    home = str(Path.home())
    known[home] = "<用户目录>"
    user = os.environ.get("USERNAME") or ""
    variants = {}
    for k, v in known.items():
        if k:
            variants[k] = v
            variants[k.replace("\\", "\\\\")] = v   # JSON-escaped form
            variants[k.replace("\\", "/")] = v
    longest = lambda kv: -len(kv[0])  # noqa: E731
    paths = [(k, v, re.compile(re.escape(k) + _END, re.M)) for k, v in sorted(variants.items(), key=longest)]
    ordered = sorted(names.items(), key=longest)

    def mark(kind: str, m) -> str:
        return f"<{kind}#{hashlib.sha1(m.group(0).encode('utf-8')).hexdigest()[:6]}>"

    def path(m, v: str) -> str:         # "E:" is no drive in "NAME:" (checked here: much faster than in the pattern)
        before = m.string[m.start() - 1:m.start()]
        return m.group(0) if before.isascii() and before.isalpha() else v

    def below(m) -> str:                # sub-folders can carry names too; a program file or our own data is of use
        if m.group(1) == "<用户目录>" and re.search(r"AppData|\.(?:py|exe|dll|pyd)\b", m.group(2)):
            return m.group(0)
        return m.group(1) + "\\" + mark("路径", m)

    def anon(text: str) -> str:
        text = _LONG.sub(lambda m: (m.group(1) or "") * 2, text)
        text = _EXCLUDED.sub("[…]", text)
        text = _TITLE.sub(lambda m: titles.get(m.group(0)) or mark("批次", m), text)
        for k, v, pattern in paths:
            if k in text:
                text = pattern.sub(lambda m, v=v: path(m, v), text)
        text = _BELOW.sub(below, text)
        text = _PATHS.sub(lambda m: mark("路径", m), text)
        for k, v in ordered:            # after the paths: a longer name that begins like this one is gone by now
            text = text.replace(k, v)
        lines = text.split("\n")
        for i, line in enumerate(lines):        # batches that are deleted by now
            if _HASH.search(line):
                line = _BATCHES[0].sub(lambda m: mark("批次", m), line)
                lines[i] = _BATCHES[1].sub(lambda m: mark("批次", m) if _CJK.search(m.group(0)) else m.group(0), line)
        text = "\n".join(lines)
        if len(user) >= 3:
            text = text.replace(user, "<用户名>")
        return text

    return anon


def write_diagnostics(ctx, anonymize: bool = True) -> Path:
    """Zip logs, versions, hardware, config (no secrets) and status into <data>/diag. No photos."""
    anon = _anonymizer(ctx, anonymize)
    clean = lambda s: anon(logs.redact(s))  # noqa: E731
    ctx.paths.diag.mkdir(parents=True, exist_ok=True)
    out = ctx.paths.diag / f"diag-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    info = {
        "app_version": __version__, "python": sys.version, "platform": platform.platform(),
        "frozen": bool(getattr(sys, "frozen", False)), "mode": ctx.mode,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    sections = {
        "version.json": info,
        "config.json": _safe(lambda: ctx.config.data(), {}),
        "secrets_status.json": {k: {"set": v.get("set"), "source": v.get("source")}
                                for k, v in (_safe(lambda: ctx.secrets.status(), {}) or {}).items()},
        "status.json": _safe(lambda: status_dict(ctx), {}),
        "jobs.json": [j.to_dict() for j in ctx.jobs.list()],
        "hardware.json": _safe(lambda: hardware_dict(), {"error": "unavailable"}),
        "runtime.json": _safe(lambda: ctx.runtime.status(), {}),
        "models.json": _safe(lambda: ctx.models.list(), []),
    }
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, obj in sections.items():
            zf.writestr(name, clean(json.dumps(obj, ensure_ascii=False, indent=1, default=str)))
        for f in sorted(ctx.paths.logs.glob("*.log*")):
            try:
                with io.open(f, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()[-5_000_000:]
            except OSError:
                continue
            zf.writestr(f"logs/{f.name}", clean(text))
    log.info("diagnostics written to %s", out)
    return out
