"""Mock backend for developing and checking the UI pages without the real modules (owner E).

    .venv-build\\Scripts\\python.exe tests\\ui_mock_server.py [--port 8790] [--fail api|all] [--fresh]

Serves src/florasort/ui exactly like the real server (/, /<page>.html, /static/<file>,
/b/<id>/ for the review page) and answers every SPEC section 7 endpoint from in-memory fake data.
Background jobs advance with wall-clock time so progress panels can be watched.

--fail api   every /api/* call (except the heartbeat) returns HTTP 500, to check that pages degrade
--fail all   the review routes (/b/<id>/...) fail too
--fresh      first-run state: wizard_done=false, no keys, no batches, no model

Binds 127.0.0.1 only. It never touches photos: review thumbnails are read-only copies served from the
old plant-id run folder when present, otherwise generated. Not a security model for anything.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from florasort.llm_vendors import KEY_NAMES, VENDORS  # noqa: E402  (plain data)

UI = ROOT / "src" / "florasort" / "ui"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ui"
OLD_THUMBS = Path(os.environ.get("PBI_MOCK_THUMBS") or FIXTURES / "thumbs")
CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
          ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon"}
BATCH_A = "2021-8-30-a1b2c3"
BATCH_B = "unidentified-9f8e7d"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ---- fake data ------------------------------------------------------------------------------------
def augment_results(raw: dict, batch_id: str) -> dict:
    """Old results.json (schema 1) -> schema 2 shape with the new per-group/per-candidate fields."""
    r = copy.deepcopy(raw)
    r.update(schema=2, app_version="1.0", batch_id=batch_id, incomplete=batch_id == BATCH_B,
             settings={"checklist_id": "yunkai-a3f0", "checklist_name": "云开山标本记录", "project": r.get("project"),
                       "model_id": "bioclip-2", "layer_id": None, "botclip_mode": "uncertain",
                       "grouping": {"level": "normal", "gap_s": 300, "max_n": 30, "similarity": "bioclip"}})
    pend_pn, pend_bc = [], []
    for g in r["groups"]:
        gid = g["id"]
        g["calibrated"] = gid % 5 != 0
        g["status"] = {"plantnet": "pending" if gid % 11 == 0 else "done", "bioclip": "done",
                       "botclip": "pending" if gid % 7 == 0 else "off"}
        g["errors"] = {"plantnet": "", "botclip": ""}
        if g["status"]["plantnet"] == "pending":
            pend_pn.append(gid)
        if g["status"]["botclip"] == "pending":
            pend_bc.append(gid)
        for i, c in enumerate(g["candidates"]):
            c.setdefault("cn_source", "checklist" if i == 0 else "plantnet")
            c["in_checklist"] = i != 2
        for p in g["photos"]:
            p.setdefault("fp", hashlib.sha1(p["path"].encode()).hexdigest()[:20])
    r["pending"] = {"plantnet": pend_pn, "baidu": [], "botclip": pend_bc}
    return r


def summary_of(results: dict, decisions: dict, name: str) -> dict:
    conf = {k: sum(g["confidence"] == k for g in results["groups"]) for k in ("高", "中", "低")}
    return {"batch_id": results["batch_id"], "name": name, "folder": results["folder"].replace("/", "\\"),
            "created": "2026-10-28T20:02:00", "updated": "2026-11-18T10:20:00", "groups": len(results["groups"]),
            "conf": conf, "moved": sum(1 for d in decisions.values() if d.get("applied")),
            "pending": {k: len(v) for k, v in results["pending"].items()}, "incomplete": results["incomplete"],
            "settings": results["settings"]}


MODELS = [
    {"id": "bioclip-1", "title": "BioCLIP（2024，ViT-B/16）", "short_title": "BioCLIP（2024）", "year": 2024, "arch": "ViT-B/16",
     "dim": 512, "download_mb": 1385, "disk_mb": 682, "requires": {"ram_gb": 8, "vram_gb": 2, "disk_gb": 1.6},
     "minimum": {"ram_gb": 6, "vram_gb": 0}, "cpu_ok": True, "n_plants": 108977,
     "speed_note": "估计：GPU 约 60 张/秒；CPU 约 0.2 秒/张", "summary": "低配电脑推荐；只覆盖约 10.9 万种植物。",
     "calibrated": False, "experimental": False, "license": "MIT", "homepage": "https://huggingface.co/imageomics/bioclip",
     "citation": "Stevens S. et al. BioCLIP: A Vision Foundation Model for the Tree of Life. CVPR 2024."},
    {"id": "bioclip-2", "title": "BioCLIP 2（2025，ViT-L/14）", "short_title": "BioCLIP 2", "year": 2025, "arch": "ViT-L/14",
     "dim": 768, "download_mb": 4260, "disk_mb": 2160, "requires": {"ram_gb": 12, "vram_gb": 6, "disk_gb": 5.1},
     "minimum": {"ram_gb": 8, "vram_gb": 4}, "cpu_ok": True, "n_plants": 350398,
     "speed_note": "RTX 4060 笔记本实测约 25 张/秒；笔记本 CPU 实测约 0.5 秒/张", "summary": "稳妥的默认选择：体积约为 BioCLIP 2.5 的一半，6 GB 显存就够；融合参数已用本项目盲测校准。",
     "calibrated": True, "experimental": False, "default": True, "license": "MIT",
     "homepage": "https://huggingface.co/imageomics/bioclip-2",
     "citation": "Gu J. et al. BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning. NeurIPS 2025."},
    {"id": "bioclip-2.5", "title": "BioCLIP 2.5（2026，ViT-H/14）", "short_title": "BioCLIP 2.5", "year": 2026, "arch": "ViT-H/14",
     "dim": 1024, "download_mb": 6947, "disk_mb": 4458, "requires": {"ram_gb": 16, "vram_gb": 8, "disk_gb": 7.5},
     "minimum": {"ram_gb": 12, "vram_gb": 6}, "cpu_ok": False, "n_plants": 348987,
     "speed_note": "估计：RTX 4060 约 8 张/秒；不建议 CPU", "summary": "实验性：精度可能更高，但未校准，需要大显存。",
     "calibrated": False, "experimental": True, "license": "MIT",
     "homepage": "https://huggingface.co/imageomics/bioclip-2.5-vith14", "citation": "Imageomics. BioCLIP 2.5 (ViT-H/14). 2026."},
]

STAGES = {
    "batch": [("scan", "扫描照片", 37), ("embed", "计算图像特征", 37), ("group", "分组", 1), ("identify", "识别", 14),
              ("botclip", "Bot.CLIP 补查", None), ("names", "补全中文名", None)],
    "model_install": [("download", "下载模型文件", 4_466_000_000), ("subset", "切出植物子集", 3), ("verify", "加载自检", 1)],
    "runtime_install": [("uv", "下载 uv", 1), ("python", "安装 Python 3.12", 1), ("venv", "创建虚拟环境", 1),
                        ("download", "下载 torch", 2_900_000_000), ("pip", "安装依赖", 1), ("smoke", "冒烟测试", 1)],
    "runtime_test": [("hello", "启动 worker", 1), ("load", "加载模型", 1), ("embed", "编码样图", 1)],
    "library_scan": [("scan", "扫描图库", 4700)],
    "library_embed": [("embed", "计算图库特征", 4560)],
    "layer_build": [("embed", "准备特征", 980), ("build", "生成原型", 1)],
    "checklist_taxonclean": [("match", "TaxonClean 校对", 1076)],
}
RESULTS = {
    "runtime_test": {"device": "cuda", "load_s": 7.9, "img_s": 0.04, "top1": "Cymbidium ensifolium"},
}


class FakeJob:
    seq = 0

    def __init__(self, kind: str, title: str, meta: dict | None = None, duration: float = 9.0, on_done=None):
        FakeJob.seq += 1
        self.id = f"j{FakeJob.seq}"
        self.kind, self.title, self.meta = kind, title, meta or {}
        self.t0 = time.time()
        self.duration = duration
        self.cancelled_at: float | None = None
        self.on_done = on_done
        self.finished = False
        self.lane = {"model_install": "download", "runtime_install": "download"}.get(kind, "compute")

    def frac(self) -> float:
        end = self.cancelled_at or time.time()
        return min(1.0, (end - self.t0) / self.duration)

    def state(self) -> str:
        if self.cancelled_at:
            return "cancelled"
        if self.frac() >= 1:
            if not self.finished:
                self.finished = True
                if self.on_done:
                    self.on_done(self)
            return "done"
        return "running"

    def to_dict(self) -> dict:
        state = self.state()
        stages = STAGES.get(self.kind, [("work", "处理", 10)])
        f = self.frac() * len(stages)
        out, cur = [], stages[-1][0]
        for i, (key, label, total) in enumerate(stages):
            part = max(0.0, min(1.0, f - i))
            if 0 < part < 1 or (part == 0 and i == int(f) and state == "running"):
                cur = key if state == "running" else cur
            done = int((total or 0) * part) if total else (1 if part >= 1 else 0)
            out.append({"key": key, "label": label, "done": done, "total": total})
        if state == "running":
            cur = stages[min(int(f), len(stages) - 1)][0]
        warnings = ["DSC_0911.JPG 只在云端，已跳过"] if self.kind == "batch" and self.frac() > 0.3 else []
        msg = {"batch": "#12 Ficus hirta 粗叶榕（高）", "model_install": "open_clip_model.safetensors",
               "library_scan": "兰科 Orchidaceae"}.get(self.kind, "")
        return {"id": self.id, "kind": self.kind, "title": self.title, "lane": self.lane, "state": state,
                "stage": cur, "stages": out, "message": msg if state == "running" else "",
                "eta_s": max(0, int(self.duration - (time.time() - self.t0))) if state == "running" else None,
                "warnings": warnings, "result": RESULTS.get(self.kind, self.meta.get("result")) if state == "done" else None,
                "error": None, "meta": self.meta, "created": now(), "started": now(),
                "finished": now() if state != "running" else None}


class MockState:
    def __init__(self, fresh: bool = False, fail: str = ""):
        self.lock = threading.RLock()
        self.fail = fail
        raw = json.loads((FIXTURES / "results.json").read_text(encoding="utf-8"))
        dec = json.loads((FIXTURES / "decisions.json").read_text(encoding="utf-8"))
        self.results = {BATCH_A: augment_results(raw, BATCH_A), BATCH_B: augment_results(raw, BATCH_B)}
        self.results[BATCH_B]["folder"] = r"D:\照片\植物归档\0 未鉴定"
        self.decisions = {BATCH_A: dec, BATCH_B: {}}
        self.names = {BATCH_A: "2021-8-30", BATCH_B: "0 未鉴定"}
        self.jobs: dict[str, FakeJob] = {}
        self.settings = {
            "schema": 1, "wizard_done": not fresh, "ui": {"mode": "window", "auto_exit_s": 90},
            "plantnet": {"project": "k-china", "nb_results": 3, "lang": "zh", "concurrency": 2},
            "bioclip": {"enabled": True, "active_model": None if fresh else "bioclip-2", "device": "auto",
                        "precision": "fp16", "python_exe": None, "idle_unload_min": 10, "batch_size": 16},
            "baidu": {"enabled": True, "photos_per_group": 2},
            "botai": {"clip_mode": "fallback", "clip_photos_per_group": 2, "taxonclean": True},
            "grouping": {"level": "normal", "gap_s": 300, "max_n": 30},
            "fusion": {"weights": {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0, "learned": 3.0, "baidu": 1.0, "botclip": 1.0},
                       "per_source": 3},
            "llm": {"mode": "off", "provider": "agy", "model": "", "effort": "low", "base_url": "", "region": "",
                    "photos_per_group": 3, "workers": 2, "timeout_s": 300},
            "names": {"gbif_online": True, "inat_zh": True, "remote_cn_budget": 150},
            "filing": {"folder_pattern": "{accepted} {cn}"},
            "network": {"proxy": "system", "proxy_url": "", "timeout_s": 60,
                        "hf_endpoints": ["https://hf-mirror.com", "https://huggingface.co"],
                        "pypi_index": "https://mirrors.aliyun.com/pypi/simple/",
                        "python_mirror": "https://registry.npmmirror.com/-/binary/python-build-standalone"},
            "paths": {"models_dir": None, "runtime_dir": None}, "default_checklist": None if fresh else "yunkai-a3f0",
            "photo_exts": [".jpg", ".jpeg", ".png", ".heic", ".heif"]}
        self.secrets = {"plantnet_api_key": {"set": not fresh, "last4": "" if fresh else "c024", "source": "" if fresh else "dpapi"},
                        **{k: {"set": False, "last4": "", "source": ""} for k in ("baidu_api_key", "baidu_secret_key")},
                        "botai_api_key": {"set": not fresh, "last4": "" if fresh else "9a1f", "source": "" if fresh else "env"},
                        **{k: {"set": False, "last4": "", "source": ""} for k in KEY_NAMES}}
        self.checklists = [] if fresh else [
            {"id": "yunkai-a3f0", "name": "云开山标本记录", "species": 1076, "created": "2026-11-01T09:00:00", "is_default": True},
            {"id": "coastal-7c21", "name": "滨海植物名录", "species": 1650, "created": "2026-11-03T15:30:00", "is_default": False}]
        self.library = {"roots": [] if fresh else [r"D:\照片\植物归档"], "exclude": ["0 未鉴定"],
                        "archive_root": None if fresh else r"D:\照片\植物归档",
                        "scanned": None if fresh else "2026-11-17T21:00:00", "photos": 0 if fresh else 4560,
                        "species": 0 if fresh else 980, "n_unlabeled": 0 if fresh else 100,
                        "unparsed_dirs": [] if fresh else [r"D:\照片\植物归档\兰科 Orchidaceae\待查 2020",
                                                           r"D:\照片\植物归档\蕨类\某某待查"],
                        "embedded": {} if fresh else {"bioclip-2": 4321}}
        self.layers = [] if fresh else [
            {"id": "yunkai-2021-1a2b", "name": "云开山 2021", "kind": "prototype", "model_id": "bioclip-2", "dim": 768,
             "n_species": 258, "n_photos": 1074, "threshold": 0.98, "weight": 3.0, "created": "2026-11-10T12:00:00", "compatible": True},
            {"id": "old-v1-9z8y", "name": "旧模型的层", "kind": "linear", "model_id": "bioclip-1", "dim": 512,
             "n_species": 120, "n_photos": 600, "threshold": 0.9, "weight": 2.0, "created": "2026-10-01T12:00:00", "compatible": False}]
        self.model_state = {"bioclip-1": "not_installed", "bioclip-2": "not_installed" if fresh else "installed",
                            "bioclip-2.5": "partial"}
        self.runtime = ({"state": "none", "source": None, "python": "", "torch": "", "cuda": False, "device_name": "",
                         "variant": "", "error": ""} if fresh else
                        {"state": "ready", "source": "config", "python": r"C:\Users\me\plant-id\.venv\Scripts\python.exe",
                         "torch": "2.11.0+cu128", "cuda": True, "device_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
                         "variant": "cu128", "error": ""})
        self.quota = {"remaining": None if fresh else 463, "as_of": None if fresh else "2026-11-18T10:20:00", "clip_used": 12}

    # -- helpers --------------------------------------------------------------------------------
    def batches(self) -> list[dict]:
        out = []
        for bid, res in self.results.items():
            s = summary_of(res, self.decisions.get(bid, {}), self.names[bid])
            job = next((j for j in self.jobs.values() if j.meta.get("batch_id") == bid and j.state() == "running"), None)
            s["job_id"] = job.id if job else None
            out.append(s)
        return out

    def submit(self, kind, title, meta=None, duration=9.0, on_done=None) -> FakeJob:
        job = FakeJob(kind, title, meta, duration, on_done)
        self.jobs[job.id] = job
        return job

    def active_jobs(self) -> list[FakeJob]:
        return [j for j in self.jobs.values() if j.state() == "running"]

    def models_payload(self) -> dict:
        active = self.settings["bioclip"]["active_model"]
        models = []
        for m in MODELS:
            st = self.model_state[m["id"]]
            job = next((j for j in self.active_jobs() if j.kind == "model_install" and j.meta.get("model_id") == m["id"]), None)
            models.append(dict(m, state="installing" if job else st, job_id=job.id if job else None,
                               installed_at="2026-11-18T11:00:00" if st == "installed" else None, active=m["id"] == active))
        return {"active": active, "recommended": "bioclip-2", "hardware": self.hardware(), "runtime": self.runtime,
                "models": models}

    @staticmethod
    def hardware() -> dict:
        return {"gpus": [{"name": "NVIDIA GeForce RTX 4060 Laptop GPU", "vram_mb": 8188, "driver": "591.44", "vendor": "nvidia"}],
                "ram_mb": 32420, "cpus": 16, "disk_free_mb": 412000,
                "recommend": {"model_id": "bioclip-2", "runtime_variant": "cu128",
                              "notes": ["显存 ≥ 8 GB：可试 BioCLIP 2.5（实验性）", "驱动 591 ≥ 570，可用 CUDA 12.8 运行时"]}}

    def baidu(self) -> bool:
        return self.secrets["baidu_api_key"]["set"] and self.secrets["baidu_secret_key"]["set"]

    def status(self) -> dict:
        rt = self.runtime
        active = self.settings["bioclip"]["active_model"]
        return {"app": "FloraSort", "version": "1.0", "pid": 1234, "mode": "window",
                "data_dir": r"C:\Users\me\AppData\Local\FloraSort", "wizard_done": self.settings["wizard_done"],
                "plantnet": {"configured": self.secrets["plantnet_api_key"]["set"], "remaining": self.quota["remaining"],
                             "as_of": self.quota["as_of"]},
                "baidu": {"configured": self.baidu(), "used": 57, "refused": None},
                "botai": {"configured": self.secrets["botai_api_key"]["set"], "clip_used_today": self.quota["clip_used"],
                          "clip_limit": 100, "clip_exhausted": False},
                "bioclip": {"runtime": rt["state"], "active_model": active,
                            "installed": [k for k, v in self.model_state.items() if v == "installed"],
                            "worker": "ready" if active and rt["state"] == "ready" else "stopped",
                            "device": "cuda" if rt.get("cuda") else None, "device_name": rt.get("device_name"),
                            "enabled": self.settings["bioclip"]["enabled"],
                            "available": rt["state"] == "ready" and bool(active) and self.settings["bioclip"]["enabled"]},
                "llm": {"provider": "agy", "kind": "cli", "label": "Antigravity CLI", "model": "gemini-helium-low",
                        "available": True, "reason": "", "mode": "off"},
                "wcvp": True, "library": {"photos": self.library["photos"], "species": self.library["species"]},
                "jobs": {"active": len(self.active_jobs())}, "unavailable": {}}


def deep_merge(base: dict, patch: dict) -> dict:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        elif k in base:
            base[k] = v
    return base


class ApiErr(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# ---- HTTP handler -------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "PBIMock/1.0"
    S: MockState

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    # -- plumbing -----------------------------------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
        # Answering before reading the request body makes Windows reset the connection (the client
        # then sees ConnectionAbortedError instead of the response); drain it first, like the server.
        if not getattr(self, "_drained", False):
            self._body()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), CTYPES[".json"])

    def _body(self) -> bytes:
        if getattr(self, "_drained", False):
            return b""
        self._drained = True
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def _jbody(self) -> dict:
        data = self._body()
        try:
            obj = json.loads(data.decode("utf-8")) if data.strip() else {}
        except ValueError:
            raise ApiErr(400, "BAD_INPUT", "请求体不是有效的 JSON") from None
        return obj if isinstance(obj, dict) else {}

    def _file(self, path: Path):
        if not path.is_file():
            self._send(404, b"404", "text/plain; charset=utf-8")
            return
        self._send(200, path.read_bytes(), CTYPES.get(path.suffix.lower(), "application/octet-stream"))

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_PATCH(self):
        self._dispatch("PATCH")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method: str):
        self._drained = False                     # one handler instance serves a keep-alive connection
        url = urlparse(self.path)
        path = unquote(url.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if method != "GET" and self.headers.get("X-PBI") != "1":
                raise ApiErr(403, "FORBIDDEN", "请求缺少 X-PBI 头")
            if path.startswith("/api/"):
                if self.S.fail and path != "/api/heartbeat":
                    raise ApiErr(500, "INTERNAL", "模拟的服务器错误（--fail）")
                with self.S.lock:
                    return self._api(method, path, q)
            if path.startswith("/b/"):
                if self.S.fail == "all":
                    self._send(500, b"500", "text/plain; charset=utf-8")
                    return
                return self._review(method, path, q)
            if method == "GET":
                if path == "/":
                    return self._file(UI / "index.html")
                m = re.fullmatch(r"/([a-z0-9_-]{1,40})\.html", path)
                if m:
                    return self._file(UI / f"{m.group(1)}.html")
                m = re.fullmatch(r"/static/([A-Za-z0-9_.-]{1,80})", path)
                if m and ".." not in m.group(1):
                    return self._file(UI / m.group(1))
            self._send(404, "404 找不到该资源".encode("utf-8"), "text/plain; charset=utf-8")
        except ApiErr as e:
            self._json({"error": {"code": e.code, "message": e.message, "detail": ""}}, e.status)

    # -- review routes (old review_server contract) --------------------------------------------------
    def _review(self, method: str, path: str, q: dict):
        m = re.fullmatch(r"/b/([^/]+)(/.*)?", path)
        bid = m.group(1) if m else ""
        rest = (m.group(2) or "") if m else ""
        S = self.S
        if bid not in S.results:
            self._send(404, b"404", "text/plain; charset=utf-8")
            return
        if rest == "":
            self._send(301, b"", "text/plain", {"Location": f"/b/{bid}/"})
            return
        res = S.results[bid]
        if method == "GET":
            if rest == "/":
                return self._file(UI / "review.html")
            if rest == "/results.json":
                return self._json(res)
            if rest == "/decisions.json":
                return self._json(S.decisions[bid])
            t = re.fullmatch(r"/thumbs/([0-9a-f]{16}\.jpg)", rest)
            if t:
                return self._thumb(t.group(1))
            if rest == "/photo":
                try:
                    g = next(x for x in res["groups"] if x["id"] == int(q.get("g", "-1")))
                    p = g["photos"][int(q.get("i", "-1"))]
                except (StopIteration, ValueError, IndexError):
                    self._send(404, b"404", "text/plain")
                    return
                return self._thumb(p["thumb"].split("/")[-1])
        if method == "POST":
            body = self._jbody()
            dec = S.decisions[bid]
            if rest == "/save":
                for gid, d in body.items():
                    cur = dec.get(gid) or {}
                    if not cur.get("applied"):
                        dec[gid] = {**d, **{k: cur[k] for k in ("deleted", "gone") if k in cur}}
                return self._json({"ok": True, "decisions": dec})
            if rest == "/apply":
                gid = str(body.get("gid"))
                d = dict(body.get("decision") or {})
                if not d.get("sci"):
                    return self._json({"ok": False, "error": "没有选定物种"})
                g = next((x for x in res["groups"] if str(x["id"]) == gid), None)
                if g is None:
                    return self._json({"ok": False, "error": "找不到该组"})
                folder = res["folder"].replace("/", "\\")
                dest = f"{folder}\\{d['sci']} {d.get('cn') or ''}".rstrip()
                d["applied"] = time.strftime("%Y-%m-%d %H:%M:%S")
                d["moved"] = [[p["path"], dest + "\\" + p["path"].replace("/", "\\").split("\\")[-1]]
                              for p in g["photos"] if p["path"] not in [*(d.get("exclude") or []), *(d.get("deleted") or [])]]
                dec[gid] = d
                return self._json({"ok": True, "decision": d})
            if rest == "/delete":
                gid, path = str(body.get("gid")), body.get("path")
                g = next((x for x in res["groups"] if str(x["id"]) == gid), None)
                if g is None or path not in [p["path"] for p in g["photos"]]:
                    return self._json({"ok": False, "error": "这一组里没有这张照片"})
                d = dec.setdefault(gid, {})
                d["deleted"] = [*(d.get("deleted") or []), path]
                if len(d["deleted"]) == len(g["photos"]):
                    d["gone"] = True
                return self._json({"ok": True, "decision": d, "where": "bin"})
            if rest == "/undo":
                gid = str(body.get("gid"))
                d = dict(dec.get(gid) or {})
                d.pop("applied", None)
                d.pop("moved", None)
                dec[gid] = d
                return self._json({"ok": True, "decision": d})
        self._send(404, b"404", "text/plain")

    def _thumb(self, name: str):
        f = OLD_THUMBS / name
        if f.is_file():
            return self._send(200, f.read_bytes(), "image/jpeg")
        try:
            from PIL import Image
            h = hashlib.sha1(name.encode()).digest()
            img = Image.new("RGB", (160, 120), (60 + h[0] % 120, 90 + h[1] % 120, 60 + h[2] % 100))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=70)
            return self._send(200, buf.getvalue(), "image/jpeg")
        except ImportError:
            svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120"><rect width="160" height="120" fill="#8a9"/></svg>'
            return self._send(200, svg, "image/svg+xml")

    # -- API ----------------------------------------------------------------------------------------
    def _api(self, method: str, path: str, q: dict):  # noqa: C901 - a flat routing table is clearest here
        S = self.S
        seg = path.strip("/").split("/")[1:]   # after "api"
        key = (method, "/".join(seg))
        if key == ("GET", "status"):
            return self._json(S.status())
        if key == ("GET", "hardware"):
            return self._json(S.hardware())
        if key == ("POST", "dialog/folder"):
            self._jbody()
            return self._json({"path": r"D:\照片\野外调查\图片资料\2021.8.26-31 云开山（张三）\2021-8-30"})
        if key in (("POST", "open"), ("POST", "heartbeat"), ("POST", "quit"), ("POST", "system/focus")):
            self._body()
            return self._json({})
        if key == ("POST", "diagnostics"):
            self._jbody()
            return self._json({"path": r"C:\Users\me\AppData\Local\FloraSort\diag\diag-20261118-1530.zip"})
        if key == ("GET", "settings"):
            return self._json(S.settings)
        if key == ("PATCH", "settings"):
            patch = self._jbody()
            g = (patch.get("grouping") or {})
            if "max_n" in g and not 1 <= float(g["max_n"]) <= 100:
                raise ApiErr(400, "BAD_INPUT", "设置项 grouping.max_n 无效：应在 1 到 100 之间")
            return self._json(deep_merge(S.settings, patch))
        if key == ("GET", "llm/providers"):
            return self._json({"providers": [{"id": v.id, "kind": v.kind, "label": v.label, "short": v.short, "models": [m for m in v.models if m],
                                              "default_model": v.default_model, "key_name": v.key_name, "key_url": v.key_url,
                                              "base_url": v.base_url, "effort": v.effort, "note": v.note,
                                              "installed": (v.id == "agy") if v.kind == "cli" else None} for v in VENDORS.values()]})
        if key == ("POST", "llm/test"):
            trial = self._jbody().get("trial")
            time.sleep(0.6)
            return self._json({"ok": True, "message": "能看图，也按格式回答（3 秒）"} if trial else
                              {"ok": True, "message": "可用", "models": ["model-a", "model-b"]})
        if seg and seg[0] == "secrets":
            return self._secrets(method, seg)
        if seg and seg[0] == "jobs":
            if key == ("GET", "jobs"):
                jobs = S.active_jobs() if q.get("active") == "1" else list(S.jobs.values())
                return self._json([j.to_dict() for j in jobs][-50:])
            job = S.jobs.get(seg[1]) if len(seg) > 1 else None
            if job is None:
                raise ApiErr(404, "NOT_FOUND", "找不到该任务")
            if len(seg) == 2 and method == "GET":
                return self._json(job.to_dict())
            if len(seg) == 3 and seg[2] == "cancel" and method == "POST":
                self._body()
                if job.state() == "running":
                    job.cancelled_at = time.time()
                return self._json({"ok": True})
        if seg and seg[0] == "batches":
            return self._batches(method, seg)
        if seg and seg[0] == "checklists":
            return self._checklists(method, seg)
        if seg and seg[0] == "library":
            return self._library(method, seg)
        if seg and seg[0] == "layers":
            return self._layers(method, seg)
        if seg and seg[0] in ("models", "runtime"):
            return self._models(method, seg)
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")

    def _secrets(self, method, seg):
        S = self.S
        if len(seg) == 1 and method == "GET":
            return self._json(S.secrets)
        name = seg[1] if len(seg) > 1 else ""
        if name not in S.secrets:
            raise ApiErr(404, "NOT_FOUND", f"未知的密钥：{name}")
        if len(seg) == 2 and method == "PUT":
            value = str(self._jbody().get("value") or "")
            S.secrets[name] = {"set": bool(value), "last4": value[-4:], "source": "dpapi" if value else ""}
            return self._json(S.secrets[name])
        if len(seg) == 2 and method == "DELETE":
            S.secrets[name] = {"set": False, "last4": "", "source": ""}
            return self._json(S.secrets[name])
        if len(seg) == 3 and seg[2] == "test" and method == "POST":
            value = self._jbody().get("value")
            time.sleep(0.6)
            if value is None and not S.secrets[name]["set"]:
                return self._json({"ok": False, "code": "NO_KEY", "message": "还没有保存这个 key"})
            if value is not None and len(str(value)) < 8:
                return self._json({"ok": False, "code": "PLANTNET_AUTH" if name.startswith("plantnet") else "BOTAI_AUTH",
                                   "message": "Key 无效（服务器返回 401）"})
            if name == "plantnet_api_key":
                return self._json({"ok": True, "message": "Key 有效",
                                   "projects": [{"id": "k-china", "title": "China"}, {"id": "all", "title": "World flora"},
                                                {"id": "k-southeastern-asia", "title": "Southeastern Asia"}]})
            return self._json({"ok": True, "message": "Key 有效（TaxonClean 可用）"})
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")

    def _batches(self, method, seg):
        S = self.S
        if seg == ["batches"] and method == "GET":
            return self._json(S.batches())
        if seg == ["batches", "preview"] and method == "POST":
            folder = str(self._jbody().get("folder") or "")
            exists = not folder.lower().startswith("x:")
            bid = next((b for b, r in S.results.items() if r["folder"].replace("/", "\\") == folder.replace("/", "\\")),
                       re.sub(r"[^\w\-.()\u4e00-\u9fff]", "_", folder.replace("/", "\\").split("\\")[-1])[:40] + "-c0ffee")
            return self._json({"folder": folder, "exists": exists, "batch_id": bid, "writable": True,
                               "photos": 214 if exists else 0, "new_photos": 37 if exists else 0, "heic": 3, "no_exif": 2,
                               "cloud_only": 1, "date_range": ["2021-08-30 09:12:03", "2021-08-30 16:40:11"],
                               "est_groups": 14, "plantnet": {"calls": 14, "remaining": S.quota["remaining"], "configured": S.secrets["plantnet_api_key"]["set"]},
                               "baidu": {"calls": 28 if S.baidu() else 0, "configured": S.baidu()},
                               "botclip": {"calls": 28, "calls_existing": 12, "remaining": 100 - S.quota["clip_used"],
                                           "configured": S.secrets["botai_api_key"]["set"]},
                               "bioclip": {"available": S.runtime["state"] == "ready" and bool(S.settings["bioclip"]["active_model"]),
                                           "model_id": S.settings["bioclip"]["active_model"],
                                           "reason": "" if S.runtime["state"] == "ready" else "还没有安装 BioCLIP 运行时"},
                               "warnings": ["2 张照片没有拍摄时间，按文件修改时间排序"]})
        if seg == ["batches"] and method == "POST":
            body = self._jbody()
            folder = str(body.get("folder") or "")
            bid = re.sub(r"[^\w\-.()\u4e00-\u9fff]", "_", folder.replace("/", "\\").split("\\")[-1])[:40] + "-c0ffee"
            if bid not in S.results:
                res = copy.deepcopy(S.results[BATCH_A])
                res.update(batch_id=bid, folder=folder, incomplete=True)
                S.results[bid] = res
                S.decisions[bid] = {}
                S.names[bid] = folder.replace("/", "\\").split("\\")[-1]
            job = S.submit("batch", f"识别 {S.names[bid]}", {"batch_id": bid}, 14,
                           lambda j: S.results[bid].update(incomplete=False))
            job.meta["result"] = {"batch_id": bid, "groups_added": 14, "groups_refreshed": 0, "pending": {"plantnet": 0, "baidu": 0, "botclip": 0, "llm": 0}}
            return self._json({"batch_id": bid, "job_id": job.id}, 202)
        bid = seg[1] if len(seg) > 1 else ""
        if bid not in S.results:
            raise ApiErr(404, "NOT_FOUND", "找不到该批次")
        if len(seg) == 2 and method == "GET":
            return self._json(next(b for b in S.batches() if b["batch_id"] == bid))
        if len(seg) == 2 and method == "DELETE":
            if any(j.meta.get("batch_id") == bid for j in S.active_jobs()):
                raise ApiErr(409, "BATCH_BUSY", "这个批次正在识别，请先取消任务")
            del S.results[bid]
            return self._json({})
        if len(seg) == 3 and seg[2] == "run" and method == "POST":
            body = self._jbody()
            if any(j.meta.get("batch_id") == bid for j in S.active_jobs()):
                raise ApiErr(409, "BATCH_BUSY", "这个批次已经在识别")
            job = S.submit("batch", f"识别 {S.names[bid]}", {"batch_id": bid}, 10)
            job.meta["result"] = {"batch_id": bid, "groups_added": 0 if body.get("retry") else 3,
                                  "groups_refreshed": 3 if body.get("retry") else 0, "pending": {"plantnet": 0, "baidu": 0, "botclip": 0, "llm": 0}}
            return self._json({"job_id": job.id})
        if len(seg) == 3 and seg[2] == "export" and method == "POST":
            kind = self._jbody().get("kind") or "groups"
            return self._json({"path": rf"C:\Users\me\AppData\Local\FloraSort\exports\{bid}-{kind}.csv"})
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")

    def _checklists(self, method, seg):
        S = self.S
        if seg == ["checklists"] and method == "GET":
            return self._json(S.checklists)
        if seg == ["checklists"] and method == "POST":
            data = self._body()
            fname = unquote(self.headers.get("X-Filename") or "list.txt")
            name = unquote(self.headers.get("X-Name") or "") or fname.rsplit(".", 1)[0]
            if not data:
                raise ApiErr(400, "BAD_INPUT", "文件是空的")
            cid = re.sub(r"[^\w\-]", "_", name)[:20] + "-" + hashlib.sha1(data).hexdigest()[:4]
            lines = data.decode("utf-8", "replace").splitlines()
            S.checklists.append({"id": cid, "name": name, "species": max(1, len(lines) - 3), "created": now(),
                                 "is_default": False})
            return self._json({"id": cid, "name": name, "source_file": "source." + fname.rsplit(".", 1)[-1],
                               "encoding": "utf-8-sig", "lines": len(lines), "species": max(1, len(lines) - 3),
                               "synonyms": [{"input": "Callerya reticulata", "accepted": "Wisteriopsis reticulata"},
                                            {"input": "Schefflera heptaphylla", "accepted": "Heptapleurum heptaphyllum"}],
                               "unresolved": [{"line": 17, "text": "某某待查 sp."}], "cn_only_resolved": 5,
                               "duplicates": 2, "not_in_wcvp": ["Ficus sp. nov."]})
        cid = seg[1] if len(seg) > 1 else ""
        item = next((c for c in S.checklists if c["id"] == cid), None)
        if item is None:
            raise ApiErr(404, "NOT_FOUND", "找不到该名录")
        if len(seg) == 2 and method == "GET":
            statuses = ["accepted"] * 6 + ["synonym", "cn_only", "not_in_wcvp", "unresolved"]
            entries = []
            for i in range(60):
                st = statuses[i % len(statuses)]
                entries.append({"line": i + 1, "raw": f"Ficus sp{i} 榕{i}", "sci": f"Ficus sp{i}" if st != "unresolved" else "",
                                "cn": f"榕{i}", "accepted": f"Ficus acc{i}" if st == "synonym" else (f"Ficus sp{i}" if st != "unresolved" else ""),
                                "family": "Moraceae", "status": st, "resolved_by": "WCVP" if st in ("accepted", "synonym") else ""})
            return self._json({"schema": 1, "id": cid, "name": item["name"], "created": item["created"],
                               "source_file": "source.txt", "encoding": "utf-8-sig", "entries": entries,
                               "stats": {"lines": 64, "species": 54, "synonyms": 6, "unresolved": 6, "duplicates": 3, "cn_only": 6}})
        if len(seg) == 2 and method == "PATCH":
            body = self._jbody()
            if body.get("name"):
                item["name"] = str(body["name"])
            if body.get("default") is True:
                for c in S.checklists:
                    c["is_default"] = c is item
            elif body.get("default") is False:
                item["is_default"] = False
            return self._json(item)
        if len(seg) == 2 and method == "DELETE":
            S.checklists.remove(item)
            return self._json({})
        if len(seg) == 3 and seg[2] == "taxonclean" and method == "POST":
            self._body()
            job = S.submit("checklist_taxonclean", f"TaxonClean 校对 {item['name']}", {"checklist_id": cid}, 6)
            job.meta["result"] = {"matched": 1070, "updated_cn": 34, "changed": 5}
            return self._json({"job_id": job.id})
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")

    def _library(self, method, seg):
        S = self.S
        if seg == ["library"] and method == "GET":
            return self._json(S.library)
        if seg == ["library"] and method == "PUT":
            body = self._jbody()
            roots = [r for r in body.get("roots") or [] if r]
            if any(not re.match(r"^[A-Za-z]:\\", r) for r in roots):
                raise ApiErr(400, "BAD_INPUT", "根目录必须是绝对路径")
            ar = body.get("archive_root")            # same contract as api_library: null = first root, "" = none
            S.library.update(roots=roots, exclude=body.get("exclude") or [],
                             archive_root=(roots[0] if roots else None) if ar is None else ar)
            return self._json(S.library)
        if seg == ["library", "scan"] and method == "POST":
            self._body()
            job = S.submit("library_scan", "扫描参考图库", {}, 6)
            job.meta["result"] = {"n_files": 4700, "photos": 4560, "species": 980}
            return self._json({"job_id": job.id})
        if seg == ["library", "embed"] and method == "POST":
            self._body()
            if not S.settings["bioclip"]["active_model"]:
                raise ApiErr(412, "MODEL_NOT_INSTALLED", "还没有可用的本地模型")
            job = S.submit("library_embed", "计算图库特征", {"model_id": S.settings["bioclip"]["active_model"]}, 8,
                           lambda j: S.library["embedded"].update({S.settings["bioclip"]["active_model"]: 4560}))
            return self._json({"job_id": job.id})
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")

    def _layers(self, method, seg):
        S = self.S
        if seg == ["layers"] and method == "GET":
            return self._json(S.layers)
        if seg == ["layers", "build"] and method == "POST":
            body = self._jbody()
            name = str(body.get("name") or "未命名")

            def done(_j, name=name, body=body):
                S.layers.append({"id": f"{name}-{len(S.layers)}", "name": name, "kind": "prototype", "model_id": "bioclip-2",
                                 "dim": 768, "n_species": 980, "n_photos": 4560, "threshold": body.get("threshold", 0.98),
                                 "weight": body.get("weight", 3.0), "created": now(), "compatible": True})
            job = S.submit("layer_build", f"生成学习层 {name}", {}, 6, done)
            return self._json({"job_id": job.id})
        if seg == ["layers", "import"] and method == "POST":
            data = self._body()
            fname = unquote(self.headers.get("X-Filename") or "layer.npz")
            if not fname.endswith(".npz"):
                raise ApiErr(400, "BAD_INPUT", "只能导入 .pbilayer.npz 文件")
            item = {"id": f"imp-{hashlib.sha1(data).hexdigest()[:6]}", "name": fname.split(".")[0], "kind": "linear",
                    "model_id": "bioclip-2", "dim": 768, "n_species": 42, "n_photos": 0, "threshold": 0.9, "weight": 3.0,
                    "created": now(), "compatible": True}
            S.layers.append(item)
            return self._json(item)
        lid = seg[1] if len(seg) > 1 else ""
        item = next((x for x in S.layers if x["id"] == lid), None)
        if item is None:
            raise ApiErr(404, "NOT_FOUND", "找不到该学习层")
        if len(seg) == 3 and seg[2] == "export" and method == "POST":
            dest = self._jbody().get("dest_dir") or r"C:\Users\me\AppData\Local\FloraSort\exports"
            return self._json({"path": f"{dest}\\{lid}.pbilayer.npz"})
        if len(seg) == 2 and method == "DELETE":
            S.layers.remove(item)
            return self._json({})
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")

    def _models(self, method, seg):
        S = self.S
        if seg == ["models"] and method == "GET":
            return self._json(S.models_payload())
        if seg[0] == "models" and len(seg) >= 2:
            mid = seg[1]
            if mid not in S.model_state:
                raise ApiErr(404, "NOT_FOUND", "未知的模型")
            if len(seg) == 3 and seg[2] == "install" and method == "POST":
                self._body()
                job = S.submit("model_install", f"安装 {mid}", {"model_id": mid}, 15,
                               lambda j: S.model_state.update({mid: "installed"}))
                return self._json({"job_id": job.id})
            if len(seg) == 3 and seg[2] == "activate" and method == "POST":
                self._body()
                if S.model_state[mid] != "installed":
                    raise ApiErr(412, "MODEL_NOT_INSTALLED", "模型还没有安装")
                S.settings["bioclip"]["active_model"] = mid
                return self._json({})
            if len(seg) == 2 and method == "DELETE":
                S.model_state[mid] = "not_installed"
                if S.settings["bioclip"]["active_model"] == mid:
                    S.settings["bioclip"]["active_model"] = None
                return self._json({})
        if seg == ["runtime"] and method == "GET":
            return self._json(S.runtime)
        if seg == ["runtime"] and method == "DELETE":
            S.runtime.update(state="none", source=None, python="", torch="", cuda=False, device_name="", variant="")
            return self._json({})
        if seg == ["runtime", "install"] and method == "POST":
            variant = self._jbody().get("variant") or "auto"
            v = "cu128" if variant == "auto" else variant

            def done(_j, v=v):
                S.runtime.update(state="ready", source="managed", python=r"C:\Users\me\AppData\Local\FloraSort\runtime\venv\Scripts\python.exe",
                                 torch=f"2.11.0+{v}", cuda=v == "cu128", device_name="NVIDIA GeForce RTX 4060 Laptop GPU" if v == "cu128" else "",
                                 variant=v)
            S.runtime["state"] = "installing"
            job = S.submit("runtime_install", f"安装 BioCLIP 运行时（{v}）", {"variant": v}, 15, done)
            return self._json({"job_id": job.id})
        if seg == ["runtime", "use-python"] and method == "POST":
            exe = str(self._jbody().get("python_exe") or "")
            if not exe.lower().endswith("python.exe"):
                raise ApiErr(400, "BAD_INPUT", "这个 Python 里没有 torch 或 open_clip：No module named 'torch'")
            S.runtime.update(state="ready", source="config", python=exe, torch="2.11.0+cu128", cuda=True,
                             device_name="NVIDIA GeForce RTX 4060 Laptop GPU", variant="cu128", error="")
            return self._json(S.runtime)
        if seg == ["runtime", "test"] and method == "POST":
            self._body()
            job = S.submit("runtime_test", "测试 BioCLIP 运行时", {}, 5)
            return self._json({"job_id": job.id})
        raise ApiErr(404, "NOT_FOUND", "找不到该资源")


def make_server(port: int = 0, fail: str = "", fresh: bool = False) -> ThreadingHTTPServer:
    state = MockState(fresh=fresh, fail=fail)
    handler = type("BoundHandler", (Handler,), {"S": state})
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    srv.state = state  # type: ignore[attr-defined]
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--fail", choices=["", "api", "all"], default="")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args(argv)
    srv = make_server(args.port, args.fail, args.fresh)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"url": f"http://127.0.0.1:{srv.server_address[1]}/"}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
