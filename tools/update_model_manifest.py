"""Regenerate ``src/florasort/resources/models.json`` from the Hugging Face API.

For each of the three BioCLIP models this pins the model and Tree-of-Life dataset
revisions and records every file the installer downloads (size + sha256), the embedding
dimension, the ToL matrix shape (read from the .npy header with a 1 KiB Range request),
and the hand-curated Chinese display texts / hardware requirements below.

Usage (from the project root, with .venv-build):
    .venv-build/Scripts/python.exe tools/update_model_manifest.py               # keep pinned revisions
    .venv-build/Scripts/python.exe tools/update_model_manifest.py --update      # re-pin to current main
    .venv-build/Scripts/python.exe tools/update_model_manifest.py --count-names # also count Plantae rows
    .venv-build/Scripts/python.exe tools/update_model_manifest.py --check-open-clip <python.exe>

``--count-names`` downloads the ToL name lists (66-92 MB each; reuses the local HF cache
when the blob is already there) to verify len(names) == npy columns and to record the
exact number of plant species kept by the installer (``n_plants``).
``--check-open-clip`` downloads only the small config files to a temp dir and asks the
given Python (with torch + open_clip) whether each model is loadable via ``local-dir:``
without fetching any weights.
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import json
import os
import pickletools
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "florasort" / "resources" / "models.json"
DEFAULT_CACHE = ROOT / ".devdata" / "manifest_cache"
HF_CACHE = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache" / "huggingface" / "hub")
DEFAULT_ENDPOINTS = ["https://huggingface.co", "https://hf-mirror.com"]
UA = "FloraSort-manifest/1.0"

MODEL_URL = "{endpoint}/{repo}/resolve/{revision}/{file}"
DATASET_URL = "{endpoint}/datasets/{repo}/resolve/{revision}/{file}"

# Gallery-boost / fusion parameters: BioCLIP 2's calibration (also used, uncalibrated, by BioCLIP 1).
FUSION = {"open_s0": 0.85, "open_w": 40.0, "checklist_s0": 0.8, "checklist_w": 5.0}
# Per-model calibrations (plant-id calibrate_model.py, 2026-12-08). BioCLIP 2.5: its checklist softmax
# is sharper, so it is tempered to its own log-loss optimum on the 963-species blind test (T 2.115);
# gallery thresholds follow its lower cosine scale; the 名录内 "高" threshold keeps 高 as precise as
# with BioCLIP 2 (split-half check); fusion weights stay the defaults (tuned ones did not generalize).
# learned_min_sim: 2026-12-25, archive and Yunkaishan blind tests (fusion.LEARN_*).
FUSION_BY_ID = {
    "bioclip-2.5": {"open_s0": 0.8, "open_w": 80.0, "checklist_s0": 0.95, "checklist_w": 2.0,
                    "checklist_temperature": 2.115, "conf_checklist_high": 0.99,
                    "conf_checklist_mid": 0.6, "conf_bioclip_mid": 0.6, "learned_min_sim": 0.76},
}

# Hand-curated metadata. Everything else (revisions, sizes, hashes, dim, n_all) comes from HF.
CATALOG: list[dict[str, Any]] = [
    {
        "id": "bioclip-1",
        "title": "BioCLIP（2024，ViT-B/16）",
        "short_title": "BioCLIP（2024）",
        "year": 2024,
        "arch": "ViT-B/16",
        "repo": "imageomics/bioclip",
        "weights": "open_clip_pytorch_model.bin",
        "tol_repo": "imageomics/TreeOfLife-10M",
        "tol_stem": "embeddings/txt_emb_species",
        "preprocess": "tol_resize",
        "calibrated": False,
        "experimental": False,
        "default": False,
        "cpu_ok": True,
        "requires": {"ram_gb": 8, "vram_gb": 2},
        "minimum": {"ram_gb": 6, "vram_gb": 0},
        "recommended_hw": "没有独立显卡的普通电脑也能用（CPU）；内存 8 GB 以上",
        "speed_note": "CPU 约 0.1–0.4 秒/张（估计）；有 NVIDIA 显卡时每秒数十张",
        "summary": "体积最小，没有独立显卡也能跑。准确率明显低于 BioCLIP 2，只认约 10.9 万种植物（另外两个约 35 万种）。",
        "license": "MIT",
        "doi": "10.57967/hf/1511",
        "citation": "Stevens S. et al. BioCLIP: A Vision Foundation Model for the Tree of Life. CVPR 2024. doi:10.57967/hf/1511",
    },
    {
        "id": "bioclip-2",
        "title": "BioCLIP 2（2025，ViT-L/14）",
        "short_title": "BioCLIP 2",
        "year": 2025,
        "arch": "ViT-L/14",
        "repo": "imageomics/bioclip-2",
        "weights": "open_clip_model.safetensors",
        "tol_repo": "imageomics/TreeOfLife-200M",
        "tol_stem": "embeddings/txt_emb_bioclip-2",
        "preprocess": "tol_resize",
        "calibrated": True,
        "experimental": False,
        "default": True,
        "cpu_ok": True,
        "requires": {"ram_gb": 12, "vram_gb": 6},
        "minimum": {"ram_gb": 8, "vram_gb": 4},
        "recommended_hw": "NVIDIA 显卡 6 GB 显存以上 + 16 GB 内存（4–6 GB 显存用 fp16 也可以）",
        "speed_note": "RTX 4060 笔记本实测约 19 张/秒（含读图；只算模型约 25 张/秒）；笔记本 CPU 实测约 0.5 秒/张，老电脑约 1–2 秒/张",
        "summary": "体积约为 BioCLIP 2.5 的一半，6 GB 显存就够。",
        "license": "MIT",
        "doi": "10.57967/hf/5765",
        "citation": "Gu J. et al. BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning. NeurIPS 2025. doi:10.57967/hf/5765",
    },
    {
        "id": "bioclip-2.5",
        "title": "BioCLIP 2.5（2026，ViT-H/14）",
        "short_title": "BioCLIP 2.5",
        "year": 2026,
        "arch": "ViT-H/14",
        "repo": "imageomics/bioclip-2.5-vith14",
        "weights": "open_clip_model.safetensors",
        "tol_repo": "imageomics/TreeOfLife-200M",
        "tol_stem": "embeddings/txt_emb_bioclip-2.5-vith14",
        "preprocess": "open_clip",
        "calibrated": True,
        "experimental": False,
        "default": False,
        "cpu_ok": False,
        "requires": {"ram_gb": 16, "vram_gb": 8},
        "minimum": {"ram_gb": 16, "vram_gb": 6},
        "recommended_hw": "NVIDIA 显卡 8 GB 显存以上 + 16 GB 内存（6 GB 显存也能跑）",
        "speed_note": "RTX 4060 笔记本实测约 15 张/秒（含读图），约为 BioCLIP 2 的八成；显存峰值约 3.5 GB；CPU 约 1–4 秒/张，不建议",
        "summary": "最准：和 Pl@ntNet 合并后，首选正确率比 BioCLIP 2 高 4–8 个百分点；体积约为它的两倍。",
        "license": "MIT",
        "doi": "10.57967/hf/10131",
        "citation": "Gu J. et al. BioCLIP 2.5 Huge. Hugging Face, 2026. doi:10.57967/hf/10131 （论文同 BioCLIP 2，NeurIPS 2025）",
    },
]

# Rough size of one entry of tol_plants.json ("Genus epithet" + family, JSON-quoted).
NAME_BYTES = 45
MB = 1024 * 1024


# --------------------------------------------------------------------------- HTTP helpers
class Hub:
    def __init__(self, endpoints: list[str], timeout: float = 30):
        self.endpoints = [e.rstrip("/") for e in endpoints]
        self.timeout = timeout
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA

    def _get(self, path: str, **kw) -> requests.Response:
        last: Exception | None = None
        for ep in self.endpoints:
            try:
                r = self.s.get(ep + path, timeout=self.timeout, **kw)
                if r.status_code in (200, 206):
                    return r
                last = RuntimeError(f"{ep}{path}: HTTP {r.status_code}")
            except requests.RequestException as e:
                last = e
        raise RuntimeError(f"all endpoints failed for {path}: {last}")

    def api(self, path: str) -> Any:
        return self._get(path).json()

    def file(self, url_path: str, rng: tuple[int, int] | None = None) -> bytes:
        headers = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
        return self._get(url_path, headers=headers, allow_redirects=True).content

    def download(self, url_path: str, dest: Path, size: int, sha256: str) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        r = self._get(url_path, stream=True, allow_redirects=True)
        h = hashlib.sha256()
        done = 0
        with open(part, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if size > 20 * MB and done % (50 * MB) < (1 << 20):
                    print(f"    {done / MB:.0f}/{size / MB:.0f} MB", flush=True)
        if done != size or h.hexdigest() != sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"size/sha mismatch for {url_path}")
        os.replace(part, dest)
        return dest


def model_path(repo: str, rev: str, file: str) -> str:
    return MODEL_URL.format(endpoint="", repo=repo, revision=rev, file=file)


def dataset_path(repo: str, rev: str, file: str) -> str:
    return DATASET_URL.format(endpoint="", repo=repo, revision=rev, file=file)


def npy_header(raw: bytes) -> dict:
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy file")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        start = 10
    else:
        hlen = struct.unpack("<I", raw[8:12])[0]
        start = 12
    hdr = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
    return {"dtype": hdr["descr"], "fortran_order": hdr["fortran_order"], "shape": list(hdr["shape"]),
            "header_bytes": start + hlen}


# --------------------------------------------------------------------------- manifest
def load_existing(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def pinned_revisions(existing: dict) -> dict[str, str]:
    pins: dict[str, str] = {}
    for m in existing.get("models", []):
        pins[m["repo"]] = m["revision"]
        if m.get("tol"):
            pins["datasets/" + m["tol"]["repo"]] = m["tol"]["revision"]
    return pins


def model_info(hub: Hub, repo: str, rev: str | None) -> dict:
    path = f"/api/models/{repo}/revision/{rev}?blobs=true" if rev else f"/api/models/{repo}?blobs=true"
    info = hub.api(path)
    files = {}
    for s in info.get("siblings", []):
        lfs = s.get("lfs") or {}
        files[s["rfilename"]] = {"size": s.get("size"), "sha256": lfs.get("sha256"), "lfs": bool(lfs)}
    return {"sha": info["sha"], "files": files, "license": (info.get("cardData") or {}).get("license")}


def dataset_tree(hub: Hub, repo: str, rev: str | None, folder: str) -> dict:
    sha = rev or hub.api(f"/api/datasets/{repo}")["sha"]
    entries = hub.api(f"/api/datasets/{repo}/tree/{sha}/{folder}")
    files = {}
    for e in entries:
        if e.get("type") != "file":
            continue
        lfs = e.get("lfs") or {}
        files[e["path"]] = {"size": e.get("size"), "sha256": lfs.get("oid"), "lfs": bool(lfs)}
    return {"sha": sha, "files": files}


def small_file(hub: Hub, url_path: str, size: int) -> tuple[bytes, str]:
    data = hub.file(url_path)
    if len(data) != size:
        raise RuntimeError(f"{url_path}: expected {size} bytes, got {len(data)}")
    return data, hashlib.sha256(data).hexdigest()


def find_local_blob(repo: str, sha256: str, size: int, kind: str = "datasets") -> Path | None:
    org, name = repo.split("/", 1)
    p = HF_CACHE / f"{kind}--{org}--{name}" / "blobs" / sha256
    if p.is_file() and p.stat().st_size == size:
        return p
    return None


def count_plants(names_json: Path) -> tuple[int, int]:
    """(len(names), number of Plantae rows with genus and epithet) — same rule as tol.build_plant_subset."""
    with open(names_json, encoding="utf-8") as fh:
        names = json.load(fh)
    n_plants = 0
    for item in names:
        taxon = item[0]
        if taxon and taxon[0] == "Plantae" and len(taxon) >= 7 and taxon[5] and taxon[6]:
            n_plants += 1
    return len(names), n_plants


def build_entry(hub: Hub, spec: dict, pins: dict[str, str], prev: dict | None, args) -> tuple[dict, bytes]:
    repo = spec["repo"]
    mi = model_info(hub, repo, pins.get(repo))
    rev = mi["sha"]
    for need in ("open_clip_config.json", spec["weights"]):
        if need not in mi["files"]:
            raise RuntimeError(f"{repo}@{rev} has no {need}")
    cfg_meta = mi["files"]["open_clip_config.json"]
    cfg_raw, cfg_sha = small_file(hub, model_path(repo, rev, "open_clip_config.json"), cfg_meta["size"])
    cfg = json.loads(cfg_raw)
    dim = int(cfg["model_cfg"]["embed_dim"])
    w = mi["files"][spec["weights"]]
    if not w["sha256"]:
        raise RuntimeError(f"{repo}: weights file is not in LFS, no sha256")
    files = [
        {"name": "open_clip_config.json", "size": cfg_meta["size"], "sha256": cfg_sha},
        {"name": spec["weights"], "size": w["size"], "sha256": w["sha256"]},
    ]

    tol_repo = spec["tol_repo"]
    folder = spec["tol_stem"].rsplit("/", 1)[0]
    dt = dataset_tree(hub, tol_repo, pins.get("datasets/" + tol_repo), folder)
    npy_name, json_name = spec["tol_stem"] + ".npy", spec["tol_stem"] + ".json"
    for need in (npy_name, json_name):
        if need not in dt["files"] or not dt["files"][need]["sha256"]:
            raise RuntimeError(f"{tol_repo}@{dt['sha']} has no LFS file {need}")
    npy_meta, json_meta = dt["files"][npy_name], dt["files"][json_name]
    hdr = npy_header(hub.file(dataset_path(tol_repo, dt["sha"], npy_name), (0, 1023)))
    if hdr["fortran_order"] or len(hdr["shape"]) != 2 or hdr["shape"][0] != dim:
        raise RuntimeError(f"{npy_name}: unexpected header {hdr} for dim {dim}")
    itemsize = int(hdr["dtype"][-1])
    if hdr["header_bytes"] + hdr["shape"][0] * hdr["shape"][1] * itemsize != npy_meta["size"]:
        raise RuntimeError(f"{npy_name}: header shape does not match file size")
    n_all = int(hdr["shape"][1])

    n_plants = None
    n_plants_exact = False
    if args.count_names:
        local = find_local_blob(tol_repo, json_meta["sha256"], json_meta["size"])
        if local is None:
            local = Path(args.cache_dir) / f"{json_meta['sha256']}.json"
            if not (local.is_file() and local.stat().st_size == json_meta["size"]):
                print(f"  downloading {tol_repo}/{json_name} ({json_meta['size'] / MB:.0f} MB) ...", flush=True)
                hub.download(dataset_path(tol_repo, dt["sha"], json_name), local, json_meta["size"],
                             json_meta["sha256"])
        n_names, n_plants = count_plants(local)
        if n_names != n_all:
            raise RuntimeError(f"{json_name}: {n_names} names but npy has {n_all} columns")
        n_plants_exact = True
    elif prev and prev.get("tol", {}).get("npy", {}).get("sha256") == npy_meta["sha256"] and prev.get("n_plants"):
        n_plants, n_plants_exact = prev["n_plants"], prev.get("n_plants_exact", False)
    if n_plants is None:
        n_plants = int(n_all * 0.4)  # rough share of Plantae in the ToL label sets

    weights_b = w["size"] + cfg_meta["size"]
    download_b = weights_b + npy_meta["size"] + json_meta["size"]
    subset_b = n_plants * dim * 2 + n_plants * NAME_BYTES
    installed_b = weights_b + subset_b
    peak_b = download_b + subset_b
    requires = dict(spec["requires"], disk_gb=round(peak_b * 1.1 / 1024 ** 3, 1))

    entry = {
        "id": spec["id"],
        "title": spec["title"],
        "short_title": spec["short_title"],
        "year": spec["year"],
        "arch": spec["arch"],
        "dim": dim,
        "preprocess": spec["preprocess"],
        "repo": repo,
        "revision": rev,
        "weights": spec["weights"],
        "files": files,
        "tol": {
            "repo": tol_repo,
            "revision": dt["sha"],
            "npy": {"name": npy_name, "size": npy_meta["size"], "sha256": npy_meta["sha256"]},
            "json": {"name": json_name, "size": json_meta["size"], "sha256": json_meta["sha256"]},
            "dtype": hdr["dtype"],
            "shape": hdr["shape"],
            "n_all": n_all,
        },
        "n_plants": n_plants,
        "n_plants_exact": n_plants_exact,
        "download_mb": round(download_b / MB),
        "disk_mb": round(installed_b / MB),
        "install_peak_mb": round(peak_b / MB),
        "requires": requires,
        "minimum": spec["minimum"],
        "cpu_ok": spec["cpu_ok"],
        "recommended_hw": spec["recommended_hw"],
        "speed_note": spec["speed_note"],
        "summary": spec["summary"],
        "calibrated": spec["calibrated"],
        "experimental": spec["experimental"],
        "default": spec["default"],
        "fusion": dict(FUSION_BY_ID.get(spec["id"], FUSION), calibrated=spec["calibrated"]),
        "license": _license(mi["license"]) or spec["license"],
        "homepage": f"https://huggingface.co/{repo}",
        "doi": spec["doi"],
        "citation": spec["citation"],
    }
    return entry, cfg_raw


def _license(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").upper()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- open_clip check
_CHECK_SNIPPET = r"""
import json, sys
from pathlib import Path
import torch, open_clip
from open_clip.factory import _find_checkpoint_in_dir
from open_clip.transform import PreprocessCfg, merge_preprocess_dict, image_transform_v2
from dataclasses import asdict
try:
    from torch._weights_only_unpickler import _get_allowed_globals
    allowed = set(_get_allowed_globals())
except Exception:
    allowed = None
jobs = json.loads(sys.argv[1])
out = {"open_clip": open_clip.__version__, "torch": torch.__version__, "models": {}}
for mid, d, pkl_globals in jobs:
    r = {}
    try:
        spec = "local-dir:" + d
        cfg = open_clip.get_model_config(spec)
        r["embed_dim"] = cfg["embed_dim"]
        with torch.device("meta"):
            m = open_clip.create_model(spec, load_weights=False, device="meta")
        r["model_class"] = type(m).__name__
        r["params_m"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 1)
        r["visual_output_dim"] = int(m.visual.output_dim)
        tok = open_clip.get_tokenizer(spec)
        r["tokenizer"] = type(tok).__name__
        r["tokens_shape"] = list(tok(["a photo of Ficus hirta."]).shape)
        raw = json.load(open(Path(d) / "open_clip_config.json", encoding="utf-8"))
        pp = merge_preprocess_dict(asdict(PreprocessCfg()), raw.get("preprocess_cfg", {}))
        r["preprocess_val"] = repr(image_transform_v2(PreprocessCfg(**pp), is_train=False)).replace("\n", " ")
        ck = _find_checkpoint_in_dir(Path(d))
        r["checkpoint_selected"] = Path(ck).name if ck else None
        if pkl_globals is not None:
            r["pickle_globals"] = pkl_globals
            if allowed is not None:
                r["pickle_globals_not_allowed"] = [g for g in pkl_globals if g not in allowed]
        r["ok"] = True
    except Exception as e:
        r["ok"] = False
        r["error"] = repr(e)
    out["models"][mid] = r
print("@@RESULT@@" + json.dumps(out))
"""


def torch_zip_pickle_globals(hub: Hub, url_path: str) -> list[str] | None:
    """List GLOBAL references in data.pkl of a torch zip checkpoint (first 2 MiB via Range)."""
    raw = hub.file(url_path, (0, 2 * MB - 1))
    if raw[:4] != b"PK\x03\x04":
        return None  # legacy (non-zip) torch pickle
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    name = raw[30:30 + name_len].decode("utf-8", "replace")
    if not name.endswith("data.pkl"):
        return None
    body = raw[30 + name_len + extra_len:]
    found: list[str] = []
    strings: list[str] = []
    try:
        for op, arg, _pos in pickletools.genops(body):
            if op.name == "GLOBAL":
                found.append(str(arg).replace(" ", "."))
            elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                strings.append(arg)
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                found.append(f"{strings[-2]}.{strings[-1]}")
            if op.name == "STOP":
                break
    except Exception:
        pass  # truncated read: report what was seen
    return sorted(set(found))


def check_open_clip(hub: Hub, python_exe: str, manifest: dict, configs: dict[str, bytes]) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="pbi_oc_check_"))
    jobs = []
    for m in manifest["models"]:
        d = tmp / m["id"]
        d.mkdir()
        (d / "open_clip_config.json").write_bytes(configs[m["id"]])
        (d / m["weights"]).write_bytes(b"")  # placeholder: only to see which file open_clip would pick
        globs = None
        if m["weights"].endswith(".bin"):
            globs = torch_zip_pickle_globals(hub, model_path(m["repo"], m["revision"], m["weights"]))
        jobs.append([m["id"], str(d), globs])
    env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    try:
        p = subprocess.run([python_exe, "-s", "-c", _CHECK_SNIPPET, json.dumps(jobs)], capture_output=True,
                           text=True, encoding="utf-8", env=env, timeout=600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for line in p.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    raise RuntimeError(f"check failed (exit {p.returncode}):\n{p.stderr[-3000:]}")


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--endpoint", action="append", help="HF endpoint(s), tried in order")
    ap.add_argument("--update", action="store_true", help="re-pin every repo to its current main revision")
    ap.add_argument("--count-names", action="store_true", help="download ToL name lists and count Plantae rows")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="where --count-names keeps downloads")
    ap.add_argument("--check-open-clip", metavar="PYTHON", help="python.exe with torch+open_clip to test local-dir loading")
    ap.add_argument("--dry-run", action="store_true", help="print the manifest instead of writing it")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    out = Path(args.out)
    existing = load_existing(out)
    pins = {} if args.update else pinned_revisions(existing)
    prev_by_id = {m["id"]: m for m in existing.get("models", [])}
    hub = Hub(args.endpoint or DEFAULT_ENDPOINTS)

    models, configs = [], {}
    for spec in CATALOG:
        print(f"[{spec['id']}] {spec['repo']} ...", flush=True)
        entry, cfg_raw = build_entry(hub, spec, pins, prev_by_id.get(spec["id"]), args)
        models.append(entry)
        configs[spec["id"]] = cfg_raw
        print(f"  rev {entry['revision'][:10]}  dim {entry['dim']}  ToL {entry['tol']['shape']}  "
              f"plants {entry['n_plants']}{'' if entry['n_plants_exact'] else ' (est.)'}  "
              f"download {entry['download_mb']} MB  installed {entry['disk_mb']} MB", flush=True)

    manifest = {
        "schema": 1,
        "generated": _dt.datetime.now().replace(microsecond=0).isoformat(),
        "generator": "tools/update_model_manifest.py",
        "default_model": next(m["id"] for m in models if m["default"]),
        "url_templates": {"model": MODEL_URL, "dataset": DATASET_URL},
        "models": models,
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=1))
    else:
        unchanged = existing and {**existing, "generated": None} == {**manifest, "generated": None}
        if unchanged:
            print(f"unchanged: {out}")
        else:
            write_json(out, manifest)
            print(f"wrote {out}")

    if args.check_open_clip:
        res = check_open_clip(hub, args.check_open_clip, manifest, configs)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        bad = [k for k, v in res["models"].items() if not v.get("ok") or v.get("pickle_globals_not_allowed")]
        if bad:
            print(f"open_clip check FAILED for: {bad}")
            return 2
        print("open_clip check OK for all models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
