"""Numpy-only fake BioCLIP worker speaking the real worker protocol (src/pbi_worker/protocol.py).

Run it exactly like the real worker (WorkerClient passes the same command line):

    <python> -s -u -X utf8 tests/fake_worker.py [--log worker.log]

or import it in tests for the helpers ``make_fake_model_dir``, ``image_vector``, ``name_vector``.

Deterministic embeddings (no torch):
* image: a fixed random projection of the 4x4 RGB thumbnail (Pillow, when importable) plus a small
  content-hash component, L2-normalized. Similar-looking pictures get high cosine, so synthetic
  solid-colour JPEGs group by colour. If the file stem contains ``@Genus_epithet``
  (e.g. ``IMG_0001@Ficus_hirta.jpg``) the vector is pulled onto that name's vector, so ToL ranking
  returns that species first. Unreadable files are reported as failed, like the real worker.
* names: a vector seeded by sha1(name). ``text_embed`` of a name that is in the model's ToL returns
  (almost) that ToL row, mirroring the real model where cos > 0.9.
* ToL: ``tol_plants_f16.npy`` + ``tol_plants.json`` of the model dir when present (mmap), otherwise a
  synthetic set built from ``tol_plants.json`` names or DEFAULT_NAMES.

Test knobs (environment variables, set via WorkerClient(env=...)):
    FAKE_WORKER_HELLO_DELAY=<s>     sleep before answering hello
    FAKE_WORKER_EMBED_DELAY=<s>     sleep per image in embed_images (progress / timeout tests)
    FAKE_WORKER_OOM=1               embed_images answers CUDA_OOM (after simulated halving to 1)
    FAKE_WORKER_CRASH_OP=<op>       hard-exit (code 3) when this op arrives ...
    FAKE_WORKER_CRASH_MARKER=<file> ... but only if <file> does not exist yet (it is created first),
                                    so the restarted worker succeeds ("crash once")
    FAKE_WORKER_CUDA=1              pretend to have a GPU in hello/load
    FAKE_WORKER_OPEN_CLIP=<ver>     open_clip version reported by hello (RuntimeManager wants 3.x)
Extra ops for client tests: ``sleep`` {"s": 5}, ``crash`` {"code": 3}, ``fail`` {"code", "message"},
``echo`` {...} -> the args.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKER_DIR = HERE.parent / "src" / "pbi_worker"

DEFAULT_DIM = 64
LOGIT_SCALE = 100.0
DEFAULT_NAMES = [
    ("Ficus hirta", "Moraceae"), ("Ficus pumila", "Moraceae"), ("Ficus variegata", "Moraceae"),
    ("Cymbidium ensifolium", "Orchidaceae"), ("Cymbidium sinense", "Orchidaceae"),
    ("Schefflera heptaphylla", "Araliaceae"), ("Heptapleurum heptaphyllum", "Araliaceae"),
    ("Melastoma malabathricum", "Melastomataceae"), ("Melastoma dodecandrum", "Melastomataceae"),
    ("Callerya reticulata", "Fabaceae"), ("Wisteriopsis reticulata", "Fabaceae"),
    ("Rhodomyrtus tomentosa", "Myrtaceae"), ("Psychotria asiatica", "Rubiaceae"),
    ("Mussaenda pubescens", "Rubiaceae"), ("Lygodium japonicum", "Lygodiaceae"),
    ("Dicranopteris pedata", "Gleicheniaceae"), ("Blechnum orientale", "Blechnaceae"),
    ("Litsea cubeba", "Lauraceae"), ("Cinnamomum camphora", "Lauraceae"),
    ("Mallotus paniculatus", "Euphorbiaceae"), ("Macaranga tanarius", "Euphorbiaceae"),
    ("Bidens pilosa", "Asteraceae"), ("Ageratum conyzoides", "Asteraceae"),
    ("Lantana camara", "Verbenaceae"), ("Ilex asprella", "Aquifoliaceae"),
    ("Smilax china", "Smilacaceae"), ("Dianella ensifolia", "Asphodelaceae"),
    ("Abelia chinensis", "Caprifoliaceae"), ("Camellia oleifera", "Theaceae"),
    ("Pinus massoniana", "Pinaceae"),
]
NAME_TAG = re.compile(r"@([A-Z][a-z]+)_([a-z][a-z\-]+)")


def _load_protocol():
    """Import pbi_worker.protocol from src/ without putting src/ (or the app) on sys.path."""
    if "pbi_worker.protocol" in sys.modules:
        return sys.modules["pbi_worker.protocol"]
    if "pbi_worker" not in sys.modules:
        spec = importlib.util.spec_from_file_location("pbi_worker", WORKER_DIR / "__init__.py",
                                                      submodule_search_locations=[str(WORKER_DIR)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["pbi_worker"] = mod
        spec.loader.exec_module(mod)
    import pbi_worker.protocol as protocol  # noqa: E402

    return protocol


protocol = _load_protocol()
WorkerFailure = protocol.WorkerFailure
log = logging.getLogger("pbi_worker.fake")


# --------------------------------------------------------------------------- deterministic vectors
def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:8], "little")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


def name_vector(name: str, dim: int) -> np.ndarray:
    return _unit(np.random.default_rng(_seed("name:" + name)).standard_normal(dim))


def _projection(dim: int) -> np.ndarray:
    return np.random.default_rng(1234 + dim).standard_normal((48, dim)).astype(np.float32)


def image_vector(path: str | os.PathLike, dim: int) -> np.ndarray:
    """Deterministic embedding of an image file. Raises on unreadable / non-image files."""
    data = Path(path).read_bytes()
    noise = _unit(np.random.default_rng(int.from_bytes(hashlib.sha1(data).digest()[:8], "little"))
                  .standard_normal(dim))
    try:
        from PIL import Image  # optional: colour-aware vectors
    except ImportError:
        Image = None
    if Image is not None:
        import io

        with Image.open(io.BytesIO(data)) as im:
            small = np.asarray(im.convert("RGB").resize((4, 4)), dtype=np.float32) / 255.0
        base = _unit((small.reshape(-1) - 0.5) @ _projection(dim))
        v = _unit(base + 0.15 * noise)
    else:
        if not data:
            raise ValueError("cannot identify image file")
        v = noise
    m = NAME_TAG.search(Path(path).stem)
    if m:
        v = _unit(0.9 * name_vector(f"{m.group(1)} {m.group(2)}", dim) + 0.3 * v)
    return v


def make_fake_model_dir(path: str | os.PathLike, names: list[str] | None = None, families: list[str] | None = None,
                        dim: int = DEFAULT_DIM, model_id: str = "fake-bioclip", with_weights: bool = True,
                        extra: dict | None = None) -> Path:
    """Write a tiny installed-looking model pack (model.json, open_clip_config.json, tol_plants*).

    ToL rows are ``name_vector(name, dim)``, so ``text_embed`` and tagged images line up with them.
    """
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    if names is None:
        names = [n for n, _ in DEFAULT_NAMES]
        families = [f for _, f in DEFAULT_NAMES]
    families = families or [""] * len(names)
    emb = np.stack([name_vector(n, dim) for n in names], axis=1).astype(np.float16)  # [D, N]
    np.save(d / "tol_plants_f16.npy", emb)
    (d / "tol_plants.json").write_text(json.dumps({
        "names": names, "families": families, "source_file": "fake", "source_sha256": "", "n_all": len(names),
    }, ensure_ascii=False), encoding="utf-8")
    (d / "open_clip_config.json").write_text(json.dumps({"model_cfg": {"embed_dim": dim}}), encoding="utf-8")
    if with_weights:
        (d / "open_clip_model.safetensors").write_bytes(b"fake weights")
    manifest = {"id": model_id, "title": "Fake BioCLIP（测试）", "dim": dim, "preprocess": "tol_resize",
                "n_plants": len(names), "installed_at": "2026-01-01T00:00:00", "app_version": "1.0",
                "fusion": {"open_s0": 0.85, "open_w": 40.0, "checklist_s0": 0.8, "checklist_w": 5.0,
                           "calibrated": False}}
    manifest.update(extra or {})
    (d / "model.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


# --------------------------------------------------------------------------- handler
class FakeWorker:
    def __init__(self) -> None:
        self.info: dict | None = None
        self.tol: np.ndarray | None = None   # float32 [D, N]
        self.tol_names: list[str] = []
        self.cuda = os.environ.get("FAKE_WORKER_CUDA") == "1"

    def _maybe_crash(self, op: str) -> None:
        if os.environ.get("FAKE_WORKER_CRASH_OP") != op:
            return
        marker = os.environ.get("FAKE_WORKER_CRASH_MARKER")
        if marker:
            if os.path.exists(marker):
                return
            Path(marker).write_text("crashed", encoding="utf-8")
        log.error("simulated crash on %s", op)
        os._exit(3)

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("op_"):
            object.__getattribute__(self, "_maybe_crash")(name[3:])
        return object.__getattribute__(self, name)

    def _need_model(self) -> dict:
        if self.info is None:
            raise WorkerFailure("NOT_LOADED", "模型尚未加载")
        return self.info

    # ---- protocol ops
    def op_ping(self, args, progress):
        return {}

    def op_hello(self, args, progress):
        delay = float(os.environ.get("FAKE_WORKER_HELLO_DELAY", "0") or 0)
        if delay:
            time.sleep(delay)
        return {"protocol": protocol.PROTOCOL, "worker_version": protocol.worker_version(), "fake": True,
                "python": platform.python_version(), "torch": "0.0.0+fake",
                "open_clip": os.environ.get("FAKE_WORKER_OPEN_CLIP", "0.0.0+fake"),
                "cuda": self.cuda, "cuda_version": None,
                "device_name": "Fake GPU" if self.cuda else "Fake CPU", "vram_mb": 8192 if self.cuda else 0,
                "pid": os.getpid()}

    def op_load(self, args, progress):
        model_dir = Path(protocol.arg(args, "model_dir", str))
        device = protocol.arg(args, "device", str, "auto")
        precision = protocol.arg(args, "precision", str, "fp16")
        if device not in ("auto", "cuda", "cpu") or precision not in ("fp16", "fp32"):
            raise WorkerFailure("BAD_REQUEST", "device 或 precision 取值错误")
        if not model_dir.is_dir():
            raise WorkerFailure("FILE", f"模型目录不存在：{model_dir}")
        manifest = {}
        if (model_dir / "model.json").is_file():
            manifest = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        dim = int(manifest.get("dim") or os.environ.get("FAKE_WORKER_DIM") or DEFAULT_DIM)
        names: list[str] = []
        if (model_dir / "tol_plants.json").is_file():
            names = json.loads((model_dir / "tol_plants.json").read_text(encoding="utf-8"))["names"]
        npy = model_dir / "tol_plants_f16.npy"
        if npy.is_file():
            arr = np.load(npy, mmap_mode="r")
            if arr.shape[0] != dim:
                raise WorkerFailure("BAD_REQUEST", f"ToL 嵌入维度 {list(arr.shape)} 与模型维度 {dim} 不符")
            tol = np.asarray(arr, dtype=np.float32)
        else:
            names = names or [n for n, _ in DEFAULT_NAMES]
            tol = np.stack([name_vector(n, dim) for n in names], axis=1)
        if len(names) != tol.shape[1]:
            names = (names + [f"Fakeus sp{i}" for i in range(tol.shape[1])])[:tol.shape[1]]
        for i in range(3):
            progress(i + 1, 3)
        self.tol, self.tol_names = tol, names
        dev = "cuda" if (device != "cpu" and self.cuda) else "cpu"
        self.info = {"model_id": manifest.get("id") or model_dir.name, "dim": dim, "logit_scale": LOGIT_SCALE,
                     "n_tol": int(tol.shape[1]), "device": dev, "device_name": "Fake GPU" if dev == "cuda" else "Fake CPU",
                     "precision": precision if dev == "cuda" else "fp32", "weights_dtype": "float32",
                     "tol_dtype": "float32", "preprocess": args.get("preprocess") or manifest.get("preprocess", "tol_resize"),
                     "load_s": 0.01, "warnings": [], "cached": False}
        return dict(self.info)

    def op_unload(self, args, progress):
        self.info, self.tol, self.tol_names = None, None, []
        return {}

    def op_embed_images(self, args, progress):
        info = self._need_model()
        paths = protocol.str_list(args, "paths", protocol.MAX_PATHS)
        bs = max(1, min(protocol.arg(args, "batch_size", int, 16), 256))
        if os.environ.get("FAKE_WORKER_OOM") == "1":
            raise WorkerFailure("CUDA_OOM", "显存不足：batch 已降到 1 仍然失败")
        delay = float(os.environ.get("FAKE_WORKER_EMBED_DELAY", "0") or 0)
        dim = info["dim"]
        out = np.zeros((len(paths), dim), dtype=np.float32)
        failed, errors = [], {}
        for start in range(0, len(paths), bs):
            for i in range(start, min(start + bs, len(paths))):
                if delay:
                    time.sleep(delay)
                try:
                    out[i] = image_vector(paths[i], dim)
                except FileNotFoundError:
                    failed.append(i)
                    errors[str(i)] = "FileNotFoundError: 文件不存在"
                except Exception as e:  # noqa: BLE001
                    failed.append(i)
                    errors[str(i)] = f"{type(e).__name__}: {e}"
            progress(min(start + bs, len(paths)), len(paths))
        return {"emb": protocol.encode_array(out), "failed": failed, "errors": errors, "batch_size": bs}

    def op_rank_tol(self, args, progress):
        info = self._need_model()
        q = protocol.decode_array(protocol.arg(args, "q", dict))
        if q.ndim != 2 or q.shape[1] != info["dim"]:
            raise WorkerFailure("BAD_REQUEST", f"q 的形状 {list(q.shape)} 与模型维度 {info['dim']} 不符")
        k = max(1, min(protocol.arg(args, "k", int, 3), self.tol.shape[1]))
        logits = LOGIT_SCALE * (q @ self.tol)
        mx = logits.max(axis=1, keepdims=True)
        log_z = (mx + np.log(np.exp(logits - mx).sum(axis=1, keepdims=True)))[:, 0]
        idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
        prob = np.exp(np.take_along_axis(logits, idx, axis=1) - log_z[:, None])
        return {"idx": idx.tolist(), "prob": prob.tolist(), "log_z": log_z.tolist()}

    def _rows(self, idx: list[int]) -> np.ndarray:
        info = self._need_model()
        bad = [i for i in idx if not 0 <= i < self.tol.shape[1]]
        if bad:
            raise WorkerFailure("BAD_REQUEST", f"ToL 下标越界：{bad[:5]}")
        return self.tol[:, idx].T.astype(np.float32) if idx else np.zeros((0, info["dim"]), np.float32)

    def op_tol_rows(self, args, progress):
        return {"rows": protocol.encode_array(self._rows(protocol.int_list(args, "idx")))}

    def _text(self, names: list[str], progress=None) -> np.ndarray:
        info = self._need_model()
        pos = {}
        for i, n in enumerate(self.tol_names):
            pos.setdefault(n, i)
        out = np.zeros((len(names), info["dim"]), dtype=np.float32)
        for j, n in enumerate(names):
            v = name_vector(n, info["dim"])
            if n in pos:
                v = _unit(self.tol[:, pos[n]] + 0.05 * v)
            out[j] = v
            if progress:
                progress(j + 1, len(names))
        return out

    def op_text_embed(self, args, progress):
        names = protocol.str_list(args, "names", protocol.MAX_NAMES)
        return {"emb": protocol.encode_array(self._text(names, progress))}

    def op_label_embeddings(self, args, progress):
        names = protocol.arg(args, "names", list)
        idx = protocol.int_list(args, "idx") if args.get("idx") is not None else [-1] * len(names)
        if len(idx) != len(names):
            raise WorkerFailure("BAD_REQUEST", "names 和 idx 必须等长")
        info = self._need_model()
        out = np.zeros((len(names), info["dim"]), dtype=np.float32)
        tol_pos = [i for i, j in enumerate(idx) if j >= 0]
        text_pos = [i for i, j in enumerate(idx) if j < 0]
        if len(text_pos) > protocol.MAX_NAMES:
            raise WorkerFailure("BAD_REQUEST", f"一次最多文本编码 {protocol.MAX_NAMES} 个名字")
        if tol_pos:
            out[tol_pos] = self._rows([idx[i] for i in tol_pos])
        if text_pos:
            out[text_pos] = self._text([names[i] for i in text_pos], progress)
        return {"emb": protocol.encode_array(out), "source": ["tol" if j >= 0 else "text" for j in idx]}

    # ---- test-only ops
    def op_sleep(self, args, progress):
        time.sleep(float(args.get("s", 1)))
        return {}

    def op_crash(self, args, progress):
        os._exit(int(args.get("code", 3)))

    def op_fail(self, args, progress):
        raise WorkerFailure(str(args.get("code", "INTERNAL")), str(args.get("message", "模拟错误")))

    def op_echo(self, args, progress):
        return dict(args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="numpy-only fake FloraSort worker")
    ap.add_argument("--log")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)
    out = protocol.protect_stdout()
    protocol.setup_logging(args.log, logging.DEBUG if args.debug else logging.INFO)
    log.info("fake worker starting (python %s)", sys.version.split()[0])
    return protocol.Server(FakeWorker(), sys.stdin.buffer, out).serve()


if __name__ == "__main__":
    sys.exit(main())
