"""BioCLIP worker engine: torch + open_clip. Implements the ops of protocol.py.

Numerics follow the old plant-id ``bioclip_engine.py`` / pybioclip exactly:
* image -> ``load_image(path, 448)`` (draft + exif_transpose + RGB + thumbnail) -> preprocess
  (``tol_resize``: ToTensor, Resize((224, 224), antialias=True), CLIP Normalize — pybioclip's
  ``preprocess_img``; ``open_clip``: the model's own validation transform) -> ``encode_image``
  under ``torch.autocast("cuda")`` -> L2 normalize in fp32;
* text -> 80 OpenAI ImageNet templates, each embedding L2-normalized, mean, re-normalized;
* ToL ranking -> softmax(logit_scale * q @ T) over the plant subset.
No torch.compile (pybioclip compiles; outputs agree to cosine > 0.999 without it).
"""
from __future__ import annotations

import gc
import json
import logging
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

from .protocol import (MAX_NAMES, MAX_PATHS, PROTOCOL, Progress, WorkerFailure, arg, decode_array,
                       encode_array, int_list, str_list, worker_version)
from .templates import render

log = logging.getLogger("pbi_worker.engine")

Image.MAX_IMAGE_PIXELS = None
try:  # HEIC is normally converted to JPEG by the app; accept it anyway when available
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:  # noqa: BLE001 - optional dependency
    pass

WEIGHT_FILES = ("open_clip_model.safetensors", "open_clip_pytorch_model.safetensors",
                "open_clip_pytorch_model.bin", "open_clip_pytorch_model.pth")
TOL_FILE = "tol_plants_f16.npy"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
# pybioclip ``preprocess_img`` (used for bioclip-1 and bioclip-2 Tree-of-Life predictions)
TOL_RESIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
])
RANK_CHUNK = 64
LOAD_THREADS = 6


def load_image(path: str, max_side: int = 448) -> Image.Image:
    """Open a JPEG quickly at reduced resolution, honoring EXIF orientation (old common.load_image)."""
    im = Image.open(path)
    im.draft("RGB", (max_side, max_side))
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def _is_oom(e: BaseException) -> bool:
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class BioclipWorker:
    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.transform: Any = None
        self.tol: torch.Tensor | None = None
        self.device = "cpu"
        self.autocast = False
        self.key: tuple | None = None
        self.info: dict = {}
        self.max_batch: int | None = None
        self._pool: ThreadPoolExecutor | None = None
        # test hook: simulate CUDA OOM for image batches larger than N (0 = every batch)
        hook = os.environ.get("PBI_WORKER_TEST_OOM_ABOVE", "").strip()
        self._test_oom_above: int | None = int(hook) if hook else None
        torch.set_grad_enabled(False)

    # ------------------------------------------------------------------ helpers
    @property
    def pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(LOAD_THREADS, thread_name_prefix="pbi-load")
        return self._pool

    def _need_model(self) -> None:
        if self.model is None:
            raise WorkerFailure("NOT_LOADED", "模型尚未加载")

    def _need_tol(self) -> torch.Tensor:
        self._need_model()
        if self.tol is None:
            raise WorkerFailure("NOT_LOADED", "模型包里没有 ToL 植物嵌入（tol_plants_f16.npy）")
        return self.tol

    @staticmethod
    def _device_name(device: str) -> str:
        if device == "cuda":
            return torch.cuda.get_device_name(0)
        return platform.processor() or "CPU"

    def close(self) -> None:
        self._unload()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _unload(self) -> None:
        had = self.model is not None
        self.model = self.tokenizer = self.transform = self.tol = None
        self.key = None
        self.info = {}
        self.max_batch = None
        if had:
            _free_cuda()

    # ------------------------------------------------------------------ ops
    def op_ping(self, args: dict, progress: Progress) -> dict:
        return {}

    def op_hello(self, args: dict, progress: Progress) -> dict:
        cuda = torch.cuda.is_available()
        vram_mb = 0
        if cuda:
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
        return {
            "protocol": PROTOCOL,
            "worker_version": worker_version(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "open_clip": open_clip.__version__,
            "cuda": cuda,
            "cuda_version": torch.version.cuda,
            "device_name": self._device_name("cuda" if cuda else "cpu"),
            "vram_mb": vram_mb,
            "pid": os.getpid(),
        }

    def op_unload(self, args: dict, progress: Progress) -> dict:
        self._unload()
        return {}

    def op_load(self, args: dict, progress: Progress) -> dict:
        model_dir = Path(arg(args, "model_dir", str))
        device = arg(args, "device", str, "auto")
        precision = arg(args, "precision", str, "fp16")
        if device not in ("auto", "cuda", "cpu"):
            raise WorkerFailure("BAD_REQUEST", f"device 只能是 auto/cuda/cpu：{device}")
        if precision not in ("fp16", "fp32"):
            raise WorkerFailure("BAD_REQUEST", f"precision 只能是 fp16/fp32：{precision}")
        if not model_dir.is_dir():
            raise WorkerFailure("FILE", f"模型目录不存在：{model_dir}")
        if not (model_dir / "open_clip_config.json").is_file():
            raise WorkerFailure("FILE", f"模型目录里缺少 open_clip_config.json：{model_dir}")
        if not any((model_dir / f).is_file() for f in WEIGHT_FILES):
            raise WorkerFailure("FILE", f"模型目录里缺少权重文件：{model_dir}")
        manifest: dict = {}
        if (model_dir / "model.json").is_file():
            try:
                manifest = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise WorkerFailure("FILE", f"model.json 无法读取：{e}") from None
        preprocess = arg(args, "preprocess", str, None) or manifest.get("preprocess") or "tol_resize"
        if preprocess not in ("tol_resize", "open_clip"):
            raise WorkerFailure("BAD_REQUEST", f"preprocess 只能是 tol_resize/open_clip：{preprocess}")
        # optional, not in the spec table: "auto" keeps fp32 weights + autocast (exactly the old
        # numerics) unless the fp32 weights would take > 35% of the GPU memory
        weights_req = arg(args, "weights_dtype", str, "auto")
        if weights_req not in ("auto", "float32", "float16"):
            raise WorkerFailure("BAD_REQUEST", f"weights_dtype 只能是 auto/float32/float16：{weights_req}")

        warnings: list[str] = []
        cuda_ok = torch.cuda.is_available()
        if device == "auto":
            device = "cuda" if cuda_ok else "cpu"
        elif device == "cuda" and not cuda_ok:
            warnings.append("CUDA 不可用，已改用 CPU")
            device = "cpu"

        key = (str(model_dir.resolve()), device, precision, preprocess, weights_req)
        if self.model is not None and key == self.key:
            return dict(self.info, cached=True)
        self._unload()

        t0 = time.perf_counter()
        total = 3
        model, preprocess_val = self._create_model(model_dir)
        model.eval()
        logit_scale = float(model.logit_scale.exp().item())
        progress(1, total)

        weights_dtype = "float32"
        if device == "cuda":
            use_half = weights_req == "float16"
            if weights_req == "auto" and precision == "fp16":
                nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
                use_half = nbytes > 0.35 * torch.cuda.get_device_properties(0).total_memory
            try:
                if use_half:
                    model = model.half()
                    weights_dtype = "float16"
                model = model.to("cuda")
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e) or weights_dtype == "float16":
                    if _is_oom(e):
                        del model
                        _free_cuda()
                        raise WorkerFailure("CUDA_OOM", "显存不足，无法加载模型（fp16 权重）") from None
                    raise
                log.warning("CUDA OOM moving fp32 weights to GPU; retrying with fp16 weights")
                model = model.to("cpu")
                _free_cuda()
                try:
                    model = model.half().to("cuda")
                    weights_dtype = "float16"
                except Exception as e2:  # noqa: BLE001
                    del model
                    _free_cuda()
                    if _is_oom(e2):
                        raise WorkerFailure("CUDA_OOM", "显存不足，无法加载模型（已尝试 fp16 权重）") from None
                    raise
        progress(2, total)

        dim = int(model.visual.output_dim)
        tol = None
        tol_dtype = None
        tol_path = model_dir / TOL_FILE
        if tol_path.is_file():
            arr = np.load(tol_path, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[0] != dim:
                del model
                _free_cuda()
                raise WorkerFailure("BAD_REQUEST", f"ToL 嵌入维度 {list(arr.shape)} 与模型维度 {dim} 不符")
            tol, tol_dtype = self._place_tol(arr, device)
        progress(3, total)

        self.model = model
        self.transform = TOL_RESIZE if preprocess == "tol_resize" else preprocess_val
        self.tokenizer = open_clip.get_tokenizer("local-dir:" + str(model_dir))
        self.tol = tol
        self.device = device
        self.autocast = device == "cuda" and precision == "fp16"
        self.key = key
        self.info = {
            "model_id": manifest.get("id") or model_dir.name,
            "dim": dim,
            "logit_scale": logit_scale,
            "n_tol": int(tol.shape[1]) if tol is not None else 0,
            "device": device,
            "device_name": self._device_name(device),
            "precision": "fp16" if (self.autocast or weights_dtype == "float16") else "fp32",
            "weights_dtype": weights_dtype,
            "tol_dtype": tol_dtype,
            "preprocess": preprocess,
            "load_s": round(time.perf_counter() - t0, 2),
            "warnings": warnings,
        }
        log.info("loaded %s on %s in %.1fs (n_tol=%d, tol %s, weights %s)", self.info["model_id"], device,
                 self.info["load_s"], self.info["n_tol"], tol_dtype, weights_dtype)
        return dict(self.info, cached=False)

    def _create_model(self, model_dir: Path) -> tuple[Any, Any]:
        spec = "local-dir:" + str(model_dir)
        try:
            return open_clip.create_model_from_pretrained(spec, return_transform=True)
        except Exception as e:  # noqa: BLE001
            log.warning("local-dir load failed (%s); falling back to config + explicit checkpoint", e)
        try:
            cfg = json.loads((model_dir / "open_clip_config.json").read_text(encoding="utf-8"))
            ckpt = next(str(model_dir / f) for f in WEIGHT_FILES if (model_dir / f).is_file())
            name = f"pbi-local-{abs(hash(str(model_dir)))}"
            open_clip.factory._MODEL_CONFIGS[name] = cfg.get("model_cfg", cfg)  # noqa: SLF001
            return open_clip.create_model_from_pretrained(name, pretrained=ckpt, return_transform=True)
        except Exception as e:  # noqa: BLE001
            raise WorkerFailure("FILE", f"无法加载模型：{type(e).__name__}: {e}") from None

    @staticmethod
    def _place_tol(arr: np.ndarray, device: str) -> tuple[torch.Tensor, str]:
        if device == "cuda":
            try:
                t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to("cuda")
                return t, "float32"
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                log.warning("CUDA OOM placing fp32 ToL; using fp16")
                _free_cuda()
            try:
                return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float16)).to("cuda"), "float16"
            except Exception as e:  # noqa: BLE001
                _free_cuda()
                if _is_oom(e):
                    raise WorkerFailure("CUDA_OOM", "显存不足，无法放入 ToL 植物嵌入") from None
                raise
        return torch.from_numpy(np.asarray(arr, dtype=np.float32)), "float32"

    # ------------------------------------------------------------------ images
    def _load_tensor(self, path: str) -> Any:
        try:
            return self.transform(load_image(path, 448))
        except FileNotFoundError:
            return FileNotFoundError("文件不存在")
        except Exception as e:  # noqa: BLE001 - reported per image
            return e

    def _encode(self, batch: torch.Tensor) -> np.ndarray:
        if self._test_oom_above is not None and batch.shape[0] > self._test_oom_above:
            raise torch.cuda.OutOfMemoryError("simulated OOM (PBI_WORKER_TEST_OOM_ABOVE)")
        x = batch.to(self.device)
        if self.info.get("weights_dtype") == "float16":
            x = x.half()
        with torch.inference_mode():
            if self.autocast:
                with torch.autocast("cuda"):
                    feats = self.model.encode_image(x)
            else:
                feats = self.model.encode_image(x)
            return F.normalize(feats.float(), dim=-1).cpu().numpy()

    def op_embed_images(self, args: dict, progress: Progress) -> dict:
        self._need_model()
        paths = str_list(args, "paths", MAX_PATHS)
        bs = arg(args, "batch_size", int, 16)
        bs = max(1, min(bs, 256))
        if self.max_batch:
            bs = min(bs, self.max_batch)
        n, dim = len(paths), self.info["dim"]
        out = np.zeros((n, dim), dtype=np.float32)
        tensors = list(self.pool.map(self._load_tensor, paths))
        failed = [i for i, t in enumerate(tensors) if isinstance(t, BaseException)]
        errors = {str(i): f"{type(tensors[i]).__name__}: {tensors[i]}" for i in failed}
        good = [i for i, t in enumerate(tensors) if not isinstance(t, BaseException)]
        done = len(failed)
        if failed:
            progress(done, n)
        pos = 0
        while pos < len(good):
            chunk = good[pos:pos + bs]
            try:
                feats = self._encode(torch.stack([tensors[i] for i in chunk]))
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                _free_cuda()
                if bs == 1:
                    raise WorkerFailure("CUDA_OOM", "显存不足：batch 已降到 1 仍然失败") from None
                bs = max(1, bs // 2)
                self.max_batch = bs
                log.warning("CUDA OOM, batch size halved to %d", bs)
                continue
            out[chunk] = feats
            pos += len(chunk)
            done += len(chunk)
            progress(done, n)
        return {"emb": encode_array(out), "failed": failed, "errors": errors, "batch_size": bs}

    # ------------------------------------------------------------------ ToL
    def op_rank_tol(self, args: dict, progress: Progress) -> dict:
        tol = self._need_tol()
        q = decode_array(arg(args, "q", dict))
        if q.ndim != 2 or q.shape[1] != tol.shape[0]:
            raise WorkerFailure("BAD_REQUEST", f"q 的形状 {list(q.shape)} 与模型维度 {tol.shape[0]} 不符")
        k = arg(args, "k", int, 3)
        k = max(1, min(k, 1000, int(tol.shape[1])))
        s = self.info["logit_scale"]
        idx_all: list[list[int]] = []
        prob_all: list[list[float]] = []
        logz_all: list[float] = []
        with torch.inference_mode():
            for start in range(0, q.shape[0], RANK_CHUNK):
                x = torch.from_numpy(q[start:start + RANK_CHUNK]).to(self.device)
                logits = (x.to(tol.dtype) @ tol).float() * s
                log_z = torch.logsumexp(logits, dim=1)
                top = torch.topk(logits, k=k, dim=1)
                prob = torch.exp(top.values - log_z[:, None])
                idx_all += top.indices.cpu().tolist()
                prob_all += prob.cpu().tolist()
                logz_all += log_z.cpu().tolist()
        return {"idx": idx_all, "prob": prob_all, "log_z": logz_all}

    def _tol_rows(self, idx: list[int]) -> np.ndarray:
        tol = self._need_tol()
        n = int(tol.shape[1])
        bad = [i for i in idx if not 0 <= i < n]
        if bad:
            raise WorkerFailure("BAD_REQUEST", f"ToL 下标越界：{bad[:5]}")
        if not idx:
            return np.zeros((0, tol.shape[0]), dtype=np.float32)
        sel = torch.as_tensor(idx, dtype=torch.long, device=tol.device)
        return tol.index_select(1, sel).T.float().cpu().numpy()

    def op_tol_rows(self, args: dict, progress: Progress) -> dict:
        return {"rows": encode_array(self._tol_rows(int_list(args, "idx")))}

    # ------------------------------------------------------------------ text
    def _text_embed(self, names: list[str], progress: Progress | None = None) -> np.ndarray:
        self._need_model()
        out = np.zeros((len(names), self.info["dim"]), dtype=np.float32)
        for i, name in enumerate(names):
            tokens = self.tokenizer(render(name)).to(self.device)
            try:
                with torch.inference_mode():
                    f = F.normalize(self.model.encode_text(tokens).float(), dim=-1).mean(0)
                    f = f / f.norm()
            except Exception as e:  # noqa: BLE001
                if _is_oom(e):
                    _free_cuda()
                    raise WorkerFailure("CUDA_OOM", "显存不足：文本编码失败") from None
                raise
            out[i] = f.cpu().numpy()
            if progress:
                progress(i + 1, len(names))
        return out

    def op_text_embed(self, args: dict, progress: Progress) -> dict:
        names = str_list(args, "names", MAX_NAMES)
        return {"emb": encode_array(self._text_embed(names, progress))}

    def op_label_embeddings(self, args: dict, progress: Progress) -> dict:
        """Label matrix rows in one call: ToL row where idx[i] >= 0, else the text embedding of names[i]."""
        names = arg(args, "names", list)
        idx = int_list(args, "idx") if args.get("idx") is not None else [-1] * len(names)
        if len(idx) != len(names) or not all(isinstance(x, str) for x in names):
            raise WorkerFailure("BAD_REQUEST", "names 和 idx 必须等长，names 为字符串列表")
        text_pos = [i for i, j in enumerate(idx) if j < 0]
        if len(text_pos) > MAX_NAMES:
            raise WorkerFailure("BAD_REQUEST", f"一次最多文本编码 {MAX_NAMES} 个名字，收到 {len(text_pos)} 个")
        self._need_model()
        out = np.zeros((len(names), self.info["dim"]), dtype=np.float32)
        tol_pos = [i for i, j in enumerate(idx) if j >= 0]
        if tol_pos:
            out[tol_pos] = self._tol_rows([idx[i] for i in tol_pos])
        if text_pos:
            out[text_pos] = self._text_embed([names[i] for i in text_pos], progress)
        return {"emb": encode_array(out), "source": ["tol" if j >= 0 else "text" for j in idx]}
