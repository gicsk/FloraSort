"""Hardware detection and the model / runtime recommendation of SPEC 5.4 and 8.6.

detect() is best effort and never raises: missing tools or registry keys just leave fields empty.
recommend() is pure (works on the dict detect() returns), so it is unit-tested with synthetic input.
"""
from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NVIDIA_SMI_TIMEOUT = 5
MIN_CUDA_DRIVER = 570              # CUDA 12.8 wheels need driver >= 570 (R570)
DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
# Free space a managed runtime needs (SPEC 8.5 step 1), MB.
RUNTIME_DISK_MB = {"cu128": 8 * 1024, "cpu": 1536}
# Memory sizes are reported a little below the nominal size (8 GB card -> 8188 MiB, firmware
# reserved RAM...), so "at least N GB" compares against N * 1024 * _TOL.
_TOL = 0.92
_VENDORS = (("nvidia", ("nvidia", "geforce", "quadro", "tesla", "rtx")),
            ("amd", ("amd", "radeon", "ati ")),
            ("intel", ("intel", "arc ", "iris", "uhd graphics")))
_PCI_VENDOR = {"10de": "nvidia", "1002": "amd", "1022": "amd", "8086": "intel"}
_SKIP_ADAPTERS = ("microsoft basic", "remote display", "virtual display", "parsec", "displaylink",
                  "citrix", "vmware", "virtualbox", "hyper-v", "spacedesk", "idd")


# ----------------------------------------------------------------------------------- detection
def detect(disk_path: str | os.PathLike | None = None) -> dict:
    """{"gpus":[{"name","vram_mb","driver","vendor"}], "ram_mb", "cpus", "disk_free_mb", ...}.

    disk_free_mb is measured on `disk_path` (default: the FloraSort data directory, or its
    nearest existing parent)."""
    gpus = _nvidia_gpus()
    seen_nvidia = any(g["vendor"] == "nvidia" for g in gpus)
    for g in _registry_gpus():
        if g["vendor"] == "nvidia" and seen_nvidia:
            continue  # nvidia-smi already reported these, with exact VRAM and driver
        gpus.append(g)
    ram_mb, ram_avail_mb = _ram_mb()
    return {
        "gpus": gpus,
        "ram_mb": ram_mb,
        "ram_avail_mb": ram_avail_mb,
        "cpus": os.cpu_count() or 1,
        "disk_free_mb": _disk_free_mb(disk_path),
        "disk_path": str(_existing_dir(disk_path) or ""),
        "nvidia_smi": seen_nvidia,
        "os": _os_name(),
    }


def find_nvidia_smi() -> str | None:
    cands = [shutil.which("nvidia-smi")]
    windir = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    cands.append(os.path.join(windir, "System32", "nvidia-smi.exe"))
    pf = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files"
    cands.append(os.path.join(pf, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"))
    return next((c for c in cands if c and os.path.isfile(c)), None)


def parse_nvidia_smi(text: str) -> list[dict]:
    """Rows of `--query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.rsplit(",", 2)]
        if len(parts) != 3 or not parts[0]:
            continue
        name, mem, driver = parts
        try:
            vram = int(float(mem))
        except ValueError:
            vram = 0
        gpus.append({"name": name, "vram_mb": vram, "driver": driver, "vendor": "nvidia"})
    return gpus


def _nvidia_gpus() -> list[dict]:
    exe = find_nvidia_smi()
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, timeout=NVIDIA_SMI_TIMEOUT,
                             creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        log.info("nvidia-smi failed: %s", exc)
        return []
    if out.returncode != 0:
        log.info("nvidia-smi exit %s: %s", out.returncode, out.stderr[:200])
        return []
    return parse_nvidia_smi(out.stdout.decode("utf-8", "replace"))


def vendor_of(name: str, pci_id: str = "") -> str:
    m = re.search(r"VEN_([0-9A-Fa-f]{4})", pci_id or "")
    if m and m.group(1).lower() in _PCI_VENDOR:
        return _PCI_VENDOR[m.group(1).lower()]
    low = (name or "").lower() + " "
    for vendor, keys in _VENDORS:
        if any(k in low for k in keys):
            return vendor
    return "other"


def nvidia_driver_from_windows(version: str) -> str:
    """Windows driver version "32.0.15.6214" -> NVIDIA's "562.14" (last five digits)."""
    digits = "".join(version.split(".")[-2:]) if version.count(".") >= 3 else ""
    if len(digits) < 5 or not digits.isdigit():
        return version
    tail = digits[-5:]
    return f"{int(tail[:3])}.{tail[3:]}"


def _registry_gpus() -> list[dict]:
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []
    gpus = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DISPLAY_CLASS)
    except OSError:
        return []
    with root:
        for i in range(64):
            try:
                sub = winreg.EnumKey(root, i)
            except OSError:
                break
            if not re.fullmatch(r"\d{4}", sub):
                continue
            try:
                with winreg.OpenKey(root, sub) as key:
                    vals = {}
                    for name in ("DriverDesc", "DriverVersion", "MatchingDeviceId",
                                 "HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                        try:
                            vals[name] = winreg.QueryValueEx(key, name)[0]
                        except OSError:
                            pass
            except OSError:
                continue
            desc = str(vals.get("DriverDesc") or "").strip()
            if not desc or any(s in desc.lower() for s in _SKIP_ADAPTERS):
                continue
            vram = _reg_bytes(vals.get("HardwareInformation.qwMemorySize")) or \
                _reg_bytes(vals.get("HardwareInformation.MemorySize"))
            vendor = vendor_of(desc, str(vals.get("MatchingDeviceId") or ""))
            driver = str(vals.get("DriverVersion") or "")
            if vendor == "nvidia":
                driver = nvidia_driver_from_windows(driver)
            gpus.append({"name": desc, "vram_mb": int(vram // (1024 * 1024)) if vram else 0,
                         "driver": driver, "vendor": vendor})
    # the same adapter can appear under several keys (e.g. after driver updates)
    uniq, seen = [], set()
    for g in gpus:
        k = (g["name"], g["vram_mb"])
        if k not in seen:
            seen.add(k)
            uniq.append(g)
    return uniq


def _reg_bytes(value) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, (bytes, bytearray)) and value:
        return int.from_bytes(bytes(value)[:8], "little")
    return 0


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _ram_mb() -> tuple[int, int]:
    """(installed RAM MB, available MB). Installed size comes from
    GetPhysicallyInstalledSystemMemory (what the user bought), falling back to the OS-visible total."""
    if sys.platform != "win32":
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            return int(total // 2**20), 0
        except (ValueError, OSError, AttributeError):
            return 0, 0
    total = avail = 0
    try:
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total, avail = int(st.ullTotalPhys // 2**20), int(st.ullAvailPhys // 2**20)
    except (OSError, AttributeError):
        pass
    try:
        kb = ctypes.c_ulonglong(0)
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)) and kb.value:
            total = max(total, int(kb.value // 1024))
    except (OSError, AttributeError):
        pass
    return total, avail


def _existing_dir(path) -> Path | None:
    if path is None:
        try:
            from ..paths import Paths
            path = Paths.resolve().root
        except Exception:  # noqa: BLE001 - detection must not fail
            path = Path.home()
    p = Path(path)
    for cand in (p, *p.parents):
        if cand.is_dir():
            return cand
    return None


def _disk_free_mb(path) -> int:
    d = _existing_dir(path)
    if d is None:
        return 0
    try:
        return int(shutil.disk_usage(d).free // 2**20)
    except OSError:
        return 0


def _os_name() -> str:
    try:
        import platform
        return f"{platform.system()} {platform.release()} ({platform.version()})"
    except Exception:  # noqa: BLE001
        return sys.platform


# ------------------------------------------------------------------------------ recommendation
def _ge(value_mb: float, gb: float) -> bool:
    return value_mb >= gb * 1024 * _TOL


def driver_major(driver: str) -> int:
    m = re.match(r"\s*(\d+)", driver or "")
    return int(m.group(1)) if m else 0


def best_nvidia(hw: dict) -> dict | None:
    nv = [g for g in hw.get("gpus") or [] if g.get("vendor") == "nvidia"]
    return max(nv, key=lambda g: g.get("vram_mb") or 0) if nv else None


def _load_registry() -> list[dict]:
    try:
        import json

        from ..paths import resource
        with open(resource("models.json"), encoding="utf-8") as fh:
            data = json.load(fh)
        return list(data.get("models") or []) if isinstance(data, dict) else list(data)
    except Exception:  # noqa: BLE001 - recommendation still works without the registry
        return []


def recommend(hw: dict, registry: list[dict] | None = None) -> dict:
    """{"model_id": "bioclip-2"|"bioclip-1"|None, "runtime_variant": "cu128"|"cpu", "notes": [...],
    "fp16": bool, "gpu": name|None, "models": {id: {"level", "note"}}} following SPEC 8.6."""
    registry = _load_registry() if registry is None else registry
    notes: list[str] = []
    ram = float(hw.get("ram_mb") or 0)
    nv = best_nvidia(hw)
    drv = driver_major(nv.get("driver", "")) if nv else 0
    cuda_ok = bool(nv) and drv >= MIN_CUDA_DRIVER
    variant = "cu128" if cuda_ok else "cpu"
    vram = float(nv.get("vram_mb") or 0) if cuda_ok else 0.0
    fp16 = False

    if nv and not cuda_ok:
        shown = nv.get("driver") or "未知"
        notes.append(f"NVIDIA 显卡驱动版本 {shown} 低于 {MIN_CUDA_DRIVER}，GPU 版运行环境用不了显卡；"
                     f"建议先更新显卡驱动。暂时推荐 CPU 版运行环境。")
    others = [g for g in hw.get("gpus") or [] if g.get("vendor") in ("amd", "intel")]
    if not nv and others:
        notes.append("AMD / Intel 显卡暂不支持加速（计划以后通过 DirectML 支持），BioCLIP 会用 CPU 运行。")

    by_id = {m.get("id"): m for m in registry if isinstance(m, dict)}
    disk = float(hw.get("disk_free_mb") or 0)

    def need_mb(mid: str) -> float:
        return float((by_id.get(mid) or {}).get("install_peak_mb") or 0) + RUNTIME_DISK_MB[variant]

    if cuda_ok and _ge(vram, 6):
        big_ok = _ge(ram, 16) and _ge(vram, 8) and "bioclip-2.5" in by_id
        if big_ok and disk and need_mb("bioclip-2.5") and disk < need_mb("bioclip-2.5") and "bioclip-2" in by_id:
            model = "bioclip-2"
            notes.append("显卡够用 BioCLIP 2.5，但磁盘空间不够，推荐大小约一半的 BioCLIP 2。")
        elif big_ok:
            model = "bioclip-2.5"
            notes.append("想少下载、少占空间，也可以选 BioCLIP 2（大小约一半，稍快）。")
        elif _ge(ram, 16) and _ge(vram, 8):
            model = "bioclip-2"
        elif _ge(ram, 16):
            model = "bioclip-2"
            notes.append("BioCLIP 2.5 在 6 GB 显存上也能跑（实测显存峰值约 3.5 GB），只是下载更大、稍慢。")
        elif _ge(ram, 8):
            model = "bioclip-2"
            notes.append("内存不足 16 GB：BioCLIP 2 可以用，但一次处理很多照片时可能较慢。")
        else:
            model = "bioclip-1"
            notes.append("内存不足 8 GB：推荐体积最小的 BioCLIP（2024）。")
    elif cuda_ok and _ge(vram, 4):
        model, fp16 = "bioclip-2", True
        notes.append("显存 4–6 GB：推荐 BioCLIP 2，以 fp16 运行。")
    elif cuda_ok and _ge(ram, 8):
        model = "bioclip-1"
        notes.append("显存不足 4 GB：推荐体积最小的 BioCLIP（2024）。")
    elif _ge(ram, 8):
        model = "bioclip-1"
        notes.append("没有可用的 NVIDIA 显卡：推荐 BioCLIP（2024），CPU 也能跑；BioCLIP 2 也能用，但较慢。")
    else:
        model = None
        notes.append("内存不足 8 GB。只用 Pl@ntNet 也能正常识别。")

    if model and disk:
        need = need_mb(model)
        if need and disk < need:
            notes.append(f"数据目录所在磁盘剩余约 {disk / 1024:.1f} GB，安装运行环境和模型约需 {need / 1024:.1f} GB；"
                         f"可以在设置里把模型目录和运行环境目录改到其他磁盘。")

    levels = {mid: _model_level(m, cuda_ok, vram, ram) for mid, m in by_id.items()}
    if model in levels:
        levels[model] = {"level": "recommended", "note": "推荐" + ("（fp16）" if fp16 else "")}
    return {"model_id": model, "runtime_variant": variant, "notes": notes, "fp16": fp16,
            "gpu": nv.get("name") if nv else None, "cuda_driver_ok": cuda_ok, "models": levels}


def _model_level(m: dict, cuda_ok: bool, vram: float, ram: float) -> dict:
    req, mini = m.get("requires") or {}, m.get("minimum") or {}
    if ram and not _ge(ram, float(mini.get("ram_gb") or 0)):
        return {"level": "not_recommended", "note": f"内存至少需要 {mini.get('ram_gb')} GB"}
    if cuda_ok and _ge(vram, float(req.get("vram_gb") or 0)):
        return {"level": "ok", "note": "配置满足"}
    if cuda_ok and _ge(vram, float(mini.get("vram_gb") or 0)) and float(mini.get("vram_gb") or 0) > 0:
        return {"level": "ok", "note": "显存偏小，以 fp16 运行"}
    if m.get("cpu_ok", True):
        if not cuda_ok and float(req.get("vram_gb") or 0) <= 2:
            return {"level": "ok", "note": "CPU 可用"}
        return {"level": "slow", "note": "可以用 CPU 运行，但较慢"}
    return {"level": "not_recommended", "note": "需要显存更大的 NVIDIA 显卡"}
