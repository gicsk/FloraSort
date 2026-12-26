"""Find Python interpreters on this computer that already have torch and open_clip (SPEC 8.5
addendum), so "使用已有的 Python" works without the user typing a path.

Only files are looked at (site-packages folders and *.dist-info names); no interpreter is started,
so the whole search takes a few seconds at most. Places searched:
  * conda: ~/.conda/environments.txt and the usual install folders (anaconda3, miniconda3,
    miniforge3, mambaforge under the user folder, LOCALAPPDATA and PROGRAMDATA) with their envs;
  * python.org installs (LOCALAPPDATA/Programs/Python/Python3*) and the Python launcher (py -0p);
  * python.exe on PATH;
  * virtual environments (folders with pyvenv.cfg) under the user folder, up to 4 levels deep,
    and up to 2 levels deep on the other fixed drives. A venv created with
    --system-site-packages also sees its base interpreter's packages.
The result is a hint: RuntimeManager.use_python() still starts the real worker before saving.
"""
from __future__ import annotations

import logging
import os
import re
import string
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

CONDA_NAMES = ("anaconda3", "miniconda3", "miniforge3", "mambaforge", "Anaconda3", "Miniconda3")
WALK_SKIP = {"appdata", "node_modules", "$recycle.bin", "system volume information", "windows",
             "program files", "program files (x86)", "programdata", ".git", "__pycache__", "site-packages",
             ".cache", ".conda", "anaconda3", "miniconda3", "go", ".cargo", ".rustup", ".npm"}
_DIST = re.compile(r"^(?P<name>[A-Za-z0-9_.\-]+?)-(?P<ver>[^-]+)\.dist-info$")


def _norm(p) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def _read_cfg(prefix: Path) -> dict[str, str]:
    out = {}
    try:
        for line in (prefix / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip().lower()] = v.strip()
    except OSError:
        pass
    return out


def _exe_of(prefix: Path) -> Path | None:
    for c in (prefix / "python.exe", prefix / "Scripts" / "python.exe"):
        if c.is_file():
            return c
    return None


def _prefix_of(exe: Path) -> Path:
    d = exe.parent
    return d.parent if d.name.lower() == "scripts" and (d.parent / "pyvenv.cfg").is_file() else d


def _dist_versions(site: Path) -> dict[str, str]:
    """{normalised distribution name: version} from the *.dist-info folders of one site-packages."""
    out = {}
    try:
        for e in os.scandir(site):
            m = _DIST.match(e.name)
            if m:
                out[m.group("name").lower().replace("_", "-")] = m.group("ver")
    except OSError:
        pass
    return out


def inspect_prefix(prefix: Path) -> dict | None:
    """{"python","prefix","kind","python_version","torch","cuda","open_clip","usable","note"} or None."""
    exe = _exe_of(prefix)
    if exe is None:
        return None
    cfg = _read_cfg(prefix)
    sites = [prefix / "Lib" / "site-packages"]
    kind = "venv" if cfg else ("conda" if (prefix / "conda-meta").is_dir() else "python")
    if cfg.get("include-system-site-packages", "").lower() == "true" and cfg.get("home"):
        sites.append(Path(cfg["home"]) / "Lib" / "site-packages")
    found: dict[str, str] = {}
    for s in reversed(sites):         # the venv's own packages win over the base's
        found.update(_dist_versions(s))
    pyver = cfg.get("version") or cfg.get("version_info") or ""
    if not pyver:
        dll = next((p.name for p in prefix.glob("python3*.dll") if p.name.lower() != "python3.dll"), "")
        m = re.match(r"python3(\d+)\.dll", dll, re.I)
        pyver = f"3.{m.group(1)}" if m else ""
    torch = found.get("torch")
    oc = found.get("open-clip-torch")
    if not torch and not oc:
        return None
    note = ""
    if not torch:
        note = "缺 torch"
    elif not oc:
        note = "缺 open_clip_torch（在这个 Python 里运行 python -m pip install open_clip_torch 后可用）"
    elif not oc.startswith("3."):
        note = f"open_clip_torch 是 {oc}，需要 3.x"
    return {"python": str(exe), "prefix": str(prefix), "kind": kind, "python_version": pyver.split()[0] if pyver else "",
            "torch": torch, "cuda": ("+cu" in torch) if torch else None, "open_clip": oc,
            "usable": bool(torch and oc and oc.startswith("3.")), "note": note}


def _conda_prefixes(home: Path) -> list[Path]:
    out: list[Path] = []
    try:
        for line in (home / ".conda" / "environments.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                out.append(Path(line.strip()))
    except OSError:
        pass
    bases = [home]
    for env in ("LOCALAPPDATA", "PROGRAMDATA", "USERPROFILE"):
        if os.environ.get(env):
            bases.append(Path(os.environ[env]))
    for b in bases:
        for n in CONDA_NAMES:
            root = b / n
            if root.is_dir():
                out.append(root)
                try:
                    out.extend(p for p in (root / "envs").iterdir() if p.is_dir())
                except OSError:
                    pass
    return out


def _launcher_prefixes() -> list[Path]:
    out: list[Path] = []
    local = os.environ.get("LOCALAPPDATA")
    if local:
        try:
            out.extend(p for p in (Path(local) / "Programs" / "Python").iterdir() if p.is_dir())
        except OSError:
            pass
    try:
        r = subprocess.run(["py", "-0p"], capture_output=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            m = re.search(r"([A-Za-z]:\\.*python\.exe)\s*$", line.strip())
            if m:
                out.append(_prefix_of(Path(m.group(1))))
    except (OSError, subprocess.SubprocessError):
        pass
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d and "windowsapps" not in d.lower():
            exe = Path(d.strip('"')) / "python.exe"
            if exe.is_file():
                out.append(_prefix_of(exe))
    return out


def _walk_venvs(root: Path, max_depth: int, deadline: float) -> list[Path]:
    out: list[Path] = []
    stack = [(root, 0)]
    while stack and time.monotonic() < deadline:
        d, depth = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        if any(e.name == "pyvenv.cfg" for e in entries):
            out.append(d)
            continue
        if depth >= max_depth:
            continue
        for e in entries:
            name = e.name.lower()
            try:
                if not e.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if name in WALK_SKIP or name.startswith("onedrive") or name.startswith("$") \
                    or (name.startswith(".") and name not in (".venv", ".env", ".virtualenvs")):
                continue
            stack.append((Path(e.path), depth + 1))
    return out


def _fixed_drives() -> list[Path]:
    if os.name != "nt":
        return []
    try:
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        get_type = ctypes.windll.kernel32.GetDriveTypeW
    except (OSError, AttributeError):
        return []
    out = []
    for i, letter in enumerate(string.ascii_uppercase):
        if mask & (1 << i) and letter != "C":
            root = f"{letter}:\\"
            if get_type(root) == 3:          # DRIVE_FIXED
                out.append(Path(root))
    return out


def discover(exclude: list[str] | None = None, time_budget: float = 6.0) -> list[dict]:
    """Interpreters that have torch and/or open_clip, usable ones first (GPU, newer torch first)."""
    t0 = time.monotonic()
    home = Path.home()
    prefixes: list[Path] = []
    prefixes += _conda_prefixes(home)
    prefixes += _launcher_prefixes()
    deadline = t0 + time_budget
    prefixes += _walk_venvs(home, 4, deadline)
    for drive in _fixed_drives():
        prefixes += _walk_venvs(drive, 2, deadline)
    skip = {_norm(x) for x in exclude or []}
    out, seen = [], set()
    for p in prefixes:
        key = _norm(p)
        if key in seen:
            continue
        seen.add(key)
        info = inspect_prefix(p)
        if info is None or _norm(info["python"]) in skip:
            continue
        out.append(info)

    def order(x):
        tv = re.findall(r"\d+", x.get("torch") or "0")
        return (not x["usable"], not x.get("cuda"), [-int(n) for n in tv[:3]], x["python"].lower())
    out.sort(key=order)
    log.info("found %d Python(s) with torch/open_clip in %.1f s", len(out), time.monotonic() - t0)
    return out
