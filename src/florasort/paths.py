"""Data directory layout (SPEC 4.1 / 4.2) and locations of bundled files."""
from __future__ import annotations

import dataclasses
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

APP_DIRNAME = "FloraSort"
OLD_DIRNAME = "PlantBatchID"                         # the program's name before 1.0
_PKG_DIR = Path(__file__).resolve().parent          # src/florasort
_SRC_DIR = _PKG_DIR.parent                           # src
_REPO_DIR = _SRC_DIR.parent                          # project root (dev only)

FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _bundle_dir() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))


def exe_dir() -> Path:
    return Path(sys.executable).resolve().parent


@dataclass(frozen=True)
class Paths:
    root: Path
    config_file: Path
    secrets_file: Path
    quota_file: Path
    logs: Path
    run: Path
    cache: Path
    models: Path
    runtime: Path
    checklists: Path
    library: Path
    layers: Path
    batches: Path
    exports: Path
    diag: Path
    tmp: Path

    @classmethod
    def resolve(cls, home: str | None = None) -> "Paths":
        """--home / PBI_HOME > <exe dir>\\data when portable.txt sits next to the exe >
        %LOCALAPPDATA%\\FloraSort, or ...\\PlantBatchID when only that exists: models, batches and settings
        from before the new name stay where they are (gigabytes, with absolute paths inside)."""
        if home:
            root = Path(home)
        elif os.environ.get("PBI_HOME"):
            root = Path(os.environ["PBI_HOME"])
        elif is_frozen() and (exe_dir() / "portable.txt").exists():
            root = exe_dir() / "data"
        else:
            base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            root, old = base / APP_DIRNAME, base / OLD_DIRNAME
            if not (root / "batches").is_dir() and (old / "batches").is_dir():      # made at the first start
                root = old
        return cls.from_root(root)

    @classmethod
    def from_root(cls, root, models: Path | None = None, runtime: Path | None = None) -> "Paths":
        root = Path(os.path.abspath(os.path.expanduser(str(root))))
        cache = root / "cache"
        return cls(
            root=root, config_file=root / "config.json", secrets_file=root / "secrets.json",
            quota_file=root / "quota.json", logs=root / "logs", run=root / "run", cache=cache,
            models=Path(models) if models else root / "models",
            runtime=Path(runtime) if runtime else root / "runtime",
            checklists=root / "checklists", library=root / "library", layers=root / "layers",
            batches=root / "batches", exports=root / "exports", diag=root / "diag", tmp=cache / "tmp",
        )

    def apply_overrides(self, config: "Config") -> "Paths":
        """config.paths.models_dir / runtime_dir (absolute paths) relocate those two folders."""
        changes = {}
        for field, key in (("models", "paths.models_dir"), ("runtime", "paths.runtime_dir")):
            value = config.get(key)
            if value and os.path.isabs(value):
                changes[field] = Path(value)
        return dataclasses.replace(self, **changes) if changes else self

    def ensure(self) -> None:
        for d in (self.root, self.logs, self.run, self.cache, self.heic, self.tmp, self.models,
                  self.runtime, self.checklists, self.library, self.layers, self.batches,
                  self.exports, self.diag):
            d.mkdir(parents=True, exist_ok=True)

    # Convenience locations inside the tree (not part of the frozen field list).
    @property
    def heic(self) -> Path:
        return self.cache / "heic"

    @property
    def server_json(self) -> Path:
        return self.run / "server.json"

    @property
    def webview(self) -> Path:
        return self.run / "webview"

    @property
    def app_log(self) -> Path:
        return self.logs / "app.log"


def resource(rel: str) -> Path:
    """Bundled read-only file. Dev: src/florasort/resources/<rel> (wcvp.sqlite lives in
    data_bundled/); frozen: _MEIPASS/florasort/resources/<rel> (wcvp.sqlite in _MEIPASS/data/)."""
    rel = rel.replace("\\", "/").lstrip("/")
    if is_frozen():
        if rel == "wcvp.sqlite":
            return _bundle_dir() / "data" / "wcvp.sqlite"
        return _bundle_dir() / "florasort" / "resources" / rel
    if rel == "wcvp.sqlite":
        return _REPO_DIR / "data_bundled" / "wcvp.sqlite"
    return _PKG_DIR / "resources" / rel


def ui_dir() -> Path:
    if is_frozen():
        return _bundle_dir() / "florasort" / "ui"
    return _PKG_DIR / "ui"


def worker_script() -> Path:
    if is_frozen():
        return _bundle_dir() / "pbi_worker" / "run_worker.py"
    return _SRC_DIR / "pbi_worker" / "run_worker.py"


def long_path(p: str) -> str:
    """Add the \\\\?\\ prefix to paths of 240+ characters so Win32 calls accept them."""
    p = str(p)
    if len(p) < 240 or p.startswith("\\\\?\\") or os.name != "nt":
        return p
    p = os.path.abspath(p)
    if p.startswith("\\\\"):
        return "\\\\?\\UNC\\" + p[2:]
    return "\\\\?\\" + p


def why_read_only(folder: str) -> str:
    """"" when files can be made and deleted in this folder, else the reason. os.access() is always True for a folder
    on Windows (and tempfile then tries 10,000 names), so a file is made that Windows deletes when it is closed."""
    name = f".florasort-{os.getpid()}-{os.urandom(4).hex()}.tmp"
    try:
        os.close(os.open(long_path(os.path.join(folder, name)), os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_TEMPORARY", 0)))
        return ""
    except PermissionError:
        return "没有写入权限"
    except OSError as exc:
        return exc.strerror or type(exc).__name__


def is_cloud_only(p: str) -> bool:
    """True for OneDrive/cloud placeholders whose content is not on disk (reading would download)."""
    try:
        attrs = getattr(os.stat(long_path(p)), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attrs & (FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | FILE_ATTRIBUTE_OFFLINE))
