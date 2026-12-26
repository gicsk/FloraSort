"""Reference library (SPEC 4.10 / 5.2 / 6.5): the user's already identified photos.

Folders whose names contain a scientific name ("Cymbidium ensifolium 建兰") label every photo
below them (nearest such ancestor wins, as in the legacy ``index_archive.py``). The library gives
Chinese names, existing species folders and archive family folders, and - once its photos are
embedded with the active BioCLIP model - the gallery boost (``Gallery.gallery_sims``).

Files: <data>/library/library.json (roots, exclude, archive_root) and index.json (scan result).
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .errors import BadInput, Cancelled, PbiError
from .fsutil import now_iso, read_json, write_json
from .names.parse import FAMILY_DIR, is_family_dir, parse_genus, parse_name
from .paths import FILE_ATTRIBUTE_OFFLINE, FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS, long_path

if TYPE_CHECKING:
    from .cache import EmbedCache

log = logging.getLogger(__name__)

# Conserved alternative family names (same family, older spelling) used in some archive folders
FAMILY_ALIASES = {"Asteraceae": "Compositae", "Poaceae": "Gramineae", "Arecaceae": "Palmae",
                  "Apiaceae": "Umbelliferae", "Clusiaceae": "Guttiferae", "Lamiaceae": "Labiatae",
                  "Brassicaceae": "Cruciferae", "Fabaceae": "Leguminosae"}
FALLBACK_FOLDER = "1 未分类"
DEFAULT_EXCLUDE = ["未鉴定"]     # also matches numbered names such as "0 未鉴定"
DEFAULT_PATTERN = "{accepted} {cn}"
DEFAULT_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")
MAX_UNPARSED = 200
EMBED_CHUNK = 256
_CLOUD_BITS = FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
_BAD_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_FAMILY_DIRS_TTL = 60.0
_NUM_PREFIX = re.compile(r"^[\d\s._\-、()（）]+")                      # "0 未鉴定", "01-未鉴定"
# "建兰 (2)", "建兰_02", "建兰-3"; each digit run is maximal (?!\d), so no catastrophic backtracking
_NUM_SUFFIX = re.compile(r"(?:[\s._\-]*(?:\(\d+\)|（\d+）|\d+(?!\d)))+$")
_CJK_ONLY = re.compile(r"[一-鿿]{2,}")


def _bare(name: str) -> str:
    """A folder name without its leading numbering, casefolded: "0 未鉴定" -> "未鉴定"."""
    return _NUM_PREFIX.sub("", name).strip().casefold()


def _excluded(name: str, excl_names: set[str]) -> bool:
    """Excluded by name, also when only the numbering differs ("未鉴定" excludes "0 未鉴定")."""
    n = name.casefold()
    return n in excl_names or (bool(_bare(name)) and _bare(name) in excl_names)


def _cn_only_name(name: str) -> str:
    """The Chinese name of a folder or photo named only in Chinese ("建兰", "03 建兰 (2)"), else ""."""
    text = _NUM_SUFFIX.sub("", _NUM_PREFIX.sub("", name)).strip()
    return text if _CJK_ONLY.fullmatch(text) else ""


def _genus_dir(path: str) -> bool:
    """A folder for plants named only to the genus ("Ficus sp. 榕属"): no reference photos, but its name is right."""
    g = parse_genus(os.path.basename(path))
    return bool(g and g["marked"])


class _NullJob:
    def stage(self, *a, **k): pass
    def progress(self, *a, **k): pass
    def warn(self, msg): log.warning(msg)
    def check(self): pass


class _CheckOnly:
    """Job view for a callee: forwards check() / warn() and incremental progress (``inc``,
    ``message``); ignores its stages and absolute done / total, so the caller's stage stays."""

    def __init__(self, job):
        self._job = job

    def stage(self, *a, **k): pass

    def progress(self, done=None, *, inc: int = 0, total=None, message: str | None = None):
        if inc or message:
            self._job.progress(inc=inc, message=message)

    def warn(self, msg):
        self._job.warn(msg)

    def check(self):
        self._job.check()

    @property
    def cancel_requested(self) -> bool:
        return bool(getattr(self._job, "cancel_requested", False))


# -- file helpers -------------------------------------------------------------------------------------
def _cloud_only(entry: os.DirEntry) -> bool:
    """OneDrive "online-only" placeholder (reading it would download the file)."""
    try:
        attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attrs & _CLOUD_BITS)


def _fingerprint_local(path) -> str:
    """Same as imaging.fingerprint: sha1(str(size) + first 64 KiB + last 64 KiB)[:20]."""
    import hashlib
    p = long_path(str(path))
    size = os.path.getsize(p)
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(65536))
        fh.seek(max(0, size - 65536))
        h.update(fh.read(65536))
    return h.hexdigest()[:20]


def _taken_local(path) -> datetime:
    """Legacy index_archive.taken_date: EXIF DateTimeOriginal / DateTime, else the file mtime."""
    try:
        from PIL import Image
        with Image.open(long_path(str(path))) as im:
            ex = im.getexif()
            dto = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        if dto:
            return datetime.strptime(str(dto).strip()[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(os.path.getmtime(long_path(str(path))))


_helpers: dict = {}


def fingerprint(path) -> str:
    """Photo fingerprint (imaging.fingerprint when that module is importable)."""
    if "fp" not in _helpers:
        try:
            from .imaging import fingerprint as fp
        except Exception:
            fp = _fingerprint_local
        _helpers["fp"] = fp
    return _helpers["fp"](path)


def taken_iso(path) -> str:
    """Capture time as "YYYY-MM-DDTHH:MM:SS" (imaging.taken_time when importable)."""
    if "taken" not in _helpers:
        try:
            from .imaging import taken_time as tt
        except Exception:
            tt = _taken_local
        _helpers["taken"] = tt
    try:
        dt = _helpers["taken"](path)
    except Exception:
        dt = _taken_local(path)
    return dt.replace(microsecond=0).isoformat()


def safe_folder_name(name: str) -> str:
    """Drop characters Windows forbids in folder names, and trailing dots / spaces."""
    name = " ".join(_BAD_NAME_CHARS.sub("", name or "").split())
    return name.rstrip(" .")


class _Blank(dict):
    def __missing__(self, key):
        return ""


def folder_leaf(pattern: str | None, *, accepted: str, cn: str, sci: str = "", family: str = "",
                family_cn: str = "") -> str:
    """Species folder name from config.filing.folder_pattern (default "{accepted} {cn}")."""
    fields = _Blank(accepted=accepted, cn=cn or "", sci=sci or accepted, family=family, family_cn=family_cn)
    try:
        text = (pattern or DEFAULT_PATTERN).format_map(fields)
    except (ValueError, IndexError, AttributeError, KeyError):
        text = DEFAULT_PATTERN.format_map(fields)
    return safe_folder_name(text) or safe_folder_name(accepted)


def _label_dir(path: str, label_folder: str) -> str | None:
    """The ancestor folder of ``path`` named ``label_folder`` (nearest one)."""
    d = os.path.dirname(path)
    while d:
        if os.path.basename(d) == label_folder:
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent
    return None


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


# -- gallery ------------------------------------------------------------------------------------------
class Gallery:
    """Embedded library photos of one model. ``species`` is the library's full sorted species
    list (so indexes line up with ``Library.species`` / ``Library.index_of``); species without
    an embedded photo get similarity -1."""

    def __init__(self, species: list[str], photo_species: np.ndarray, photo_emb: np.ndarray,
                 photo_paths: list[str], photo_taken: list[str], model_id: str = ""):
        self.species = species
        self.photo_species = np.asarray(photo_species, dtype=np.int64)
        self.photo_emb = np.asarray(photo_emb, dtype=np.float32)
        self.photo_paths = photo_paths
        self.photo_taken = photo_taken
        self.model_id = model_id
        self._paths_arr = np.array(photo_paths, dtype=object)
        self._days = np.array([(t or "")[:10] for t in photo_taken], dtype=object)

    def __len__(self) -> int:
        return len(self.photo_paths)

    def gallery_sims(self, query_emb: np.ndarray, exclude_days=()) -> tuple[np.ndarray, np.ndarray]:
        """(best cosine per species float32 [n_species] (-1 without photos), path of each species'
        best-matching photo ("" without photos)) for the query photos [m, D]. Photos taken on
        ``exclude_days`` ("YYYY-MM-DD") are ignored, as in the legacy blind tests."""
        q = np.asarray(query_emb, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        n_species = len(self.species)
        per_species = np.full(n_species, -1.0, dtype=np.float32)
        refs = np.full(n_species, "", dtype=object)
        if not len(self.photo_paths) or not len(q):
            return per_species, refs
        best_q = (q @ self.photo_emb.T).max(axis=0).astype(np.float32)   # [n_photos]
        if exclude_days:
            best_q = np.where(np.isin(self._days, list(set(exclude_days))), np.float32(-1.0), best_q)
        np.maximum.at(per_species, self.photo_species, best_q)
        order = np.lexsort((-best_q, self.photo_species))   # by species, best photo first
        uniq, first = np.unique(self.photo_species[order], return_index=True)
        refs[uniq] = self._paths_arr[order[first]]
        return per_species, refs


# -- library ------------------------------------------------------------------------------------------
class Library:
    def __init__(self, root: Path, resolver, config):
        self.root = Path(root)
        self.resolver = resolver
        self._config = config
        if resolver and hasattr(resolver, "attach_config"):
            try:   # app.build_context gives the resolver no config; let it follow the settings
                if getattr(resolver, "config", None) is None:
                    resolver.attach_config(config)
            except Exception:
                log.exception("cannot attach config to the name resolver")
        self._lib_file = self.root / "library.json"
        self._index_file = self.root / "index.json"
        self._lock = threading.RLock()
        self._cfg = self._read_config()
        self._index: dict = {}
        self._photos: list[dict] = []
        self._species: list[str] = []
        self._basic: dict | None = None     # pos, cn_to_sci (no resolver needed)
        self._keyed: dict | None = None     # by_key, cn_by_key, folders_by_key
        self._family_dirs: tuple[float, str, dict] | None = None
        # optional {Chinese name: scientific name} from the imported checklists (set by app.py),
        # used for folders and photos named only in Chinese
        self.cn_lookup = None
        self.reload()

    # -- configuration ---------------------------------------------------------------------------------
    def _read_config(self) -> dict:
        data = read_json(self._lib_file, None)
        if not isinstance(data, dict):
            data = {}
        roots = [r for r in data.get("roots") or [] if isinstance(r, str) and r]
        exclude = data.get("exclude")
        exclude = [e for e in exclude if isinstance(e, str) and e] if isinstance(exclude, list) else list(DEFAULT_EXCLUDE)
        ar = data.get("archive_root")
        if not isinstance(ar, str):          # never set: the first root ("" = cleared on purpose)
            ar = roots[0] if roots else None
        return {"roots": roots, "exclude": exclude, "archive_root": ar}

    def config(self) -> dict:
        with self._lock:
            c = self._cfg
            return {"roots": list(c["roots"]), "exclude": list(c["exclude"]), "archive_root": c["archive_root"]}

    def set_config(self, roots: list[str], exclude: list[str], archive_root: str | None) -> dict:
        """Validate and save library.json. ``archive_root`` None means "the first root"; "" clears
        it (no archive targets; stored as ""). Returns ``status()``."""
        if roots is None or not isinstance(roots, (list, tuple)):
            raise BadInput("roots 必须是文件夹列表")
        clean: list[str] = []
        for r in roots:
            if not isinstance(r, str):
                raise BadInput("roots 必须是文件夹列表")
            r = r.strip().strip('"').strip()
            if not r:
                continue
            if not os.path.isabs(r):
                raise BadInput(f"图库根目录必须是绝对路径：{r}")
            r = os.path.normpath(r)
            if not os.path.isdir(long_path(r)):
                raise BadInput(f"文件夹不存在：{r}")
            if _norm(r) not in {_norm(x) for x in clean}:
                clean.append(r)
        if exclude is None:
            exclude = list(DEFAULT_EXCLUDE)
        if not isinstance(exclude, (list, tuple)) or not all(isinstance(e, str) for e in exclude):
            raise BadInput("exclude 必须是文字列表")
        excl = list(dict.fromkeys(e.strip().strip('"').strip() for e in exclude if e.strip().strip('"').strip()))
        if archive_root is None:
            ar = clean[0] if clean else None
        elif not isinstance(archive_root, str):
            raise BadInput("archive_root 必须是路径或空")
        else:
            ar = archive_root.strip().strip('"').strip()
            if ar:
                if not os.path.isabs(ar):
                    raise BadInput(f"归档根目录必须是绝对路径：{ar}")
                ar = os.path.normpath(ar)
                if not os.path.isdir(long_path(ar)):
                    raise BadInput(f"文件夹不存在：{ar}")
        data = {"roots": clean, "exclude": excl, "archive_root": ar}
        write_json(self._lib_file, data)
        with self._lock:
            self._cfg = data
            self._family_dirs = None
        log.info("library config saved: %d root(s), %d name(s) excluded", len(clean), len(excl))
        return self.status()

    # -- index -------------------------------------------------------------------------------------------
    def reload(self) -> None:
        """Re-read index.json (e.g. after another process scanned)."""
        idx = read_json(self._index_file, None)
        if not isinstance(idx, dict) or not isinstance(idx.get("photos"), list):
            idx = {}
        self._set_index(idx)

    def _set_index(self, idx: dict) -> None:
        photos = [p for p in idx.get("photos") or []
                  if isinstance(p, dict) and p.get("species") and p.get("path") and p.get("fp")]
        species = sorted({p["species"] for p in photos})
        with self._lock:
            self._index = idx
            self._photos = photos
            self._species = species
            self._basic = None
            self._keyed = None

    @property
    def photos(self) -> list[dict]:
        """Labeled photos from index.json (do not mutate)."""
        return self._photos

    @property
    def species(self) -> list[str]:
        """Sorted labeled species."""
        return self._species

    def _keys(self, name: str) -> set[str]:
        if self.resolver:
            try:
                return self.resolver.same_species_keys(name)
            except Exception:
                log.exception("same_species_keys failed")
        return {"n:" + name}

    def _get_basic(self) -> dict:
        with self._lock:
            if self._basic is None:
                cn_to_sci: dict[str, str] = {}
                for p in self._photos:
                    if p.get("cn"):
                        cn_to_sci.setdefault(p["cn"], p["species"])
                self._basic = {"pos": {s: i for i, s in enumerate(self._species)}, "cn_to_sci": cn_to_sci}
            return self._basic

    def _get_keyed(self, job=None) -> dict:
        with self._lock:
            if self._keyed is not None:
                return self._keyed
            photos, species = self._photos, self._species
        if self.resolver and species:
            try:
                self.resolver.prefetch(species, job=job, stage=("names", "核对学名（GBIF）"))
            except Cancelled:
                raise
            except Exception:
                log.exception("prefetch failed")
        keys_of = {s: sorted(self._keys(s)) for s in species}
        by_key: dict[str, int] = {}
        for i, s in enumerate(species):
            for k in keys_of[s]:
                by_key.setdefault(k, i)
        cn_by_key: dict[str, str] = {}
        folders: dict[str, Counter] = defaultdict(Counter)
        infra_folders: set[str] = set()
        for p in photos:
            folder = _label_dir(p["path"], p.get("label_folder") or "") if p.get("label_folder") else None
            if folder and p.get("infra"):
                infra_folders.add(folder)
            for k in keys_of.get(p["species"], ()):
                if p.get("cn"):
                    cn_by_key.setdefault(k, p["cn"])
                if folder:
                    folders[k][folder] += 1

        def ranked(c: Counter) -> list[str]:
            # species-level folders before infraspecific ones ("Ficus hirta var. glabrescens"),
            # then most photos first; ties keep scan order
            order = {f: i for i, f in enumerate(c)}
            return sorted(c, key=lambda f: (f in infra_folders, -c[f], order[f]))

        keyed = {"by_key": by_key, "cn_by_key": cn_by_key,
                 "folders_by_key": {k: ranked(c) for k, c in folders.items()}}
        with self._lock:
            if self._photos is photos:
                self._keyed = keyed
        return keyed

    # -- queries (SPEC 5.2) ------------------------------------------------------------------------------
    def cn_name(self, sci: str) -> str:
        """Chinese name used in the library for this species (any synonym), or ""."""
        if not sci or not self._photos:
            return ""
        cn_by_key = self._get_keyed()["cn_by_key"]
        return next((cn_by_key[k] for k in sorted(self._keys(sci)) if k in cn_by_key), "")

    def cn_to_sci(self) -> dict[str, str]:
        """{Chinese name: scientific name} from folder names (first one seen wins)."""
        return dict(self._get_basic()["cn_to_sci"])

    def index_of(self, sci: str) -> int | None:
        """Index into ``species`` for a name (synonyms resolved through same_species_keys), or None."""
        if not sci or not self._species:
            return None
        pos = self._get_basic()["pos"].get(sci)
        if pos is not None:
            return pos
        by_key = self._get_keyed()["by_key"]
        return next((by_key[k] for k in sorted(self._keys(sci)) if k in by_key), None)

    def existing_folders(self, sci: str) -> list[str]:
        """Library folders already holding this species (any name; species-level folders before
        infraspecific ones, then most photos first)."""
        if not sci or not self._photos:
            return []
        folders_by_key = self._get_keyed()["folders_by_key"]
        out: list[str] = []
        for k in sorted(self._keys(sci)):
            for f in folders_by_key.get(k, []):
                if f not in out:
                    out.append(f)
        return out

    def _family_dir_map(self) -> dict:
        ar = self._cfg.get("archive_root")
        cached = self._family_dirs
        if cached and cached[1] == ar and time.monotonic() - cached[0] < _FAMILY_DIRS_TTL:
            return cached[2]
        dirs: dict[tuple[str, str], str] = {}
        if ar:
            try:
                names = sorted(os.listdir(long_path(ar)))
            except OSError:
                names = []
            for d in names:
                m = FAMILY_DIR.match(d)
                if m and os.path.isdir(long_path(os.path.join(ar, d))):
                    dirs.setdefault((m.group("cn"), m.group("latin") or ""), d)
        self._family_dirs = (time.monotonic(), ar, dirs)
        return dirs

    def family_folder(self, family: str) -> str:
        """APG IV family folder name in the archive: an existing '无患子科 Sapindaceae' style folder
        whose Chinese and Latin names both fit, else a new '中文科名 Family' name."""
        if not family:
            return FALLBACK_FOLDER
        cn = self.resolver.chinese_family(family) if self.resolver else ""
        latins = {family, FAMILY_ALIASES.get(family, "")} - {""}
        dirs = self._family_dir_map()
        for (dcn, dlatin), d in dirs.items():
            if dlatin in latins and (not cn or dcn == cn):
                return d
        if cn:   # a Chinese-only folder such as "IV 兰科" (legacy matched it through the "" alias)
            for (dcn, dlatin), d in dirs.items():
                if not dlatin and dcn == cn:
                    return d
        return safe_folder_name(f"{cn} {family}") or family

    def target_folder(self, sci: str, cn: str) -> tuple[str, bool, str]:
        """(folder, exists, note): <archive_root>/<family folder>/<accepted name 中文名>. An existing
        species folder is reused only when it already sits in that family folder; older folders
        elsewhere are reported in ``note``. ("", False, "") without an archive root."""
        ar = self._cfg.get("archive_root")
        if not ar or not sci:
            return "", False, ""
        acc = self.resolver.accepted(sci) if self.resolver else {"name": sci, "family": ""}
        fam_dir = self.family_folder(acc["family"])
        fam_path = os.path.join(ar, fam_dir)
        old = self.existing_folders(sci)
        for f in old:
            if _norm(os.path.dirname(f)) == _norm(fam_path):
                return f, True, ""
        pattern = self._config.get("filing.folder_pattern", DEFAULT_PATTERN) if self._config else DEFAULT_PATTERN
        leaf = folder_leaf(pattern, accepted=acc["name"], cn=cn, sci=sci, family=acc.get("family", ""))
        path = os.path.join(fam_path, leaf)

        def rel(f: str) -> str:
            try:
                return os.path.relpath(f, ar)
            except ValueError:   # another drive
                return f

        note = ("已有同种文件夹：" + "；".join(rel(f) for f in old[:2])) if old else ""
        return path, os.path.isdir(long_path(path)), note

    # -- scan (SPEC 6.5) ---------------------------------------------------------------------------------
    def _known_name(self, sci: str) -> bool:
        """True when the bundled WCVP knows this binomial (local lookup, no network)."""
        if not self.resolver or not hasattr(self.resolver, "in_wcvp"):
            return False
        try:
            return bool(self.resolver.in_wcvp(sci))
        except Exception:
            log.exception("WCVP lookup failed")
            return False

    def _misspelt(self, own: dict, label: dict) -> bool:
        """A photo in "Lindernia pusilla 细茎母草" named "Lindernia pusill (1).jpg" shows no other species: WCVP
        knows only the folder's name, and the two are nearly the same or have one Chinese name. (Alone the
        first says little: WCVP writes "Machilus velutinus", so "Machilus velutina" is unknown to it.)"""
        a, b = (x["species"].split(" ", 1) for x in (own, label))
        if not (own["cn_name"] and own["cn_name"] == label["cn_name"]
                or a[0] == b[0] and SequenceMatcher(None, a[1], b[1]).ratio() > 0.8):
            return False
        return not self._known_name(own["species"]) and self._known_name(label["species"])

    def _file_label(self, filename: str) -> tuple[dict | None, str]:
        """(label, Chinese-only name) read from a photo's own name: "Cymbidium ensifolium 建兰 (2).jpg"
        -> label; "建兰_02.jpg" -> (None, "建兰"); "IMG_4447.JPG" -> (None, ""). A Latin-looking name
        without Chinese must be known to WCVP, so camera names such as "Photo edited" never count."""
        stem = _NUM_SUFFIX.sub("", re.sub(r"[_\s]+", " ", os.path.splitext(filename)[0])).strip()
        p = parse_name(stem)
        if p:
            return (p if p["cn_name"] or self._known_name(p["species"]) else None), ""
        return None, _cn_only_name(stem)

    def scan(self, job=None) -> dict:
        """Walk the roots and label each photo by its own name or its nearest scientific-name
        ancestor folder (folders and photos named only in Chinese are looked up afterwards), write
        index.json. Cloud-only placeholders are skipped (counted); unchanged files keep their
        fingerprint from the previous index."""
        job = job or _NullJob()
        cfg = self.config()
        roots = cfg["roots"]
        if not roots:
            raise BadInput("还没有设置参考图库的根目录")
        exts = tuple(e.lower() for e in (self._config.get("photo_exts", DEFAULT_EXTS) if self._config else DEFAULT_EXTS))
        excl_names, excl_paths = set(), set()
        for e in cfg["exclude"]:
            if os.path.isabs(e):
                excl_paths.add(_norm(e))
            else:
                excl_names.add(e.casefold())
                if _bare(e):
                    excl_names.add(_bare(e))

        job.stage("list", "列出照片")
        found: list[tuple] = []            # (path, label, label_folder, top, size, mtime)
        # photos with no Latin name, only a Chinese one (folder "建兰" or file "建兰 2.jpg"):
        # (dir, path, cn, label_folder, top, size, mtime), resolved after the walk
        cn_pending: list[tuple] = []
        unparsed: list[str] = []
        seen: set[str] = set()
        n_unlabeled = n_cloud = n_dirs = n_by_file = 0
        for root in roots:
            if not os.path.isdir(long_path(root)):
                job.warn(f"图库根目录不存在，已跳过：{root}")
                continue
            # (dir, parts, label, label_folder, Chinese-only folder name, that folder)
            stack: list[tuple[str, tuple[str, ...], dict | None, str, str, str]] = [(root, (), None, "", "", "")]
            while stack:
                d, parts, label, label_folder, cn_hint, cn_folder = stack.pop()
                job.check()
                try:
                    entries = sorted(os.scandir(long_path(d)), key=lambda e: e.name)
                except OSError as exc:
                    job.warn(f"无法读取文件夹：{d}（{exc.strerror or exc}）")
                    continue
                n_dirs += 1
                top = parts[0] if parts else ""
                subdirs: list[str] = []
                for e in entries:
                    try:
                        is_dir = e.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    full = os.path.join(d, e.name)
                    if is_dir:
                        if e.name.startswith((".", "$")) or _excluded(e.name, excl_names) \
                                or (excl_paths and _norm(full) in excl_paths):
                            continue
                        subdirs.append(e.name)
                        continue
                    if not e.name.lower().endswith(exts):
                        continue
                    key = _norm(full)
                    if key in seen:
                        continue
                    seen.add(key)
                    if _cloud_only(e):
                        n_cloud += 1
                        continue
                    # the photo's own name wins when it carries another species than its folder
                    own, own_cn = self._file_label(e.name)
                    use, use_folder = label, label_folder
                    if own and (label is None or own["species"] != label["species"] and not self._misspelt(own, label)):
                        use, use_folder = own, ""
                        n_by_file += 1
                    try:
                        st = e.stat()
                    except OSError:
                        continue
                    if use is None:
                        cn = own_cn or cn_hint
                        if cn:
                            cn_pending.append((d, full, cn, cn_folder if cn == cn_hint else "", top,
                                               st.st_size, round(st.st_mtime, 3)))
                        else:
                            n_unlabeled += 1
                            if (not unparsed or unparsed[-1] != d) and not _genus_dir(d):
                                if len(unparsed) < MAX_UNPARSED:
                                    unparsed.append(d)
                        continue
                    found.append((full, use, use_folder, top, st.st_size, round(st.st_mtime, 3)))
                for name in reversed(subdirs):
                    child = parse_name(name)
                    sub_cn = _cn_only_name(name) if label is None and not child else ""
                    stack.append((os.path.join(d, name), parts + (name,),
                                  child or label, name if child else label_folder,
                                  sub_cn or (cn_hint if not child else ""),
                                  name if sub_cn else (cn_folder if not child else "")))
                job.progress(done=n_dirs, message=f"已找到 {len(found)} 张带学名的照片")

        # Chinese-only names: look them up in the library's own "学名 中文名" pairs, then in the
        # imported checklists; what stays unknown is listed as unparsed
        n_by_cn = 0
        if cn_pending:
            cn_map: dict[str, str] = {}
            if self.cn_lookup is not None:
                try:
                    cn_map.update(self.cn_lookup() or {})
                except Exception:
                    log.exception("checklist Chinese names unavailable")
            for _p, lab, *_rest in found:
                if lab.get("cn_name"):
                    cn_map[lab["cn_name"]] = lab["species"]
            for d, full, cn, folder, top, size, mtime in cn_pending:
                sci = cn_map.get(cn)
                if sci:
                    lab = parse_name(sci) or {"species": sci, "infra": ""}
                    found.append((full, {"species": lab["species"], "infra": lab.get("infra", ""), "cn_name": cn},
                                  folder, top, size, mtime))
                    n_by_cn += 1
                else:
                    n_unlabeled += 1
                    if d not in unparsed and len(unparsed) < MAX_UNPARSED and not _genus_dir(d):
                        unparsed.append(d)

        prev = {_norm(p["path"]): p for p in self._photos}
        photos: list[dict] = []
        n_reused = n_errors = 0
        job.stage("scan", "读取照片信息", total=len(found))
        for i, (path, label, label_folder, top, size, mtime) in enumerate(found):
            if i % 20 == 0:
                job.check()
                job.progress(done=i)
            old = prev.get(_norm(path))
            if old and old.get("size") == size and old.get("mtime") == mtime and old.get("fp"):
                fp, taken = old["fp"], old.get("taken") or ""
                n_reused += 1
            else:
                try:
                    fp = fingerprint(path)
                    taken = taken_iso(path)
                except OSError as exc:
                    n_errors += 1
                    if n_errors <= 20:
                        job.warn(f"无法读取照片：{path}（{exc.strerror or exc}）")
                    continue
            photos.append({"path": path, "fp": fp, "species": label["species"], "infra": label["infra"],
                           "cn": label["cn_name"], "label_folder": label_folder, "top_folder": top,
                           "family_folder": top if top and is_family_dir(top) else "",
                           "taken": taken, "size": size, "mtime": mtime})
        job.progress(done=len(found))

        idx = {"schema": 1, "scanned": now_iso(), "roots": roots, "exclude": cfg["exclude"],
               "n_files": len(found) + n_unlabeled, "n_unlabeled": n_unlabeled,
               "skipped_cloud_only": n_cloud, "n_errors": n_errors, "unparsed_dirs": unparsed,
               "photos": photos}
        write_json(self._index_file, idx, indent=None)
        self._set_index(idx)
        with self._lock:
            self._family_dirs = None
        species = self._species
        if self.resolver and species:
            job.stage("names", "核对学名", total=len(species))
            self._get_keyed(job=job)          # GBIF for the uncached names: progress, cancellable
            job.progress(done=len(species), total=len(species))
        result = {"photos": len(self._photos), "species": len(species), "n_files": idx["n_files"],
                  "n_unlabeled": n_unlabeled, "skipped_cloud_only": n_cloud, "unparsed_dirs": len(unparsed),
                  "errors": n_errors, "reused": n_reused, "by_file_name": n_by_file, "by_chinese_name": n_by_cn}
        log.info("library scanned: %s", result)
        now = self.config()
        if now["roots"] and (now["roots"], now["exclude"]) != (roots, cfg["exclude"]):
            return self.scan(job)                 # the folders were changed meanwhile (what is known is reused)
        return result

    def status(self, emb_counts: dict[str, int] | None = None) -> dict:
        cfg = self.config()
        idx = self._index
        scanned_roots = idx.get("roots")
        stale = bool(idx) and scanned_roots is not None and \
            sorted(map(_norm, scanned_roots)) != sorted(map(_norm, cfg["roots"]))
        return {**cfg, "scanned": idx.get("scanned"), "photos": len(self._photos), "species": len(self._species),
                "n_files": idx.get("n_files", 0), "n_unlabeled": idx.get("n_unlabeled", 0),
                "skipped_cloud_only": idx.get("skipped_cloud_only", 0),
                "unparsed_dirs": list(idx.get("unparsed_dirs") or []), "stale": stale,
                "embedded": dict(emb_counts or {})}

    # -- embeddings --------------------------------------------------------------------------------------
    def embedded_count(self, emb: "EmbedCache") -> int:
        """How many library photos already have an embedding in ``emb``."""
        photos = self._photos
        fps = list(dict.fromkeys(p["fp"] for p in photos))
        if not fps:
            return 0
        present = emb.known(fps)
        return sum(p["fp"] in present for p in photos)

    def embedded_counts(self, cache_dir: Path, model_ids: list[str]) -> dict[str, int]:
        """{model_id: embedded library photos}; a model without a cache file counts 0 (and no
        file is created)."""
        from .cache import EmbedCache
        from .fsutil import slug
        out: dict[str, int] = {}
        for mid in model_ids:
            if not (Path(cache_dir) / f"emb_{slug(mid, 60)}.sqlite").is_file():
                out[mid] = 0
                continue
            try:
                emb = EmbedCache(Path(cache_dir), mid)
            except Exception:
                log.exception("cannot open embedding cache of %s", mid)
                continue
            try:
                out[mid] = self.embedded_count(emb)
            finally:
                emb.close()
        return out

    def embed(self, engine, job=None) -> dict:
        """Embed every library photo with the engine's active model (cached ones are free)."""
        job = job or _NullJob()
        ok, reason = engine.available()
        if not ok:
            raise PbiError(reason or "本地 BioCLIP 不可用", code="MODEL_NOT_INSTALLED", status=412)
        photos = list(self._photos)
        if not photos:
            raise BadInput("参考图库里还没有带学名的照片（先设置根目录并扫描）")
        todo, skipped = [], 0
        for p in photos:
            path = p["path"]
            try:
                st = os.stat(long_path(path))
            except OSError:
                skipped += 1
                continue
            if getattr(st, "st_file_attributes", 0) & _CLOUD_BITS:
                skipped += 1
                continue
            todo.append(p)
        if skipped:
            job.warn(f"{skipped} 张照片已不在原位置或只在云端，已跳过（可重新扫描图库）")
        if not engine.has_all([p["fp"] for p in todo]):          # else half a minute and 3 GB for nothing
            job.stage("load", "加载模型")
            engine.ensure_loaded(job)
        job.stage("embed", "计算图像特征", total=len(todo))
        inner = _CheckOnly(job)    # the engine may cancel between its blocks; progress stays ours
        n_ok = 0
        for start in range(0, len(todo), EMBED_CHUNK):
            job.check()
            chunk = todo[start:start + EMBED_CHUNK]
            _emb, ok_mask = engine.embed([p["path"] for p in chunk], [p["fp"] for p in chunk], inner)
            n_ok += int(np.asarray(ok_mask).sum())
            job.progress(done=start + len(chunk), message=f"已完成 {start + len(chunk)}/{len(todo)}")
        failed = len(todo) - n_ok
        if failed:
            job.warn(f"{failed} 张照片无法计算特征（文件损坏或格式不支持）")
        return {"model_id": getattr(engine, "model_id", None), "photos": len(photos), "embedded": n_ok,
                "failed": failed, "skipped": skipped}

    def gallery(self, model_id: str, emb: "EmbedCache") -> Gallery | None:
        """Gallery of the library photos embedded with ``model_id``; None when none is embedded."""
        with self._lock:
            photos, species = self._photos, self._species
        if not photos:
            return None
        vecs, found = emb.get_many([p["fp"] for p in photos])
        sel = np.flatnonzero(found)
        if not len(sel):
            return None
        pos = {s: i for i, s in enumerate(species)}
        vecs = vecs[sel]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.where(norms > 0, norms, 1.0)
        chosen = [photos[i] for i in sel]
        return Gallery(species, np.array([pos[p["species"]] for p in chosen], dtype=np.int64), vecs,
                       [p["path"] for p in chosen], [p.get("taken") or "" for p in chosen], model_id)
