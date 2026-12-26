"""Photo helpers (SPEC 5.3): fingerprints, fast decoding, EXIF time / GPS, thumbnails, HEIC.

Every decode goes through `load_image` (JPEG draft mode + EXIF orientation + RGB + thumbnail),
the same steps as the old plant-id `common.load_image`. Files are always closed before
returning, so a photo can be moved right after it was read (Windows keeps open files locked).
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .paths import long_path

log = logging.getLogger(__name__)

PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")
HEIC_EXTS = (".heic", ".heif")
FP_CHUNK = 65536          # fingerprint = sha1(size + first 64 KiB + last 64 KiB)
HEIC_SIDE = 1024          # long side of the JPEG copy handed to the worker
HIST_SIDE = 64            # colour histogram thumbnail
HIST_BINS = (8, 4, 4)     # H x S x V -> 128 bins

# Camera panoramas exceed Pillow's decompression-bomb limit; these are the user's own photos
# (same choice as the old tool).
Image.MAX_IMAGE_PIXELS = None

_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825
_DATETIME_ORIGINAL = 36867
_DATETIME = 306

_heif_lock = threading.Lock()
_heif_state: bool | None = None   # None = not tried, True = registered, False = unavailable


def register_heif() -> bool:
    """Register the pillow-heif opener once (idempotent). False when pillow-heif is missing."""
    global _heif_state
    if _heif_state is not None:
        return _heif_state
    with _heif_lock:
        if _heif_state is None:
            try:
                import pillow_heif
                pillow_heif.register_heif_opener()
                _heif_state = True
            except Exception as exc:  # pragma: no cover - depends on the build
                log.warning("HEIC support unavailable: %s", exc)
                _heif_state = False
    return _heif_state


def is_heic(path) -> bool:
    return str(path).lower().endswith(HEIC_EXTS)


def _open(path) -> Image.Image:
    if is_heic(path):
        register_heif()
    return Image.open(long_path(str(path)))


def load_image(path, max_side=448) -> Image.Image:
    """Open a photo quickly at reduced resolution, honoring EXIF orientation (RGB)."""
    with _open(path) as im:
        im.draft("RGB", (max_side, max_side))
        out = ImageOps.exif_transpose(im).convert("RGB")
    out.thumbnail((max_side, max_side))
    return out


def _jpeg(im: Image.Image, quality: int) -> bytes:
    """Encode without any of the source metadata (EXIF / GPS, XMP, ICC, comments): `im` is always
    our own decoded copy, so its info dict can simply be emptied."""
    im.info.clear()
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)   # no exif= / xmp= arguments: nothing is carried over
    return buf.getvalue()


def jpeg_bytes(path, max_side=1920, quality=90) -> bytes:
    """Re-encoded JPEG for uploading: at most max_side px, orientation applied, no EXIF / GPS."""
    return _jpeg(load_image(path, max_side=max_side), quality)


# -- EXIF ---------------------------------------------------------------------------------------
def _exif(path):
    try:
        with _open(path) as im:
            return im.getexif()
    except Exception as exc:
        log.debug("no EXIF in %s: %s", path, exc)
        return None


def _exif_datetime(ex) -> datetime | None:
    if ex is None:
        return None
    try:
        dto = ex.get_ifd(_EXIF_IFD).get(_DATETIME_ORIGINAL) or ex.get(_DATETIME)
        if dto:
            return datetime.strptime(str(dto).strip()[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None


def _mtime(path) -> datetime:
    return datetime.fromtimestamp(os.path.getmtime(long_path(str(path)))).replace(microsecond=0)


def exif_time(path) -> datetime | None:
    """DateTimeOriginal (else DateTime) from EXIF, or None."""
    return _exif_datetime(_exif(path))


def taken_time(path) -> datetime:
    """When the photo was taken: EXIF DateTimeOriginal / DateTime, else the file's mtime
    (to the second) — the old `taken_date` logic, returned as a datetime."""
    return exif_time(path) or _mtime(path)


def _ratio(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        num, den = v  # older Pillow: (num, den) tuples
        return float(num) / float(den) if den else 0.0


def _dms(values) -> float:
    vals = [_ratio(x) for x in values]
    vals += [0.0] * (3 - len(vals))
    return vals[0] + vals[1] / 60.0 + vals[2] / 3600.0


def _exif_gps(ex) -> tuple[float, float] | None:
    if ex is None:
        return None
    try:
        gps = ex.get_ifd(_GPS_IFD)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        lat, lon = _dms(gps[2]), _dms(gps[4])
        if str(gps.get(1, "N")).strip().upper().startswith("S"):
            lat = -lat
        if str(gps.get(3, "E")).strip().upper().startswith("W"):
            lon = -lon
    except Exception:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
        return None   # (0, 0) is what many cameras write without a fix
    return round(lat, 6), round(lon, 6)


def exif_gps(path) -> tuple[float, float] | None:
    """(latitude, longitude) in decimal degrees from EXIF GPS, or None."""
    return _exif_gps(_exif(path))


def photo_meta(path) -> dict:
    """Time and GPS with a single file open (for scanning many photos):
    {"time": datetime, "time_source": "exif"|"mtime", "gps": (lat, lon) | None}."""
    ex = _exif(path)
    t = _exif_datetime(ex)
    return {"time": t or _mtime(path), "time_source": "exif" if t else "mtime", "gps": _exif_gps(ex)}


# -- identity, listing ----------------------------------------------------------------------------
def fingerprint(path) -> str:
    """sha1(str(size) + first 64 KiB + last 64 KiB)[:20]. Survives moves and renames; files
    shorter than 128 KiB simply contribute overlapping chunks."""
    p = long_path(str(path))
    size = os.path.getsize(p)
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(FP_CHUNK))
        fh.seek(max(0, size - FP_CHUNK))
        h.update(fh.read(FP_CHUNK))
    return h.hexdigest()[:20]


def _norm_exts(exts) -> tuple[str, ...]:
    if not exts:
        return PHOTO_EXTS
    return tuple(("." + e.lstrip(".")).lower() for e in exts)


def list_photos(folder, exts=PHOTO_EXTS) -> list[str]:
    """Photos directly inside `folder` (no subfolders), sorted by path."""
    allowed = _norm_exts(exts)
    out = []
    with os.scandir(long_path(str(folder))) as it:
        for entry in it:
            try:
                if entry.is_file() and entry.name.lower().endswith(allowed):
                    out.append(os.path.join(folder, entry.name))
            except OSError:
                continue
    return sorted(out)


# -- derived files ---------------------------------------------------------------------------------
def _save_atomic(im: Image.Image, out: Path, quality: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(_jpeg(im, quality))
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def thumb_name(fp: str) -> str:
    return f"{fp[:16]}.jpg"


def make_thumb(path, thumbs_dir, fp, size=420) -> str:
    """Write <thumbs_dir>/<fp[:16]>.jpg once; returns the relative "thumbs/<name>"."""
    name = thumb_name(fp)
    out = Path(thumbs_dir) / name
    if not out.exists():
        _save_atomic(load_image(path, max_side=size), out, 82)
    return "thumbs/" + name


def worker_path(path, fp, heic_dir) -> str:
    """A file the BioCLIP worker can decode: JPEG/PNG unchanged; HEIC/HEIF converted once to
    <heic_dir>/<fp>.jpg (long side 1024)."""
    if not is_heic(path):
        return str(path)
    out = Path(heic_dir) / f"{fp}.jpg"
    if not out.exists():
        _save_atomic(load_image(path, max_side=HEIC_SIDE), out, 92)
    return str(out)


def color_hist(path) -> np.ndarray:
    """128-d HSV histogram (8x4x4 bins) of a 64 px thumbnail, L2-normalized (float32).
    Used for grouping when no BioCLIP embedding is available."""
    hsv = np.asarray(load_image(path, max_side=HIST_SIDE).convert("HSV"), dtype=np.uint16)
    nh, ns, nv = HIST_BINS
    idx = (hsv[..., 0] * nh // 256) * (ns * nv) + (hsv[..., 1] * ns // 256) * nv + hsv[..., 2] * nv // 256
    hist = np.bincount(idx.ravel(), minlength=nh * ns * nv).astype(np.float32)
    n = float(np.linalg.norm(hist))
    return hist / n if n > 0 else hist
