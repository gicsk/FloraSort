"""imaging.py: fingerprints, decoding, EXIF time / GPS, upload JPEGs without metadata, HEIC."""
from __future__ import annotations

import hashlib
import io
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fakes import make_jpeg
from florasort import imaging


def spec_fp(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(str(len(data)).encode() + data[:65536] + data[-65536:]).hexdigest()[:20]


# -- fingerprint ------------------------------------------------------------------------------------
def test_fingerprint_formula_and_survives_moves(tmp_path):
    big = tmp_path / "big.jpg"
    big.write_bytes(np.random.default_rng(1).integers(0, 256, 300_000, dtype=np.uint8).tobytes())
    small = make_jpeg(tmp_path / "small.jpg")
    for p in (big, small):
        assert imaging.fingerprint(p) == spec_fp(p)
        assert len(imaging.fingerprint(p)) == 20
    fp = imaging.fingerprint(small)
    dest = tmp_path / "Ficus hirta 粗叶榕" / "renamed.JPG"
    dest.parent.mkdir()
    shutil.move(small, dest)
    assert imaging.fingerprint(dest) == fp
    # a change in the middle of a big file is not seen (by design); at either end it is
    data = bytearray(big.read_bytes())
    data[-1] ^= 0xFF
    big.write_bytes(bytes(data))
    assert imaging.fingerprint(big) == spec_fp(big)


def test_fingerprint_differs_for_different_photos(tmp_path):
    a = make_jpeg(tmp_path / "a.jpg", (10, 20, 30))
    b = make_jpeg(tmp_path / "b.jpg", (10, 120, 30))
    assert imaging.fingerprint(a) != imaging.fingerprint(b)


# -- listing ----------------------------------------------------------------------------------------
def test_list_photos_root_only_sorted(tmp_path):
    for name in ("b.JPG", "a.jpeg", "c.png", "d.HEIC", "notes.txt", "e.heif.bak"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "z.jpg").write_bytes(b"x")
    (tmp_path / "dir.jpg").mkdir()
    got = [os.path.basename(p) for p in imaging.list_photos(tmp_path)]
    assert got == ["a.jpeg", "b.JPG", "c.png", "d.HEIC"]
    assert [os.path.basename(p) for p in imaging.list_photos(tmp_path, ["jpg", ".PNG"])] == ["b.JPG", "c.png"]
    assert all(os.path.dirname(p) == str(tmp_path) for p in imaging.list_photos(str(tmp_path)))


# -- decoding ---------------------------------------------------------------------------------------
def test_load_image_size_mode_and_orientation(tmp_path):
    im = Image.new("RGB", (400, 200), (200, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6          # rotate 90 degrees when displayed
    p = tmp_path / "rot.jpg"
    im.save(p, "JPEG", exif=exif.tobytes())
    out = imaging.load_image(p, max_side=100)
    assert out.mode == "RGB"
    assert out.size == (50, 100)          # portrait after exif_transpose
    rgba = tmp_path / "alpha.png"
    Image.new("RGBA", (30, 60), (0, 0, 255, 128)).save(rgba)
    assert imaging.load_image(rgba).mode == "RGB"
    assert imaging.load_image(rgba).size == (30, 60)     # never enlarged


def test_load_image_releases_the_file(tmp_path):
    p = make_jpeg(tmp_path / "a.jpg")
    imaging.load_image(p)
    imaging.exif_time(p)
    os.replace(p, tmp_path / "b.jpg")     # Windows refuses to move an open file


def test_jpeg_bytes_has_no_metadata(tmp_path):
    p = tmp_path / "gps.jpg"
    make_jpeg(p, taken="2021:08:30 10:12:03", gps=(22.31, 111.6), size=(3000, 2000))
    # add XMP and a comment as well
    with Image.open(p) as im:
        im.load()
        exif = im.getexif()
        im.save(tmp_path / "full.jpg", "JPEG", exif=exif.tobytes(), comment=b"GPS 22.31,111.6",
                xmp=b"<x:xmpmeta><exif:GPSLatitude>22,18.6N</exif:GPSLatitude></x:xmpmeta>")
    data = imaging.jpeg_bytes(tmp_path / "full.jpg", max_side=1920)
    assert b"Exif" not in data and b"xmpmeta" not in data and b"GPS 22.31" not in data
    with Image.open(io.BytesIO(data)) as out:
        assert out.format == "JPEG"
        assert max(out.size) == 1920
        assert not dict(out.getexif())
        assert "comment" not in out.info and "xmp" not in out.info
    assert imaging.exif_gps(tmp_path / "full.jpg") == (22.31, 111.6)     # source untouched


# -- EXIF ---------------------------------------------------------------------------------------------
def test_taken_time_exif_and_mtime_fallback(tmp_path):
    p = make_jpeg(tmp_path / "a.jpg", taken="2021:08:30 10:12:03")
    assert imaging.taken_time(p) == datetime(2021, 8, 30, 10, 12, 3)
    assert imaging.exif_time(p) == datetime(2021, 8, 30, 10, 12, 3)
    q = make_jpeg(tmp_path / "b.jpg")
    ts = datetime(2020, 5, 1, 9, 30, 15, 500000).timestamp()
    os.utime(q, (ts, ts))
    assert imaging.exif_time(q) is None
    assert imaging.taken_time(q) == datetime(2020, 5, 1, 9, 30, 15)       # to the second
    bad = tmp_path / "c.jpg"
    bad.write_bytes(b"garbage")
    os.utime(bad, (ts, ts))
    assert imaging.taken_time(bad) == datetime(2020, 5, 1, 9, 30, 15)
    meta = imaging.photo_meta(p)
    assert meta["time_source"] == "exif" and meta["gps"] is None
    assert imaging.photo_meta(q)["time_source"] == "mtime"


def test_exif_gps(tmp_path):
    assert imaging.exif_gps(make_jpeg(tmp_path / "n.jpg", gps=(22.31, 111.6))) == (22.31, 111.6)
    south_west = imaging.exif_gps(make_jpeg(tmp_path / "s.jpg", gps=(-33.8568, -151.2153)))
    assert south_west == pytest.approx((-33.8568, -151.2153), abs=1e-5)
    assert imaging.exif_gps(make_jpeg(tmp_path / "none.jpg")) is None
    assert imaging.exif_gps(make_jpeg(tmp_path / "zero.jpg", gps=(0.0, 0.0))) is None
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    assert imaging.exif_gps(bad) is None


# -- derived files ------------------------------------------------------------------------------------
def test_make_thumb(tmp_path):
    p = make_jpeg(tmp_path / "a.jpg", size=(1200, 900))
    fp = imaging.fingerprint(p)
    rel = imaging.make_thumb(p, tmp_path / "thumbs", fp)
    assert rel == f"thumbs/{fp[:16]}.jpg"
    out = tmp_path / rel
    with Image.open(out) as im:
        assert max(im.size) == 420
    stamp = out.stat().st_mtime_ns
    assert imaging.make_thumb(p, tmp_path / "thumbs", fp) == rel
    assert out.stat().st_mtime_ns == stamp         # written once
    assert not list((tmp_path / "thumbs").glob("*.tmp"))


def _write_heic(path: Path, size=(1600, 1200)) -> Path:
    imaging.register_heif()
    try:
        Image.new("RGB", size, (30, 160, 60)).save(path, "HEIF", quality=80)
    except Exception as exc:  # pragma: no cover - encoder missing in this build
        pytest.skip(f"cannot write HEIC here: {exc}")
    return path


def test_heic_decode_and_worker_copy(tmp_path):
    assert imaging.register_heif() is True
    heic = _write_heic(tmp_path / "IMG_0001.HEIC")
    assert imaging.is_heic(heic)
    im = imaging.load_image(heic, max_side=448)
    assert im.mode == "RGB" and max(im.size) == 448
    fp = imaging.fingerprint(heic)
    out = imaging.worker_path(heic, fp, tmp_path / "heic")
    assert out == str(tmp_path / "heic" / f"{fp}.jpg")
    with Image.open(out) as j:
        assert j.format == "JPEG" and max(j.size) == 1024
    stamp = os.stat(out).st_mtime_ns
    assert imaging.worker_path(heic, fp, tmp_path / "heic") == out and os.stat(out).st_mtime_ns == stamp
    assert imaging.jpeg_bytes(heic)[:2] == b"\xff\xd8"
    assert imaging.make_thumb(heic, tmp_path / "thumbs", fp).endswith(".jpg")
    jpg = make_jpeg(tmp_path / "a.jpg")
    assert imaging.worker_path(jpg, imaging.fingerprint(jpg), tmp_path / "heic") == str(jpg)


def test_color_hist(tmp_path):
    g1 = imaging.color_hist(make_jpeg(tmp_path / "g1.jpg", (60, 150, 50)))
    g2 = imaging.color_hist(make_jpeg(tmp_path / "g2.jpg", (62, 148, 52), noise_seed=3))
    r = imaging.color_hist(make_jpeg(tmp_path / "r.jpg", (200, 40, 50)))
    assert g1.shape == (128,) and g1.dtype == np.float32
    assert np.linalg.norm(g1) == pytest.approx(1.0)
    assert float(g1 @ g2) > 0.8
    assert float(g1 @ r) < 0.2


def test_list_photos_long_folder(tmp_path):
    from florasort.paths import long_path
    deep = tmp_path
    for i in range(6):
        deep = deep / (f"很长的文件夹名称-{i}-" + "x" * 30)
    os.makedirs(long_path(str(deep)))
    with open(long_path(str(deep / "a.jpg")), "wb") as fh:
        fh.write(b"x")
    assert len(str(deep)) > 260
    assert imaging.list_photos(deep) == [os.path.join(str(deep), "a.jpg")]   # plain paths come back
