"""Reusing what is already on this computer: model files in the Hugging Face cache or in a folder
the user picks (bioclip.localfiles), whole model packs, and Pythons that already have torch +
open_clip (bioclip.pyfind). Fake files in tmp_path only; the tiny registry and Range server come
from test_models. No network."""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from florasort.bioclip import localfiles, pyfind
from florasort.bioclip.models import ModelManager

from test_models import jobs, mm, payload, run_install, srv  # noqa: F401  (fixtures)


def _blob(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _by_name(payload, suffix: str) -> bytes:
    return next(v for k, v in payload[0].items() if k.endswith(suffix))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    h = tmp_path / "hf-hub"
    h.mkdir()
    monkeypatch.setattr(localfiles, "hf_hub_dirs", lambda: [h])
    return h


def test_install_reuses_the_hugging_face_cache(mm, jobs, srv, payload, hub):
    weights = _by_name(payload, "open_clip_model.safetensors")
    npy = _by_name(payload, "txt_emb_tiny.npy")
    cfg = _by_name(payload, "open_clip_config.json")
    # LFS files live as blobs named by their sha256; the small config only in a snapshot
    wb = _blob(hub / "models--org--tiny" / "blobs" / hashlib.sha256(weights).hexdigest(), weights)
    nb = _blob(hub / "datasets--org--tol" / "blobs" / hashlib.sha256(npy).hexdigest(), npy)
    _blob(hub / "models--org--tiny" / "snapshots" / "rev1" / "open_clip_config.json", cfg)
    _blob(hub / "models--other--x" / "blobs" / ("0" * 64), b"unrelated")

    loc = mm.list()[0]["local"]
    assert loc["found"] == 3 and loc["total"] == 4 and loc["sources"] == ["Hugging Face 缓存"] and not loc["pack"]

    srv.log.clear()
    job = run_install(jobs, mm)
    assert job.state == "done", job.to_dict()
    fetched = [r[1] for r in srv.requests("ok")]
    assert fetched and all(p.endswith("txt_emb_tiny.json") for p in fetched)     # only the missing file
    assert mm.is_installed("tiny") and mm.verify("tiny", deep=True)["ok"]
    assert mm.manifest("tiny")["installed_by"] == "app"
    # the cache is untouched (hard link or copy; raw ToL files were deleted from the install only)
    assert wb.read_bytes() == weights and nb.read_bytes() == npy
    assert "local" not in mm.list()[0]


def test_a_reused_file_with_a_bad_checksum_is_downloaded(mm, jobs, srv, payload, hub):
    weights = _by_name(payload, "open_clip_model.safetensors")
    bad = bytearray(weights)
    bad[10] ^= 0xFF
    _blob(hub / "models--org--tiny" / "blobs" / hashlib.sha256(weights).hexdigest(), bytes(bad))   # same size, wrong bytes
    srv.log.clear()
    job = run_install(jobs, mm)
    assert job.state == "done", job.to_dict()
    assert any(p.endswith("open_clip_model.safetensors") for _m, p, _r in srv.requests("ok"))
    assert mm.verify("tiny", deep=True)["ok"]


def test_scan_folder_finds_renamed_files_and_packs(mm, jobs, srv, payload, hub, tmp_path):
    # raw files under other names, one decoy of the right size but other content
    stuff = tmp_path / "stuff"
    for i, (name, data) in enumerate(payload[0].items()):
        _blob(stuff / "a" / f"copy{i}" / ("x_" + name.rsplit("/", 1)[-1]), data)
    w = _by_name(payload, "open_clip_model.safetensors")
    _blob(stuff / "decoy.bin", b"Z" * len(w))
    res = mm.scan_local(str(stuff))
    assert res["found_files"] == 4 and res["models"]["tiny"]["found"] == 4
    assert mm.list()[0]["local"]["sources"] == ["本机文件夹"]
    srv.log.clear()
    assert run_install(jobs, mm).state == "done"
    assert srv.requests() == []                                   # nothing downloaded
    assert all(p.is_file() for p in stuff.rglob("x_*"))            # sources kept

    # a whole installed pack copied to another place (e.g. from a USB stick) installs as is
    usb = tmp_path / "usb" / "models" / "tiny"
    shutil.copytree(mm.model_dir("tiny"), usb)
    mm2 = ModelManager(tmp_path / "models2", mm.registry_path, mm.config, session_factory=None)
    assert mm2.list()[0]["local"]["found"] == 0
    res = mm2.scan_local(str(tmp_path / "usb"))
    assert res["packs"] == ["tiny"] and mm2.list()[0]["local"]["pack"] is True
    loc = mm2.list()[0]["local"]
    assert Path(loc["path"]) == usb and loc["same_drive"] is True     # shown on the card; hard-linked
    job = run_install(jobs, mm2)
    assert job.state == "done", job.to_dict()
    assert srv.requests() == [] and mm2.is_installed("tiny") and mm2.verify("tiny", deep=True)["ok"]
    assert mm2.manifest("tiny")["installed_by"] == "import"
    assert (usb / "model.json").read_text(encoding="utf-8") == (mm.model_dir("tiny") / "model.json").read_text(encoding="utf-8")


def test_scan_folder_rejects_bad_input(mm):
    from florasort.errors import BadInput
    with pytest.raises(BadInput):
        mm.scan_local("relative\\path")
    with pytest.raises(BadInput):
        mm.scan_local(str(Path(mm.models_dir) / "missing"))


def test_link_or_copy_never_changes_the_source(tmp_path):
    src = _blob(tmp_path / "a" / "src.bin", b"abc" * 1000)
    dest = tmp_path / "b" / "dest.bin"
    how = localfiles.link_or_copy(src, dest)
    assert how in ("link", "copy") and dest.read_bytes() == src.read_bytes()
    dest.unlink()
    assert src.read_bytes() == b"abc" * 1000


# -- pyfind -----------------------------------------------------------------------------------------
def _site(prefix: Path, *dists: str) -> None:
    site = prefix / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    for d in dists:
        (site / f"{d}.dist-info").mkdir()


def _venv(prefix: Path, home: Path | None = None, system: bool = False) -> Path:
    (prefix / "Scripts").mkdir(parents=True, exist_ok=True)
    (prefix / "Scripts" / "python.exe").write_bytes(b"")
    cfg = [f"home = {home or prefix}", f"include-system-site-packages = {'true' if system else 'false'}",
           "version = 3.12.7"]
    (prefix / "pyvenv.cfg").write_text("\n".join(cfg), encoding="utf-8")
    return prefix


def test_pyfind_reads_dist_info_without_running_python(tmp_path):
    base = tmp_path / "anaconda3"
    base.mkdir()
    (base / "python.exe").write_bytes(b"")
    (base / "python312.dll").write_bytes(b"")
    (base / "conda-meta").mkdir()
    _site(base, "torch-2.11.0+cu128", "numpy-1.26.4")
    b = pyfind.inspect_prefix(base)
    assert b["kind"] == "conda" and b["torch"] == "2.11.0+cu128" and b["cuda"] is True
    assert not b["usable"] and "open_clip_torch" in b["note"] and b["python_version"] == "3.12"

    # a --system-site-packages venv sees the base's torch and has its own open_clip
    v = _venv(tmp_path / "proj" / ".venv", home=base, system=True)
    _site(v, "open_clip_torch-3.3.0")
    i = pyfind.inspect_prefix(v)
    assert i["usable"] and i["kind"] == "venv" and i["open_clip"] == "3.3.0" and i["torch"] == "2.11.0+cu128"
    assert i["python"] == str(v / "Scripts" / "python.exe") and i["python_version"] == "3.12.7"

    cpu = _venv(tmp_path / "work" / "deep" / "cpuenv")
    _site(cpu, "torch-2.5.1+cpu", "open_clip_torch-2.24.0")
    c = pyfind.inspect_prefix(cpu)
    assert not c["usable"] and c["cuda"] is False and "3.x" in c["note"]
    plain = _venv(tmp_path / "other")
    _site(plain, "requests-2.0")
    assert pyfind.inspect_prefix(plain) is None

    found = pyfind._walk_venvs(tmp_path, 4, deadline=__import__("time").monotonic() + 5)
    assert {os.path.normcase(str(p)) for p in found} >= {os.path.normcase(str(v)), os.path.normcase(str(cpu))}
