"""bioclip.hardware (SPEC 5.4 / 8.6): recommendation rules on synthetic hardware, parsers, and a
detect() smoke test that must never raise."""
from __future__ import annotations

import subprocess

import pytest

from florasort.bioclip import hardware as hwmod
from florasort.bioclip.hardware import (driver_major, nvidia_driver_from_windows, parse_nvidia_smi, recommend,
                                           vendor_of)

GB = 1024


def hw(*gpus, ram_gb=32, disk_gb=200):
    return {"gpus": list(gpus), "ram_mb": int(ram_gb * GB), "cpus": 8, "disk_free_mb": int(disk_gb * GB)}


def nv(vram_mb, driver="576.02", name="NVIDIA GeForce RTX 4060 Laptop GPU"):
    return {"name": name, "vram_mb": vram_mb, "driver": driver, "vendor": "nvidia"}


def other(vendor, name):
    return {"name": name, "vram_mb": 2048, "driver": "31.0.101.5186", "vendor": vendor}


def notes(r) -> str:
    return " ".join(r["notes"])


def test_rtx_4060_8gb_32gb_ram():
    # since the 2026-12-08 calibration BioCLIP 2.5 is recommended on 8 GB cards with 16 GB RAM
    r = recommend(hw(nv(8188), other("intel", "Intel(R) Iris(R) Xe Graphics"), ram_gb=31.7))
    assert (r["model_id"], r["runtime_variant"], r["fp16"]) == ("bioclip-2.5", "cu128", False)
    assert "BioCLIP 2（" in notes(r) and "实验性" not in notes(r)
    assert r["gpu"].startswith("NVIDIA") and r["cuda_driver_ok"] is True
    assert r["models"]["bioclip-2.5"]["level"] == "recommended"
    assert r["models"]["bioclip-2"]["level"] == "ok"
    assert r["models"]["bioclip-1"]["level"] == "ok"


def test_6gb_16gb_recommends_2_and_mentions_25():
    r = recommend(hw(nv(6144), ram_gb=16))
    assert (r["model_id"], r["runtime_variant"]) == ("bioclip-2", "cu128")
    assert "2.5" in notes(r) and "3.5 GB" in notes(r)
    assert r["models"]["bioclip-2.5"]["level"] in ("ok", "slow", "not_recommended")


def test_6gb_but_little_ram():
    r = recommend(hw(nv(6144), ram_gb=12))
    assert r["model_id"] == "bioclip-2" and "16 GB" in notes(r)
    assert r["models"]["bioclip-2.5"]["level"] == "not_recommended"     # needs 16 GB RAM
    r = recommend(hw(nv(6144), ram_gb=6))
    assert r["model_id"] == "bioclip-1"
    r = recommend(hw(nv(8188), ram_gb=12))                       # 8 GB VRAM but too little RAM for 2.5
    assert r["model_id"] == "bioclip-2" and "2.5" not in notes(r)


def test_4_to_6_gb_vram_uses_fp16():
    r = recommend(hw(nv(4096), ram_gb=16))
    assert (r["model_id"], r["runtime_variant"], r["fp16"]) == ("bioclip-2", "cu128", True)
    assert "fp16" in notes(r) and "fp16" in r["models"]["bioclip-2"]["note"]


def test_small_gpu_gets_bioclip_1():
    r = recommend(hw(nv(2048, name="NVIDIA GeForce MX450"), ram_gb=16))
    assert (r["model_id"], r["runtime_variant"]) == ("bioclip-1", "cu128")


def test_old_driver_falls_back_to_cpu():
    r = recommend(hw(nv(8188, driver="566.36"), ram_gb=32))
    assert r["runtime_variant"] == "cpu" and r["cuda_driver_ok"] is False
    assert "566.36" in notes(r) and "驱动" in notes(r)
    assert r["model_id"] == "bioclip-1"
    assert recommend(hw(nv(8188, driver="570.00")))["runtime_variant"] == "cu128"
    assert recommend(hw(nv(8188, driver="")))["runtime_variant"] == "cpu"


def test_no_nvidia():
    r = recommend(hw(ram_gb=16))
    assert (r["model_id"], r["runtime_variant"], r["gpu"]) == ("bioclip-1", "cpu", None)
    assert "较慢" in notes(r)
    assert r["models"]["bioclip-2"]["level"] == "slow"
    assert r["models"]["bioclip-2.5"]["level"] == "not_recommended"     # cpu_ok false
    r = recommend(hw(other("amd", "AMD Radeon RX 6600"), ram_gb=16))
    assert r["runtime_variant"] == "cpu" and "AMD" in notes(r)


def test_little_ram_no_local_model():
    r = recommend(hw(ram_gb=4))
    assert r["model_id"] is None and "Pl@ntNet" in notes(r)
    assert r["models"]["bioclip-1"]["level"] == "not_recommended"
    r = recommend(hw(ram_gb=7.6))                 # 8 GB machine reporting a bit less still counts
    assert r["model_id"] == "bioclip-1"


def test_low_disk_note():
    r = recommend(hw(nv(8188), disk_gb=5))
    assert r["model_id"] == "bioclip-2" and "磁盘" in notes(r)
    assert "磁盘" not in notes(recommend(hw(nv(8188), disk_gb=100)))


def test_without_registry():
    r = recommend(hw(nv(8188)), registry=[])
    assert r["model_id"] == "bioclip-2" and r["models"] == {}


def test_missing_fields_do_not_crash():
    r = recommend({})
    assert r["model_id"] is None and r["runtime_variant"] == "cpu"
    r = recommend({"gpus": [{"vendor": "nvidia"}], "ram_mb": 16 * GB})
    assert r["runtime_variant"] == "cpu"


# ------------------------------------------------------------------------------------ parsers
def test_parse_nvidia_smi():
    text = ("NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 576.02\r\n"
            "NVIDIA RTX A2000, Ada, 12282, 560.94\n"         # comma in the name
            "\n garbage line\n"
            "Tesla T4, [N/A], 535.10\n")
    gpus = parse_nvidia_smi(text)
    assert [g["name"] for g in gpus] == ["NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA RTX A2000, Ada", "Tesla T4"]
    assert [g["vram_mb"] for g in gpus] == [8188, 12282, 0]
    assert gpus[0]["driver"] == "576.02" and all(g["vendor"] == "nvidia" for g in gpus)


def test_driver_versions():
    assert nvidia_driver_from_windows("32.0.15.6214") == "562.14"
    assert nvidia_driver_from_windows("32.0.15.7602") == "576.02"
    assert nvidia_driver_from_windows("odd") == "odd"
    assert driver_major("576.02") == 576 and driver_major("") == 0 and driver_major("n/a") == 0


@pytest.mark.parametrize("name,pci,vendor", [
    ("NVIDIA GeForce RTX 3060", "", "nvidia"), ("AMD Radeon(TM) Graphics", "", "amd"),
    ("Intel(R) UHD Graphics 620", "", "intel"), ("Some Adapter", r"PCI\VEN_10DE&DEV_2860", "nvidia"),
    ("Some Adapter", r"PCI\VEN_8086&DEV_46A6", "intel"), ("Moore Threads MTT S80", "", "other"),
])
def test_vendor_of(name, pci, vendor):
    assert vendor_of(name, pci) == vendor


# ------------------------------------------------------------------------------------ detect
def test_detect_smoke(tmp_path):
    d = hwmod.detect(tmp_path)
    assert set(d) >= {"gpus", "ram_mb", "cpus", "disk_free_mb"}
    assert d["cpus"] >= 1 and d["ram_mb"] > 0 and d["disk_free_mb"] > 0
    for g in d["gpus"]:
        assert set(g) >= {"name", "vram_mb", "driver", "vendor"}
        assert g["vendor"] in ("nvidia", "amd", "intel", "other")


def test_detect_without_nvidia_smi(tmp_path, monkeypatch):
    monkeypatch.setattr(hwmod, "find_nvidia_smi", lambda: None)
    d = hwmod.detect(tmp_path / "not" / "yet" / "created")
    assert d["nvidia_smi"] is False and d["disk_free_mb"] > 0


def test_detect_nvidia_smi_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(hwmod, "find_nvidia_smi", lambda: "nvidia-smi.exe")

    def boom(*a, **kw):
        assert kw["timeout"] == hwmod.NVIDIA_SMI_TIMEOUT
        assert kw["creationflags"] == hwmod.CREATE_NO_WINDOW
        raise subprocess.TimeoutExpired(a[0], kw["timeout"])

    monkeypatch.setattr(hwmod.subprocess, "run", boom)
    d = hwmod.detect(tmp_path)
    assert d["nvidia_smi"] is False
    assert recommend(d)["runtime_variant"] in ("cu128", "cpu")
