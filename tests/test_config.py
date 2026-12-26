import json
import os

import pytest

from florasort.config import DEFAULTS, Config
from florasort.errors import BadInput
from florasort.paths import Paths


def test_defaults_without_file(tmp_path):
    cfg = Config(tmp_path / "config.json")
    assert cfg.data() == DEFAULTS
    assert cfg.get("plantnet.project") == "k-china"
    assert cfg.get("fusion.weights.learned") == 3.0
    assert cfg.get("nope.missing", 7) == 7
    assert not (tmp_path / "config.json").exists()   # nothing written until an update


def test_data_and_get_are_copies(tmp_path):
    cfg = Config(tmp_path / "config.json")
    cfg.data()["plantnet"]["project"] = "all"
    cfg.get("network.hf_endpoints").append("x")
    assert cfg.get("plantnet.project") == "k-china"
    assert cfg.get("network.hf_endpoints") == DEFAULTS["network"]["hf_endpoints"]


def test_deep_merge_and_atomic_save(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(path)
    full = cfg.update({"plantnet": {"project": "all"}, "fusion": {"weights": {"botclip": 0.5}}})
    assert full["plantnet"] == {"project": "all", "nb_results": 3, "lang": "zh", "concurrency": 2}
    assert full["fusion"]["weights"]["botclip"] == 0.5
    assert full["fusion"]["weights"]["learned"] == 3.0
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == full
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    # a new instance reads it back
    assert Config(path).get("plantnet.project") == "all"


def test_unknown_keys_dropped_in_patch_and_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"plantnet": {"project": "all", "bogus": 1}, "zzz": True}), encoding="utf-8")
    cfg = Config(path)
    assert cfg.get("plantnet.project") == "all"
    assert "zzz" not in cfg.data() and "bogus" not in cfg.data()["plantnet"]
    full = cfg.update({"another": 1, "ui": {"mode": "browser", "extra": 2}})
    assert "another" not in full and "extra" not in full["ui"]
    assert full["ui"]["mode"] == "browser"
    assert "zzz" not in json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("patch", [
    {"plantnet": {"nb_results": "lots"}},
    {"plantnet": {"concurrency": 99}},
    {"plantnet": "k-china"},
    {"wizard_done": "maybe"},
    {"botai": {"clip_mode": "sometimes"}},
    {"network": {"proxy": "socks"}},
    {"grouping": {"level": "medium"}},
    {"grouping": {"max_n": 2.5}},
    {"photo_exts": ".jpg"},
    {"paths": {"models_dir": "relative/dir"}},
    {"fusion": {"weights": {"plantnet": -1}}},
    {"network": {"timeout_s": float("inf")}},
])
def test_invalid_values_rejected(tmp_path, patch):
    cfg = Config(tmp_path / "config.json")
    with pytest.raises(BadInput):
        cfg.update(patch)
    assert cfg.data() == DEFAULTS
    assert not (tmp_path / "config.json").exists()


def test_coercion(tmp_path):
    cfg = Config(tmp_path / "config.json")
    full = cfg.update({"plantnet": {"nb_results": "5"}, "grouping": {"gap_s": 30.0},
                       "wizard_done": "true", "photo_exts": ["JPG", ".Heic", "jpg"],
                       "bioclip": {"python_exe": '"C:\\Python\\python.exe"', "active_model": ""}})
    assert full["plantnet"]["nb_results"] == 5
    assert full["grouping"]["gap_s"] == 30 and isinstance(full["grouping"]["gap_s"], int)
    assert full["wizard_done"] is True
    assert full["photo_exts"] == [".jpg", ".heic"]
    assert full["bioclip"]["python_exe"] == "C:\\Python\\python.exe"
    assert full["bioclip"]["active_model"] is None
    assert cfg.update({"default_checklist": "yunkai-a3f0"})["default_checklist"] == "yunkai-a3f0"
    assert cfg.update({"default_checklist": None})["default_checklist"] is None


def test_schema_cannot_change(tmp_path):
    cfg = Config(tmp_path / "config.json")
    assert cfg.update({"schema": 99})["schema"] == 4


def test_invalid_values_in_file_fall_back(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"plantnet": {"concurrency": 1000, "lang": "en"}}), encoding="utf-8")
    cfg = Config(path)
    assert cfg.get("plantnet.concurrency") == 2
    assert cfg.get("plantnet.lang") == "en"


def test_corrupt_file_is_backed_up(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    cfg = Config(path)
    assert cfg.data() == DEFAULTS
    backups = [p.name for p in tmp_path.iterdir() if p.name.startswith("config.json.bad-")]
    assert len(backups) == 1


def test_bom_file_is_read(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"wizard_done": True}).encode())
    assert Config(path).get("wizard_done") is True


def test_paths_resolution_and_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("PBI_HOME", str(tmp_path / "envhome"))
    assert Paths.resolve().root == tmp_path / "envhome"
    p = Paths.resolve(str(tmp_path / "arg"))
    assert p.root == tmp_path / "arg"
    assert p.tmp == p.root / "cache" / "tmp"
    cfg = Config(p.config_file)
    other = tmp_path / "D" / "models"
    cfg.update({"paths": {"models_dir": str(other)}})
    p2 = p.apply_overrides(cfg)
    assert p2.models == other and p2.runtime == p.runtime
    p2.ensure()
    for d in (p2.logs, p2.run, p2.heic, p2.tmp, p2.models, p2.batches, p2.diag):
        assert d.is_dir()


def test_default_root_is_localappdata(monkeypatch, tmp_path):
    monkeypatch.delenv("PBI_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert Paths.resolve().root == tmp_path / "FloraSort"


def test_data_of_the_old_name_is_used_further(monkeypatch, tmp_path):
    monkeypatch.delenv("PBI_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    old, new = tmp_path / "PlantBatchID", tmp_path / "FloraSort"
    old.mkdir()
    assert Paths.resolve().root == new                      # an empty folder is no data
    Paths.from_root(old).ensure()
    assert Paths.resolve().root == old
    new.mkdir()                                             # something else made it
    assert Paths.resolve().root == old
    Paths.from_root(new).ensure()                           # this program has data there: that is what counts
    assert Paths.resolve().root == new


def test_what_keeps_the_old_name():
    """Existing keys, batch records and a running older version depend on these."""
    from florasort import secrets, transfer
    from florasort.shell import instance
    assert secrets.ENTROPY == b"PlantBatchID-v1" and transfer.FORMAT == "plantbatchid-batch"
    assert instance.MUTEX_NAME == "Local\\PlantBatchID"


def test_long_path_prefix():
    from florasort.paths import long_path
    short = "C:\\x\\y.jpg"
    assert long_path(short) == short
    if os.name == "nt":
        long = "C:\\" + "a" * 250 + "\\b.jpg"
        assert long_path(long).startswith("\\\\?\\C:\\")
        unc = "\\\\server\\share\\" + "a" * 250
        assert long_path(unc).startswith("\\\\?\\UNC\\server\\share\\")


def test_is_cloud_only_uses_long_path(monkeypatch):
    """os.stat must get the long-path (prefixed) form: without it a 240+ character path fails, the placeholder
    is taken for a local file and reading its fingerprint makes OneDrive download it."""
    from florasort import paths
    long = "C:\\" + "\\".join(["很长的文件夹名称" + "x" * 30] * 8) + "\\a.jpg"
    seen = []

    class St:
        st_file_attributes = paths.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS

    monkeypatch.setattr(paths.os, "stat", lambda p, *a, **k: seen.append(p) or St())
    assert paths.is_cloud_only(long) is True
    assert seen == [paths.long_path(long)]


def test_old_grouping_settings_are_migrated_once(tmp_path):
    """config.json holds every setting: the numbers of the old rule must not reach the new one."""
    path = tmp_path / "config.json"
    old = {"gap_s": 60, "min_sim": 0.6, "max_n": 6, "fallback_gap_s": 30, "fallback_min_sim": 0.8}
    for schema, patch, level in ((2, {}, "normal"), (1, {"gap_s": 45, "max_n": 5}, "normal"), (2, {"min_sim": 0.75}, "strict"),
                                 (2, {"min_sim": 0.5}, "loose"), (2, {"min_sim": "x"}, "normal")):
        path.write_text(json.dumps({"schema": schema, "grouping": {**old, **patch}, "wizard_done": True}), encoding="utf-8")
        cfg = Config(path)
        assert cfg.get("grouping") == {"level": level, "gap_s": 300, "max_n": 30} and cfg.get("wizard_done") is True
    path.write_text(json.dumps({"schema": 1}), encoding="utf-8")
    assert Config(path).get("grouping") == DEFAULTS["grouping"]
    cfg.update({"grouping": {"gap_s": 60, "max_n": 6}})            # chosen on purpose after the upgrade
    assert Config(path).get("grouping") == {"level": "normal", "gap_s": 60, "max_n": 6}


def test_botclip_stands_in_for_plantnet_by_default(tmp_path):
    """Also for those whose file holds the older recommendation; "off" was somebody's choice."""
    assert Config(None).get("botai.clip_mode") == "fallback"
    path = tmp_path / "config.json"
    for schema, mode, want in ((3, "uncertain", "fallback"), (3, "off", "off"), (3, "all", "all"), (4, "uncertain", "uncertain")):
        path.write_text(json.dumps({"schema": schema, "botai": {"clip_mode": mode, "clip_photos_per_group": 3}}), encoding="utf-8")
        cfg = Config(path)
        assert cfg.get("botai.clip_mode") == want and cfg.get("botai.clip_photos_per_group") == 3 and cfg.get("schema") == 4


@pytest.mark.skipif(os.name != "nt", reason="Windows permissions")
def test_folder_that_cannot_be_written_to(tmp_path):
    import subprocess
    from florasort.paths import why_read_only
    d = tmp_path / "照片"
    d.mkdir()
    assert why_read_only(str(d)) == "" and list(d.iterdir()) == []          # nothing is left behind
    assert why_read_only(str(tmp_path / "nope"))
    deep = d
    while len(str(deep)) < 260:
        deep = deep / ("x" * 60)
    os.makedirs("\\\\?\\" + str(deep))
    assert why_read_only(str(deep)) == ""
    who = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
    run = lambda *a: subprocess.run(["icacls", str(d), *a], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    run("/deny", f"{who}:(WD)")                                             # no new files
    try:
        assert os.access(d, os.W_OK) and why_read_only(str(d)) == "没有写入权限"
    finally:
        run("/remove:d", who)
    assert why_read_only(str(d)) == ""
