"""library: scan rules (nearest scientific-name ancestor, exclude at any level, unparsed_dirs,
cloud-only placeholders), name / folder queries, the gallery and the HTTP API. Everything happens
in tmp_path with generated JPEGs."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import florasort.library as library_mod
from florasort.cache import EmbedCache, KvCache
from florasort.config import Config
from florasort.errors import BadInput, PbiError
from florasort.library import Gallery, Library, folder_leaf, safe_folder_name
from florasort.names.gbif import Gbif
from florasort.names.inat import INat
from florasort.names.resolver import NameResolver
from florasort.names.wcvp import Wcvp, build_db

from test_checklists import NAMES_CSV

FAMILY_ZH = {"Moraceae": "桑科", "Orchidaceae": "兰科", "Fabaceae": "豆科", "Asteraceae": "菊科"}


def jpeg(path: Path, color, when: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (32, 24), color)
    exif = Image.Exif()
    if when:
        exif[306] = when            # DateTime
    im.save(path, "JPEG", exif=exif.tobytes())
    return path


@pytest.fixture
def tree(tmp_path) -> Path:
    root = tmp_path / "植物（归档）"
    orchid = root / "兰科 Orchidaceae" / "Cymbidium ensifolium 建兰"
    jpeg(orchid / "a.jpg", (200, 10, 10), "2020:05:01 10:00:00")
    jpeg(orchid / "b.JPG", (10, 200, 10), "2020:05:02 11:00:00")
    jpeg(orchid / "细节" / "c.jpeg", (10, 10, 200))
    moraceae = root / "桑科 Moraceae"
    jpeg(moraceae / "Ficus hirta 粗叶榕" / "d.jpg", (120, 120, 0), "2021:08:30 09:00:00")
    jpeg(moraceae / "Ficus hirta var. glabrescens 光叶粗叶榕" / "e.jpg", (0, 120, 120))
    jpeg(root / "0 未鉴定" / "x.jpg", (1, 2, 3))
    jpeg(root / "待查" / "y.jpg", (4, 5, 6))
    field = root / "2021 野外"
    jpeg(field / "Callerya reticulata 网络鸡血藤" / "f.jpg", (7, 80, 9), "2021:08:30 10:00:00")
    jpeg(field / "跳过" / "Ficus pumila" / "g.jpg", (70, 8, 9))
    (root / "菊科 Compositae").mkdir()
    (root / "notes.txt").write_text("not a photo", encoding="utf-8")
    Image.new("RGB", (8, 8), (9, 9, 9)).save(root / "z.png")
    return root


@pytest.fixture
def resolver(tmp_path):
    src = tmp_path / "wcvp_names.csv"
    src.write_text(NAMES_CSV, encoding="utf-8")
    build_db(src, tmp_path / "wcvp.sqlite")
    wcvp = Wcvp(tmp_path / "wcvp.sqlite")
    kv = KvCache(tmp_path / "cache.sqlite")

    def no_net():
        raise AssertionError("no network in this test")

    r = NameResolver(wcvp, Gbif(kv, no_net, online=False), INat(kv, no_net, enabled=False), kv, FAMILY_ZH)
    yield r
    kv.close()
    wcvp.close()


@pytest.fixture
def lib(tmp_path, tree, resolver) -> Library:
    lib = Library(tmp_path / "data" / "library", resolver, Config(tmp_path / "config.json"))
    lib.set_config([str(tree)], ["0 未鉴定", "跳过"], None)
    return lib


def test_scan_rules(lib, tree):
    res = lib.scan()
    assert res["photos"] == 6 and res["species"] == 3 and res["n_unlabeled"] == 2
    assert res["skipped_cloud_only"] == 0 and res["errors"] == 0
    assert lib.species == ["Callerya reticulata", "Cymbidium ensifolium", "Ficus hirta"]
    by_name = {os.path.basename(p["path"]): p for p in lib.photos}
    assert set(by_name) == {"a.jpg", "b.JPG", "c.jpeg", "d.jpg", "e.jpg", "f.jpg"}   # x, g excluded; y, z unlabeled
    a = by_name["a.jpg"]
    assert a["species"] == "Cymbidium ensifolium" and a["cn"] == "建兰" and a["infra"] == ""
    assert a["label_folder"] == "Cymbidium ensifolium 建兰"
    assert a["top_folder"] == a["family_folder"] == "兰科 Orchidaceae"
    assert a["taken"] == "2020-05-01T10:00:00" and len(a["fp"]) == 20
    assert by_name["c.jpeg"]["label_folder"] == "Cymbidium ensifolium 建兰"     # nearest named ancestor
    e = by_name["e.jpg"]
    assert e["species"] == "Ficus hirta" and e["infra"] == "var. glabrescens" and e["cn"] == "光叶粗叶榕"
    f = by_name["f.jpg"]
    assert f["top_folder"] == "2021 野外" and f["family_folder"] == ""
    assert len({p["fp"] for p in lib.photos}) == 6

    st = lib.status()
    assert set(st["unparsed_dirs"]) == {str(tree), str(tree / "待查")}
    assert st["photos"] == 6 and st["species"] == 3 and st["n_files"] == 8 and st["scanned"]
    assert st["roots"] == [str(tree)] and st["archive_root"] == str(tree) and st["embedded"] == {}

    # index.json survives a restart
    again = Library(lib.root, lib.resolver, None)
    assert again.species == lib.species and len(again.photos) == 6
    assert again.config()["exclude"] == ["0 未鉴定", "跳过"]


def test_scan_file_names_and_chinese_only_names(tmp_path, resolver):
    root = tmp_path / "lib"
    misc = root / "杂项"
    jpeg(misc / "Cymbidium ensifolium 建兰 (2).jpg", (200, 10, 10))   # the photo's own name
    jpeg(misc / "Ficus_hirta_03.JPG", (120, 120, 0))                  # Latin only: known to WCVP
    jpeg(misc / "Photo edited.jpg", (1, 1, 1))                         # Latin-looking, unknown: no
    jpeg(misc / "IMG_4447.jpg", (2, 2, 2))
    jpeg(misc / "粗叶榕_2.jpg", (3, 3, 3))                             # Chinese only, paired below
    jpeg(root / "Ficus hirta 粗叶榕" / "d.jpg", (4, 4, 4))
    jpeg(root / "Ficus hirta 粗叶榕" / "Cymbidium ensifolium.jpg", (5, 5, 5))   # own name beats folder
    jpeg(root / "建兰" / "h.jpg", (6, 6, 6))                           # Chinese-only folder
    jpeg(root / "02 网络鸡血藤" / "花" / "i.jpg", (7, 7, 7))            # via a checklist, subfolder
    jpeg(root / "待查" / "y.jpg", (8, 8, 8))                           # unknown Chinese: unparsed
    jpeg(root / "0 未鉴定" / "x.jpg", (9, 9, 9))                       # default exclude "未鉴定"
    lib = Library(tmp_path / "data", resolver, None)
    assert lib.config()["exclude"] == ["未鉴定"]
    lib.set_config([str(root)], None, None)
    lib.cn_lookup = lambda: {"网络鸡血藤": "Callerya reticulata"}
    res = lib.scan()
    by = {os.path.basename(p["path"]): p for p in lib.photos}
    assert set(by) == {"Cymbidium ensifolium 建兰 (2).jpg", "Ficus_hirta_03.JPG", "粗叶榕_2.jpg", "d.jpg",
                       "Cymbidium ensifolium.jpg", "h.jpg", "i.jpg"}
    assert by["Cymbidium ensifolium 建兰 (2).jpg"]["species"] == "Cymbidium ensifolium"
    assert by["Cymbidium ensifolium 建兰 (2).jpg"]["cn"] == "建兰"
    assert by["Cymbidium ensifolium 建兰 (2).jpg"]["label_folder"] == ""
    assert by["Ficus_hirta_03.JPG"]["species"] == "Ficus hirta"
    assert by["粗叶榕_2.jpg"]["species"] == "Ficus hirta" and by["粗叶榕_2.jpg"]["cn"] == "粗叶榕"
    assert by["Cymbidium ensifolium.jpg"]["species"] == "Cymbidium ensifolium"
    assert by["h.jpg"]["species"] == "Cymbidium ensifolium" and by["h.jpg"]["label_folder"] == "建兰"
    assert by["i.jpg"]["species"] == "Callerya reticulata" and by["i.jpg"]["label_folder"] == "02 网络鸡血藤"
    assert res["by_file_name"] == 3 and res["by_chinese_name"] == 3
    assert res["n_unlabeled"] == 3                                     # Photo edited, IMG_4447, y
    assert set(lib.status()["unparsed_dirs"]) == {str(misc), str(root / "待查")}
    # the Chinese-only folder joins the species' existing folders
    assert "建兰" in " ".join(lib.existing_folders("Cymbidium ensifolium"))


def test_photographer_and_typo_in_file_names_make_no_new_species(tmp_path, resolver):
    """"中文名 学名-拍摄者 (1).JPG" in the species folder: "Ficus hirta-" was a species of its own, which took
    half of the learning layer's probability away from "Ficus hirta"."""
    root = tmp_path / "lib"
    names = ("d.jpg", "粗叶榕 Ficus hirta-张三 (1).JPG", "粗叶榕 Ficus hirt-张三 (2).JPG")
    for i, name in enumerate(names):
        jpeg(root / "Ficus hirta 粗叶榕" / name, (4, 4, 40 * i))
    jpeg(root / "杂项" / "建兰 Cymbidium ensifolium-张三.jpg", (9, 9, 9))
    jpeg(root / "Ficus novaspecies 新榕" / "Ficus nondum 未名榕.jpg", (7, 7, 7))      # neither is known: its own name counts
    jpeg(root / "Ficus hirta 粗叶榕" / "Machilus velutina 绒毛润楠.jpg", (3, 3, 3))     # unknown to WCVP, but another plant
    lib = Library(tmp_path / "data", resolver, None)
    lib.set_config([str(root)], None, None)
    assert lib.scan()["by_file_name"] == 3
    assert lib.species == ["Cymbidium ensifolium", "Ficus hirta", "Ficus nondum", "Machilus velutina"]
    by = {os.path.basename(p["path"]): p for p in lib.photos}
    assert {by[n]["label_folder"] for n in names} == {"Ficus hirta 粗叶榕"} and {by[n]["cn"] for n in names} == {"粗叶榕"}
    assert by["建兰 Cymbidium ensifolium-张三.jpg"]["cn"] == "建兰"


def test_genus_folders_are_not_listed_as_unreadable(tmp_path, resolver):
    """"Ficus sp. 榕属", as the review page makes them: no reference photos, but nothing to rename either."""
    root = tmp_path / "g"
    for i, name in enumerate(("Ficus sp. 榕属", "Ficus sp. 1", "其它 abc")):
        jpeg(root / name / f"{i}.jpg", (10 * i, 90, 90))
    lib = Library(tmp_path / "data" / "library", resolver, Config(tmp_path / "config.json"))
    lib.set_config([str(root)], [], None)
    res = lib.scan(None)
    assert res["photos"] == 0 and res["n_unlabeled"] == 3
    assert lib.status()["unparsed_dirs"] == [str(root / "其它 abc")]


def test_folders_added_during_a_scan_are_scanned_too(lib, tree, tmp_path):
    more = tmp_path / "more"
    jpeg(more / "Rosa chinensis 月季花" / "r.jpg", (1, 2, 200))

    class Job:
        def stage(self, *a, **k):
            if lib.config()["roots"] == [str(tree)]:
                lib.set_config([str(tree), str(more)], ["0 未鉴定", "跳过"], None)

        def __getattr__(self, _name):
            return lambda *a, **k: None
    assert lib.scan(Job())["photos"] == 7
    assert "Rosa chinensis" in lib.species


def test_exclude_ignores_numbering():
    from florasort.library import _cn_only_name, _excluded
    names = {"未鉴定"}
    assert _excluded("0 未鉴定", names) and _excluded("01-未鉴定", names) and _excluded("未鉴定", names)
    assert not _excluded("未鉴定照片", names) and not _excluded("2021-8-30", names)
    assert _cn_only_name("03 建兰 (2)") == "建兰" and _cn_only_name("建兰_02") == "建兰"
    assert _cn_only_name("IMG_4447") == "" and _cn_only_name("兰") == ""
    assert _cn_only_name("1" * 40 + "x") == ""      # no catastrophic backtracking


def test_rescan_reuses_unchanged_and_sees_changes(lib, tree):
    lib.scan()
    old = {p["path"]: p["fp"] for p in lib.photos}
    res = lib.scan()
    assert res["reused"] == 6
    d = tree / "桑科 Moraceae" / "Ficus hirta 粗叶榕" / "d.jpg"
    with open(d, "ab") as fh:
        fh.write(b"\0" * 10)
    os.utime(d, (os.path.getatime(d), os.path.getmtime(d) + 5))
    res = lib.scan()
    assert res["reused"] == 5
    new = {p["path"]: p["fp"] for p in lib.photos}
    assert new[str(d)] != old[str(d)]


def test_cloud_only_and_absolute_exclude(lib, tree, monkeypatch):
    monkeypatch.setattr(library_mod, "_cloud_only", lambda entry: entry.name == "a.jpg")
    lib.set_config([str(tree)], ["0 未鉴定", "跳过", str(tree / "桑科 Moraceae")], None)
    res = lib.scan()
    assert res["skipped_cloud_only"] == 1
    assert {os.path.basename(p["path"]) for p in lib.photos} == {"b.JPG", "c.jpeg", "f.jpg"}


def test_names_and_folders(lib, tree):
    lib.scan()
    assert lib.cn_to_sci()["建兰"] == "Cymbidium ensifolium"
    assert lib.cn_to_sci()["光叶粗叶榕"] == "Ficus hirta"
    # synonyms resolve through same_species_keys (Callerya reticulata = Wisteriopsis reticulata)
    assert lib.index_of("Wisteriopsis reticulata") == lib.species.index("Callerya reticulata")
    assert lib.index_of("Ficus hirta") == 2 and lib.index_of("Ficus pumila") is None
    assert lib.cn_name("Wisteriopsis reticulata") == "网络鸡血藤"
    assert lib.cn_name("Ficus pumila") == ""
    moraceae = tree / "桑科 Moraceae"
    assert lib.existing_folders("Ficus hirta") == [str(moraceae / "Ficus hirta 粗叶榕"),
                                                   str(moraceae / "Ficus hirta var. glabrescens 光叶粗叶榕")]

    assert lib.family_folder("Moraceae") == "桑科 Moraceae"
    assert lib.family_folder("Asteraceae") == "菊科 Compositae"          # conserved alternative name
    assert lib.family_folder("Fabaceae") == "豆科 Fabaceae"              # new folder name
    assert lib.family_folder("") == "1 未分类"

    assert lib.target_folder("Ficus hirta", "粗叶榕") == (str(moraceae / "Ficus hirta 粗叶榕"), True, "")
    path, exists, note = lib.target_folder("Wisteriopsis reticulata", "网络鸡血藤")
    assert path == str(tree / "豆科 Fabaceae" / "Wisteriopsis reticulata 网络鸡血藤") and not exists
    assert note == "已有同种文件夹：" + os.path.join("2021 野外", "Callerya reticulata 网络鸡血藤")
    path, _, _ = lib.target_folder("Cymbidium ensifolium", "")
    assert path == str(tree / "兰科 Orchidaceae" / "Cymbidium ensifolium 建兰")

    lib.set_config([str(tree)], ["0 未鉴定"], "")
    assert lib.config()["archive_root"] == ""
    assert lib.target_folder("Ficus hirta", "粗叶榕") == ("", False, "")
    assert Library(lib.root, lib.resolver, None).config()["archive_root"] == ""   # cleared stays cleared


def test_species_folder_preferred_over_infraspecific(lib, tree):
    """A variety folder with more photos must not become the filing target of the species."""
    moraceae = tree / "桑科 Moraceae"
    var_dir = moraceae / "Ficus hirta var. glabrescens 光叶粗叶榕"
    for n in range(3):
        jpeg(var_dir / f"v{n}.jpg", (n, 50, 50))
    jpeg(tree / "2021 野外" / "Ficus hirta 粗叶榕" / "h1.jpg", (5, 5, 50))
    jpeg(tree / "2021 野外" / "Ficus hirta 粗叶榕" / "h2.jpg", (5, 6, 50))
    lib.scan()
    assert lib.existing_folders("Ficus hirta") == [str(tree / "2021 野外" / "Ficus hirta 粗叶榕"),
                                                   str(moraceae / "Ficus hirta 粗叶榕"), str(var_dir)]
    # the target stays the species folder inside the family folder
    assert lib.target_folder("Ficus hirta", "粗叶榕") == (str(moraceae / "Ficus hirta 粗叶榕"), True, "")


def test_family_folder_chinese_only_dirs(lib, tree, tmp_path):
    arch = tmp_path / "归档"
    (arch / "II 豆科").mkdir(parents=True)
    (arch / "桑科").mkdir()
    lib.set_config([str(tree)], ["0 未鉴定"], str(arch))
    assert lib.family_folder("Fabaceae") == "II 豆科"       # Chinese-only folder with the right name
    assert lib.family_folder("Moraceae") == "桑科"
    # no Chinese name known (iNaturalist off): must not grab an unrelated Chinese-only folder
    assert lib.family_folder("Lauraceae") == "Lauraceae"


def test_set_config_validation(lib, tree, tmp_path):
    with pytest.raises(BadInput):
        lib.set_config(["relative\\path"], [], None)
    with pytest.raises(BadInput):
        lib.set_config([str(tmp_path / "missing")], [], None)
    with pytest.raises(BadInput):
        lib.set_config("not a list", [], None)
    with pytest.raises(BadInput):
        lib.set_config([str(tree)], [], str(tmp_path / "missing"))
    other = tmp_path / "other"
    other.mkdir()
    st = lib.set_config([f'"{tree}"', str(tree) + os.sep, str(other), ""], [" 0 未鉴定 ", "0 未鉴定"], None)
    assert st["roots"] == [str(tree), str(other)] and st["exclude"] == ["0 未鉴定"]
    assert st["archive_root"] == str(tree)
    st = lib.set_config([str(tree)], [], str(other))
    assert st["archive_root"] == str(other)
    empty = Library(tmp_path / "fresh", None, None)
    assert empty.config() == {"roots": [], "exclude": ["未鉴定"], "archive_root": None}
    with pytest.raises(BadInput):
        empty.scan()


def test_helpers():
    assert safe_folder_name(' Ficus  hirta: <粗叶榕>. ') == "Ficus hirta 粗叶榕"
    assert folder_leaf("{accepted} {cn}", accepted="Ficus hirta", cn="") == "Ficus hirta"
    assert folder_leaf("{cn}（{accepted}）", accepted="Ficus hirta", cn="粗叶榕") == "粗叶榕（Ficus hirta）"
    assert folder_leaf("{bogus", accepted="Ficus hirta", cn="粗叶榕") == "Ficus hirta 粗叶榕"


# -- gallery ----------------------------------------------------------------------------------------
def test_gallery(lib, tmp_path):
    lib.scan()
    emb = EmbedCache(tmp_path / "cache", "test-model")
    assert lib.gallery("test-model", emb) is None                  # nothing embedded yet
    photos = {os.path.basename(p["path"]): p for p in lib.photos}
    vecs = {"a.jpg": [1, 0, 0, 0], "b.JPG": [0, 1, 0, 0], "d.jpg": [0, 0, 2, 0]}   # d not normalized
    emb.put_many([photos[n]["fp"] for n in vecs], np.array(list(vecs.values()), dtype=np.float32))
    assert lib.embedded_count(emb) == 3
    assert lib.embedded_counts(tmp_path / "cache", ["test-model"]) == {"test-model": 3}
    assert lib.embedded_counts(tmp_path / "cache", ["other-model"]) == {"other-model": 0}
    assert not (tmp_path / "cache" / "emb_other-model.sqlite").exists()   # counting creates no file

    g = lib.gallery("test-model", emb)
    assert isinstance(g, Gallery) and len(g) == 3 and g.species == lib.species
    assert np.allclose(np.linalg.norm(g.photo_emb, axis=1), 1.0, atol=1e-3)
    q = np.array([[0.6, 0.8, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    sims, refs = g.gallery_sims(q)
    assert sims.dtype == np.float32 and sims.shape == (3,)
    callerya, cymbidium, ficus = range(3)
    assert sims[callerya] == -1 and refs[callerya] == ""           # no embedded photo
    assert sims[cymbidium] == pytest.approx(0.8, abs=1e-3)          # best of a (0.6) and b (0.8)
    assert refs[cymbidium] == photos["b.JPG"]["path"]
    assert sims[ficus] == pytest.approx(1.0, abs=1e-3) and refs[ficus] == photos["d.jpg"]["path"]
    sims, _ = g.gallery_sims(q[1])                                  # a single vector works too
    assert sims[ficus] == pytest.approx(1.0, abs=1e-3)
    sims, refs = g.gallery_sims(q, exclude_days=["2020-05-02"])     # b was taken that day
    assert sims[cymbidium] == pytest.approx(0.6, abs=1e-3) and refs[cymbidium] == photos["a.jpg"]["path"]
    emb.close()


class FakeEngine:
    model_id = "test-model"

    def __init__(self, ok=True, cached=False):
        self.ok, self.jobs, self.loaded, self.cached = ok, [], False, cached

    def has_all(self, fps):
        assert fps and all(fps)
        return self.cached

    def available(self):
        return (True, "") if self.ok else (False, "还没有安装模型")

    def ensure_loaded(self, job=None):
        self.loaded = True
        return {}

    def embed(self, paths, fps, job=None):
        self.jobs.append(job)
        job.check()
        job.stage("x", "should be ignored")
        ok = np.array([not p.endswith("c.jpeg") for p in paths])
        return np.zeros((len(paths), 4), dtype=np.float32), ok


class RecordingJob:
    def __init__(self):
        self.stages, self.warnings, self.checks = [], [], 0

    def stage(self, key, label, total=None):
        self.stages.append(key)

    def progress(self, *a, **k):
        pass

    def warn(self, msg):
        self.warnings.append(msg)

    def check(self):
        self.checks += 1


def test_embed(lib, tree):
    lib.scan()
    os.remove(tree / "2021 野外" / "Callerya reticulata 网络鸡血藤" / "f.jpg")   # moved away since the scan
    eng, job = FakeEngine(), RecordingJob()
    res = lib.embed(eng, job)
    assert eng.loaded and res == {"model_id": "test-model", "photos": 6, "embedded": 4, "failed": 1, "skipped": 1}
    assert job.stages == ["load", "embed"] and job.checks >= 2 and len(job.warnings) == 2
    done, job = FakeEngine(cached=True), RecordingJob()             # nothing is missing: the model stays on the disk
    assert lib.embed(done, job)["embedded"] == 4 and not done.loaded and job.stages == ["embed"]
    with pytest.raises(PbiError) as ei:
        lib.embed(FakeEngine(ok=False), RecordingJob())
    assert ei.value.code == "MODEL_NOT_INSTALLED"


# -- HTTP API -------------------------------------------------------------------------------------------
def test_api_flow(live_server, tree):
    ctx = live_server.ctx
    ctx.config.update({"names": {"gbif_online": False, "inat_zh": False}})
    if not ctx.library:
        pytest.skip(f"library unavailable: {ctx.unavailable}")
    status, err = live_server.json("POST", "/api/library/scan", {}, {"X-PBI": "1"})
    assert status == 400                                             # no roots yet
    status, st = live_server.json("PUT", "/api/library", {"roots": [str(tree)], "exclude": ["0 未鉴定", "跳过"],
                                                          "archive_root": None}, {"X-PBI": "1"})
    assert status == 200 and st["roots"] == [str(tree)] and st["archive_root"] == str(tree)
    status, err = live_server.json("PUT", "/api/library", {"roots": ["C:\\definitely\\missing\\dir"]}, {"X-PBI": "1"})
    assert status == 400 and err["error"]["code"] == "BAD_INPUT"

    status, out = live_server.json("POST", "/api/library/scan", {}, {"X-PBI": "1"})
    assert status == 202
    job = ctx.jobs.get(out["job_id"])
    assert job.wait(30) and job.state == "done", job.to_dict()
    assert job.result["photos"] == 6

    status, st = live_server.json("GET", "/api/library")
    assert status == 200
    assert set(st) >= {"roots", "exclude", "archive_root", "scanned", "photos", "species", "n_unlabeled",
                       "unparsed_dirs", "embedded"}
    assert st["photos"] == 6 and st["species"] == 3 and st["n_unlabeled"] == 2
    status, sysst = live_server.json("GET", "/api/status")
    assert sysst["library"] == {"photos": 6, "species": 3}

    # archive_root omitted: a defaulted one follows the new first root; "" clears it
    status, st = live_server.json("PUT", "/api/library", {"roots": [str(tree / "桑科 Moraceae"), str(tree)]},
                                  {"X-PBI": "1"})
    assert st["archive_root"] == str(tree / "桑科 Moraceae") and st["exclude"] == ["0 未鉴定", "跳过"]
    status, st = live_server.json("PUT", "/api/library", {"roots": [str(tree)], "archive_root": ""}, {"X-PBI": "1"})
    assert st["archive_root"] == ""
    # the pages do not show it: a stored one that is gone (drive not connected, renamed) must not stop them
    gone = tree.parent / "archive"
    gone.mkdir()
    live_server.json("PUT", "/api/library", {"roots": [str(tree)], "archive_root": str(gone)}, {"X-PBI": "1"})
    status, st = live_server.json("PUT", "/api/library", {"roots": [str(tree)], "exclude": ["x"]}, {"X-PBI": "1"})
    assert status == 200 and st["archive_root"] == str(gone)
    gone.rmdir()
    status, st = live_server.json("PUT", "/api/library", {"roots": [str(tree)], "exclude": ["y"]}, {"X-PBI": "1"})
    assert status == 200 and st["exclude"] == ["y"] and st["archive_root"] == str(tree)

    status, err = live_server.json("POST", "/api/library/embed", {}, {"X-PBI": "1"})
    if not ctx.engine:
        assert status == 412 and err["error"]["code"] == "MODEL_NOT_INSTALLED"
    else:
        assert status in (202, 412)
