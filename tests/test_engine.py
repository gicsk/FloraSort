"""BioclipEngine over the numpy fake worker (SPEC 5.4 / 8.3): availability, ensure_loaded, embed with
the fingerprint cache (no worker start when all cached), rank_tol + log_z, label_matrix (ToL rows,
aliases, text fallback cached as txt:<name>), HEIC, model switch, idle unload, self-test, shutdown."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_worker  # noqa: E402

from florasort.bioclip.engine import BioclipEngine  # noqa: E402
from florasort.bioclip.models import ModelManager  # noqa: E402
from florasort.bioclip.runtime import RuntimeManager  # noqa: E402
from florasort.config import Config  # noqa: E402
from florasort.errors import PbiError  # noqa: E402
from florasort.paths import Paths  # noqa: E402

FAKE = HERE / "fake_worker.py"
DIM = fake_worker.DEFAULT_DIM
NAMES = [n for n, _ in fake_worker.DEFAULT_NAMES]


class Job:
    def __init__(self):
        self.inc = 0
        self.messages = []
        self.warnings = []
        self.stages = []
        self.checks = 0

    def plan(self, stages):
        pass

    def stage(self, key, label, total=None):
        self.stages.append(key)

    def progress(self, done=None, *, inc=0, total=None, message=None):
        self.inc += inc
        if message:
            self.messages.append(message)

    def warn(self, msg):
        self.warnings.append(msg)

    def check(self):
        self.checks += 1


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PBI_WORKER_PYTHON", sys.executable)
    paths = Paths.from_root(tmp_path / "data")
    paths.ensure()
    config = Config(paths.config_file)
    reg = tmp_path / "models.json"
    reg.write_text('{"models": []}', encoding="utf-8")
    models = ModelManager(paths.models, reg, config, None)
    fake_worker.make_fake_model_dir(paths.models / "fake-bioclip")
    runtime = RuntimeManager(paths.runtime, None, config, None, paths.logs)
    engine = BioclipEngine(models, runtime, paths, config, script=FAKE)
    yield engine
    engine.shutdown()


def jpeg(path: Path, color) -> str:
    Image.new("RGB", (64, 48), color).save(path, "JPEG")
    return str(path)


def photos(tmp_path) -> tuple[list[str], list[str]]:
    d = tmp_path / "photos"
    d.mkdir(exist_ok=True)
    paths = [jpeg(d / "IMG_1@Ficus_hirta.jpg", (30, 140, 30)), jpeg(d / "IMG_2@Lantana_camara.jpg", (220, 80, 160)),
             jpeg(d / "plain.jpg", (100, 100, 220))]
    (d / "broken.jpg").write_bytes(b"not a jpeg")
    paths.append(str(d / "broken.jpg"))
    return paths, [f"fp{i:02d}" for i in range(len(paths))]


def test_available_and_status_before_start(env):
    ok, reason = env.available()
    assert ok and reason == ""
    assert env.model_id == "fake-bioclip" and env.dim == DIM and env.logit_scale == 100.0
    st = env.status()
    assert st["worker"] == "stopped" and st["active_model"] == "fake-bioclip" and st["model_id"] is None


def test_not_available_reasons(env, monkeypatch):
    env.config.update({"bioclip": {"enabled": False}})
    assert env.available() == (False, "本地 BioCLIP 已在设置里关闭")
    env.config.update({"bioclip": {"enabled": True}})
    monkeypatch.delenv("PBI_WORKER_PYTHON")
    ok, reason = env.available()
    assert not ok and "运行环境" in reason
    with pytest.raises(PbiError) as ei:
        env.ensure_loaded()
    assert ei.value.code == "WORKER_NOT_INSTALLED"
    monkeypatch.setenv("PBI_WORKER_PYTHON", sys.executable)
    env.models.remove("fake-bioclip")
    ok, reason = env.available()
    assert not ok and "模型" in reason
    with pytest.raises(PbiError) as ei:
        env.ensure_loaded()
    assert ei.value.code == "MODEL_NOT_INSTALLED"


def test_ensure_loaded_and_rank(env, tmp_path):
    job = Job()
    info = env.ensure_loaded(job)
    assert info["model_id"] == "fake-bioclip" and info["dim"] == DIM and info["n_tol"] == len(NAMES)
    assert any("加载" in m for m in job.messages)
    st = env.status()
    assert st["worker"] == "ready" and st["model_id"] == "fake-bioclip" and st["pid"] and st["python"] == sys.executable
    pid = st["pid"]
    assert env.ensure_loaded()["model_id"] == "fake-bioclip" and env.status()["pid"] == pid   # no reload

    paths, fps = photos(tmp_path)
    emb, ok = env.embed(paths, fps, job)
    assert emb.shape == (4, DIM) and emb.dtype == np.float32 and ok.tolist() == [True, True, True, False]
    tops, log_z = env.rank_tol(emb[:2], k=3)
    assert [t[0][0] for t in tops] == ["Ficus hirta", "Lantana camara"]
    assert log_z.shape == (2,) and np.all(np.isfinite(log_z))
    assert all(0 < p <= 1 for _, p in tops[0])
    one, lz = env.rank_open(emb[0], k=1)                  # 1-D query, alias name
    assert one[0][0][0] == "Ficus hirta" and lz.shape == (1,)
    assert env.tol_names() == NAMES


def test_embed_uses_cache_first(env, tmp_path):
    paths, fps = photos(tmp_path)
    job = Job()
    emb, ok = env.embed(paths + [paths[0]], fps + [fps[0]], job)      # a duplicate photo
    assert ok.tolist() == [True, True, True, False, True] and np.allclose(emb[0], emb[4])
    assert job.inc == 5 and job.checks >= 1
    cache = env.emb_cache()
    assert cache.count() == 3                                          # failed photo not cached
    assert cache.known([*fps, "x"]) == set(fps[:3])
    env.unload()
    assert env.status()["worker"] == "stopped"
    assert env.has_all(fps[:3]) and not env.has_all(fps) and env.status()["worker"] == "stopped"
    job2 = Job()
    emb2, ok2 = env.embed(paths[:3], fps[:3], job2)
    assert ok2.all() and np.allclose(emb2, emb[:3], atol=2e-3)        # fp16 cache round trip
    assert job2.inc == 3
    assert env.status()["worker"] == "stopped"                         # all cached: no worker start
    emb3, ok3 = env.embed(paths[3:], fps[3:])                          # a miss starts it again
    assert not ok3.any() and env.status()["worker"] == "ready"
    e0, o0 = env.embed([], [])
    assert e0.shape == (0, DIM) and o0.shape == (0,)


def test_embed_without_fingerprints(env, tmp_path):
    paths, _ = photos(tmp_path)
    emb, ok = env.embed(paths[:2], ["", ""])
    assert ok.all() and env.emb_cache().count() == 0


def test_heic_is_converted(env, tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    p = tmp_path / "IMG_9@Ficus_pumila.heic"
    Image.new("RGB", (64, 48), (40, 160, 40)).save(p, "HEIF")
    emb, ok = env.embed([str(p)], ["heicfp000000000000001"])
    assert ok.all()
    assert list(Path(env.paths.heic).glob("*.jpg"))


def test_label_matrix(env):
    names = ["Ficus hirta", "Ficus erecta", "Nonexistus plantus", "Lantana camara"]
    aliases = {"Ficus erecta": "Ficus pumila", "Nonexistus plantus": "Nonexistus plantus"}
    E, missing = env.label_matrix(names, aliases)
    assert E.shape == (DIM, 4) and E.flags.c_contiguous and missing == ["Nonexistus plantus"]
    tol = np.load(env.models.model_dir("fake-bioclip") / "tol_plants_f16.npy").astype(np.float32)
    assert np.allclose(E[:, 0], tol[:, NAMES.index("Ficus hirta")])
    assert np.allclose(E[:, 1], tol[:, NAMES.index("Ficus pumila")])     # via the alias
    assert np.isclose(np.linalg.norm(E[:, 2]), 1, atol=1e-3)
    assert env.emb_cache().count("txt:") == 1
    E2, missing2 = env.label_matrix(["Nonexistus plantus"])              # second time from the cache
    assert missing2 == ["Nonexistus plantus"] and np.allclose(E2[:, 0], E[:, 2], atol=2e-3)
    E3, m3 = env.label_matrix([])
    assert E3.shape == (DIM, 0) and m3 == []
    many = [f"Fakeus sp{i}" for i in range(70)]                         # > 32: several text_embed calls
    E4, m4 = env.label_matrix(many)
    assert E4.shape == (DIM, 70) and len(m4) == 70


def test_model_switch_reloads(env, tmp_path):
    other_names = ["Pinus massoniana", "Camellia oleifera", "Smilax china"]
    fake_worker.make_fake_model_dir(env.paths.models / "fake-b", names=other_names, dim=32, model_id="fake-b")
    env.models.activate("fake-bioclip")
    assert env.ensure_loaded()["model_id"] == "fake-bioclip"
    paths, fps = photos(tmp_path)
    env.embed(paths[:1], fps[:1])
    assert env.has_all(fps[:1])
    env.models.activate("fake-b")
    assert env.model_id == "fake-bioclip"                # pinned until the next ensure_loaded
    assert not env.has_all(fps[:1])                      # the features of the other model do not count
    info = env.ensure_loaded()
    assert info["model_id"] == "fake-b" and env.model_id == "fake-b" and env.dim == 32
    assert env.tol_names() == other_names
    emb, ok = env.embed(paths[:1], fps[:1])               # separate cache per model
    assert emb.shape == (1, 32) and ok.all()
    assert env.emb_cache().model_id == "fake-b" and env.emb_cache().count() == 1


def test_idle_unload_and_lazy_reload(env, monkeypatch):
    monkeypatch.setattr(env, "_idle_s", lambda: 0.4)
    env.ensure_loaded()
    deadline = time.monotonic() + 10
    while env.status()["worker"] != "stopped" and time.monotonic() < deadline:
        time.sleep(0.1)
    assert env.status()["worker"] == "stopped"
    q = np.zeros((1, DIM), np.float32)
    q[0, 0] = 1.0
    tops, _ = env.rank_tol(q, k=1)                        # worker restarted and model reloaded
    assert len(tops[0]) == 1 and env.status()["worker"] == "ready"


def test_idle_time_from_the_settings_counts_at_once(env, monkeypatch):
    idle = [None]
    monkeypatch.setattr(env, "_idle_s", lambda: idle[0])
    env.apply_idle()                                      # nothing is running yet
    env.ensure_loaded()
    idle[0] = 0.3
    env.apply_idle()
    deadline = time.monotonic() + 10
    while env.status()["worker"] != "stopped" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert env.status()["worker"] == "stopped"


def test_crash_during_embed_is_retried(env, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_CRASH_OP", "embed_images")
    monkeypatch.setenv("FAKE_WORKER_CRASH_MARKER", str(tmp_path / "crashed"))
    paths, fps = photos(tmp_path)
    emb, ok = env.embed(paths[:2], fps[:2])
    assert ok.all() and env.status()["restarts"] == 1


def test_self_test_and_runtime_test(env):
    job = Job()
    res = env.runtime_test(job)
    assert res["python"] and res["device"] == "cpu" and res["model_id"] == "fake-bioclip"
    assert res["top1"] in NAMES and res["img_s"] is not None and res["load_s"] is not None
    assert job.stages == ["hello", "model"]
    env.models.remove("fake-bioclip")
    res = env.runtime_test()
    assert res["model_id"] is None and "只测试了运行环境" in res["note"]


def test_concurrent_calls_share_one_worker(env, tmp_path):
    paths, fps = photos(tmp_path)
    env.ensure_loaded()
    pid = env.status()["pid"]
    errors = []

    def work(i):
        try:
            emb, _ = env.embed(paths[:3], [f"t{i}-{k}" for k in range(3)])
            env.rank_tol(emb, k=2)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and env.status()["pid"] == pid


def test_shutdown(env):
    env.ensure_loaded()
    env.shutdown()
    assert env.status()["worker"] == "stopped"


def test_release_stops_the_worker_and_the_next_call_reloads(env):
    env.ensure_loaded()
    env.tol_index()
    assert env.release() is True
    assert env.status()["worker"] == "stopped" and env._tol is None
    assert env.release() is False                                # nothing running: nothing to do
    q = np.zeros((1, DIM), np.float32)
    q[0, 0] = 1.0
    tops, _ = env.rank_tol(q, k=1)
    assert len(tops[0]) == 1 and env.status()["worker"] == "ready"
