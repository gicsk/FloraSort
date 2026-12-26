import sqlite3
import threading

import numpy as np
import pytest

from florasort.cache import EmbedCache, KvCache
from florasort.errors import PbiError


def test_kv_roundtrip_and_namespaces(tmp_path):
    kv = KvCache(tmp_path / "cache.sqlite")
    assert kv.get("gbif", "Ficus hirta") is None
    kv.put("gbif", "Ficus hirta", {"accepted": "Ficus hirta", "family": "Moraceae", "cn": "粗叶榕"})
    kv.put("inat_zh", "Ficus hirta", "粗叶榕")
    assert kv.get("gbif", "Ficus hirta")["cn"] == "粗叶榕"
    assert kv.get("inat_zh", "Ficus hirta") == "粗叶榕"
    assert kv.get("taxonclean", "Ficus hirta") is None
    kv.put("gbif", "Ficus hirta", {"v": 2})
    assert kv.get("gbif", "Ficus hirta") == {"v": 2}
    assert kv.count("gbif") == 1 and kv.count() == 2
    kv.delete("gbif", "Ficus hirta")
    assert kv.get("gbif", "Ficus hirta") is None
    kv.close()


def test_kv_many(tmp_path):
    kv = KvCache(tmp_path / "cache.sqlite")
    items = {f"k{i}": {"i": i, "list": [i, "汉字"]} for i in range(1200)}
    kv.put_many("plantnet", items)
    got = kv.get_many("plantnet", [f"k{i}" for i in range(0, 1300, 7)] + ["k0"])
    assert got == {k: items[k] for k in got}
    assert len(got) == len(range(0, 1200, 7))
    assert kv.get_many("plantnet", []) == {}
    kv.put_many("plantnet", {})
    assert kv.clear("plantnet") == 1200


def test_kv_wal_and_persistence(tmp_path):
    path = tmp_path / "cache.sqlite"
    kv = KvCache(path)
    kv.put("botclip", "fp1", [["Ficus hirta", 0.8]])
    kv.close()
    with sqlite3.connect(path) as c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert KvCache(path).get("botclip", "fp1") == [["Ficus hirta", 0.8]]


def test_kv_threads_use_own_connections(tmp_path):
    kv = KvCache(tmp_path / "cache.sqlite")
    errors = []
    conns = set()
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def work(n):
        try:
            with lock:
                conns.add(id(kv._conn()))
            barrier.wait(10)   # all six connections alive at once, so ids cannot be reused
            for i in range(50):
                kv.put("ns", f"{n}-{i}", i)
                assert kv.get("ns", f"{n}-{i}") == i
            kv.put_many("ns", {f"{n}-m{i}": i for i in range(50)})
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert kv.count("ns") == 600
    assert len(conns) == 6
    kv.close()


def test_emb_roundtrip_float16(tmp_path):
    emb = EmbedCache(tmp_path, "bioclip-2")
    assert emb.path.name == "emb_bioclip-2.sqlite"
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(5, 768)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    keys = [f"fp{i}" for i in range(5)]
    emb.put_many(keys, vecs)
    out, found = emb.get_many(["fp3", "missing", "fp0"])
    assert out.dtype == np.float32 and out.shape == (3, 768)
    assert found.tolist() == [True, False, True]
    assert np.allclose(out[0], vecs[3], atol=1e-3)
    assert np.all(out[1] == 0)
    assert emb.count() == 5 and emb.count("fp") == 5 and emb.count("txt:") == 0
    raw = sqlite3.connect(emb.path).execute("SELECT vec FROM emb WHERE key='fp0'").fetchone()[0]
    assert len(raw) == 768 * 2 and np.array_equal(np.frombuffer(raw, "<f2"), vecs[0].astype("<f2"))


def test_emb_text_keys_and_reopen(tmp_path):
    emb = EmbedCache(tmp_path, "bioclip-2")
    emb.put_many(["txt:Ficus hirta", "txt:粗叶榕"], np.ones((2, 4), np.float32))
    emb.put_many(["img1"], np.zeros((1, 4), np.float32))
    assert emb.count("txt:") == 2
    emb.close()
    again = EmbedCache(tmp_path, "bioclip-2")
    assert again.dim == 4
    out, found = again.get_many(["txt:粗叶榕"])
    assert found.all() and np.allclose(out, 1)


def test_emb_empty_cache_and_unknown_dim(tmp_path):
    emb = EmbedCache(tmp_path, "bioclip-1")
    out, found = emb.get_many(["a", "b"])
    assert out.shape == (2, 0) and not found.any()
    emb2 = EmbedCache(tmp_path, "bioclip-1b", dim=512)
    out, found = emb2.get_many(["a"])
    assert out.shape == (1, 512)


def test_emb_dim_mismatch(tmp_path):
    emb = EmbedCache(tmp_path, "bioclip-2")
    emb.put_many(["a"], np.ones((1, 8), np.float32))
    with pytest.raises(PbiError) as ei:
        emb.put_many(["b"], np.ones((1, 16), np.float32))
    assert ei.value.code == "MODEL_MISMATCH"
    with pytest.raises(PbiError):
        EmbedCache(tmp_path, "bioclip-2", dim=16)
    with pytest.raises(ValueError):
        emb.put_many(["a", "b"], np.ones((3, 8), np.float32))


def test_emb_per_model_files(tmp_path):
    a = EmbedCache(tmp_path, "bioclip-2")
    b = EmbedCache(tmp_path, "bioclip-2.5")
    a.put_many(["x"], np.ones((1, 4), np.float32))
    assert b.count() == 0
    assert (tmp_path / "emb_bioclip-2.5.sqlite").exists()
