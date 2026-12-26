"""SQLite caches (SPEC 4.6): cache.sqlite key-value store and one emb_<model_id>.sqlite per model.

Both use WAL mode and one connection per thread. Embeddings are stored as little-endian float16
and returned as float32.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .errors import PbiError
from .fsutil import slug

log = logging.getLogger(__name__)

_CHUNK = 500  # stay well below SQLite's bound-parameter limit


class _Conn(sqlite3.Connection):
    """Subclass only so connections can be tracked in a WeakSet."""


class _SqliteFile:
    _SCHEMA = ""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns: "weakref.WeakSet[_Conn]" = weakref.WeakSet()
        self._conns_lock = threading.Lock()
        c = self._conn()
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(self._SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(str(self.path), timeout=30, isolation_level=None,
                                check_same_thread=False, factory=_Conn)
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = c
            with self._conns_lock:
                self._conns.add(c)
        return c

    def _write(self, sql: str, rows: Iterable[tuple]) -> None:
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            c.executemany(sql, rows)
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Close every connection (all threads). Later calls reopen lazily."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns = weakref.WeakSet()
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()


class KvCache(_SqliteFile):
    """Namespaced JSON values: kv(ns, key, value, updated)."""

    _SCHEMA = """CREATE TABLE IF NOT EXISTS kv (ns TEXT NOT NULL, key TEXT NOT NULL, value TEXT,
                 updated REAL, PRIMARY KEY (ns, key));"""

    def get(self, ns, key) -> Any | None:
        row = self._conn().execute("SELECT value FROM kv WHERE ns=? AND key=?", (ns, str(key))).fetchone()
        return _loads(row[0]) if row else None

    def put(self, ns, key, value) -> None:
        self._conn().execute("INSERT OR REPLACE INTO kv (ns, key, value, updated) VALUES (?,?,?,?)",
                             (ns, str(key), json.dumps(value, ensure_ascii=False), time.time()))

    def get_many(self, ns, keys) -> dict:
        """{key: value} for the keys that are present."""
        keys = [str(k) for k in dict.fromkeys(keys)]
        out: dict = {}
        c = self._conn()
        for i in range(0, len(keys), _CHUNK):
            chunk = keys[i:i + _CHUNK]
            q = f"SELECT key, value FROM kv WHERE ns=? AND key IN ({','.join('?' * len(chunk))})"
            for k, v in c.execute(q, (ns, *chunk)):
                out[k] = _loads(v)
        return out

    def put_many(self, ns, items: dict) -> None:
        if not items:
            return
        now = time.time()
        self._write("INSERT OR REPLACE INTO kv (ns, key, value, updated) VALUES (?,?,?,?)",
                    [(ns, str(k), json.dumps(v, ensure_ascii=False), now) for k, v in items.items()])

    def items(self, ns) -> dict:
        """Every {key: value} of a namespace."""
        return {k: _loads(v) for k, v in self._conn().execute("SELECT key, value FROM kv WHERE ns=?", (ns,))}

    def delete(self, ns, key) -> None:
        self._conn().execute("DELETE FROM kv WHERE ns=? AND key=?", (ns, str(key)))

    def count(self, ns: str | None = None) -> int:
        if ns is None:
            return self._conn().execute("SELECT COUNT(*) FROM kv").fetchone()[0]
        return self._conn().execute("SELECT COUNT(*) FROM kv WHERE ns=?", (ns,)).fetchone()[0]

    def clear(self, ns: str) -> int:
        cur = self._conn().execute("DELETE FROM kv WHERE ns=?", (ns,))
        return cur.rowcount


class EmbedCache(_SqliteFile):
    """emb(key, vec): image embeddings keyed by photo fingerprint, text ones by "txt:<name>"."""

    _SCHEMA = """CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB);
                 CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);"""

    def __init__(self, cache_dir: Path, model_id: str, dim: int | None = None):
        self.model_id = model_id
        super().__init__(Path(cache_dir) / f"emb_{slug(model_id, 60)}.sqlite")
        stored = self._stored_dim()
        if dim and stored and dim != stored:
            raise PbiError(f"特征缓存的维度与模型不符（{stored} ≠ {dim}）", code="MODEL_MISMATCH")
        self.dim: int | None = dim or stored

    def get_many(self, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(float32 [n, D] with zero rows for misses, found: bool [n])."""
        keys = [str(k) for k in keys]
        blobs: dict[str, bytes] = {}
        c = self._conn()
        uniq = list(dict.fromkeys(keys))
        for i in range(0, len(uniq), _CHUNK):
            chunk = uniq[i:i + _CHUNK]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(chunk))})"
            blobs.update(c.execute(q, chunk).fetchall())
        dim = self.dim
        if dim is None and blobs:
            dim = len(next(iter(blobs.values()))) // 2
        out = np.zeros((len(keys), dim or 0), dtype=np.float32)
        found = np.zeros(len(keys), dtype=bool)
        if not dim:
            return out, found
        for i, k in enumerate(keys):
            b = blobs.get(k)
            if b is not None and len(b) == 2 * dim:
                out[i] = np.frombuffer(b, dtype="<f2")
                found[i] = True
        return out, found

    def known(self, keys: list[str]) -> set[str]:
        """Which of these keys are stored, without reading the vectors."""
        c, uniq, out = self._conn(), list(dict.fromkeys(str(k) for k in keys)), set()
        for i in range(0, len(uniq), _CHUNK):
            chunk = uniq[i:i + _CHUNK]
            out.update(r[0] for r in c.execute(f"SELECT key FROM emb WHERE key IN ({','.join('?' * len(chunk))})", chunk))
        return out

    def put_many(self, keys: list[str], vecs: np.ndarray) -> None:
        vecs = np.asarray(vecs)
        if vecs.ndim == 1 and len(keys) == 1:
            vecs = vecs[None, :]
        if vecs.ndim != 2 or vecs.shape[0] != len(keys):
            raise ValueError(f"vecs shape {vecs.shape} does not match {len(keys)} keys")
        if not len(keys):
            return
        dim = int(vecs.shape[1])
        if self.dim is None:
            self.dim = self._stored_dim() or dim
            self._conn().execute("INSERT OR IGNORE INTO meta (k, v) VALUES ('dim', ?)", (str(self.dim),))
        if dim != self.dim:
            raise PbiError(f"特征维度与缓存不符（{dim} ≠ {self.dim}）", code="MODEL_MISMATCH")
        f16 = np.ascontiguousarray(vecs, dtype="<f2")
        self._write("INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)",
                    [(str(k), f16[i].tobytes()) for i, k in enumerate(keys)])

    def count(self, prefix: str = "") -> int:
        c = self._conn()
        if not prefix:
            return c.execute("SELECT COUNT(*) FROM emb").fetchone()[0]
        return c.execute("SELECT COUNT(*) FROM emb WHERE substr(key, 1, ?) = ?",
                         (len(prefix), prefix)).fetchone()[0]

    def delete_many(self, keys: list[str]) -> None:
        self._write("DELETE FROM emb WHERE key=?", [(str(k),) for k in keys])

    def _stored_dim(self) -> int | None:
        row = self._conn().execute("SELECT v FROM meta WHERE k='dim'").fetchone()
        return int(row[0]) if row else None


def _loads(text):
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        log.warning("corrupt cache value ignored")
        return None
