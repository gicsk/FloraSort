"""Helpers for the batch / mover / export / pipeline tests (owner C2).

FakeResolver and FakeChecklists stand in for names.NameResolver and checklists.ChecklistStore so
these tests never touch GBIF / iNaturalist / WCVP; `photo_folder` writes small tagged JPEGs (see
tests/fakes.py: a ``@Genus_epithet`` tag makes every fake source answer that species).
"""
from __future__ import annotations

import threading
from pathlib import Path

from fakes import SPECIES, make_jpeg

# synonym -> accepted name (the two pairs used throughout the SPEC)
SYNONYMS = {"Schefflera heptaphylla": "Heptapleurum heptaphyllum", "Callerya reticulata": "Wisteriopsis reticulata"}
_FAMILY = {s[0]: s[1] for s in SPECIES}
_FAMILY_CN = {s[1]: s[3] for s in SPECIES}

# four plants of the default test folder: (tag species, colour)
PLANTS = [("Ficus hirta", (70, 150, 60)), ("Cymbidium ensifolium", (200, 60, 60)),
          ("Lantana camara", (60, 60, 200)), ("Bidens pilosa", (220, 200, 40))]


class FakeResolver:
    """NameResolver look-alike: synonyms from SYNONYMS, families from fakes.SPECIES, no network.
    remote: {sci: (cn, source)} answered by remote_cn."""

    def __init__(self, remote: dict | None = None):
        self.remote = dict(remote or {})
        self.remote_calls: list[list[str]] = []
        self._lock = threading.Lock()

    def prefetch(self, names, **_kw) -> None:
        pass

    def accepted(self, name: str) -> dict:
        name = (name or "").strip()
        acc = SYNONYMS.get(name, name)
        fam = _FAMILY.get(name) or _FAMILY.get(acc, "")
        return {"name": acc, "family": fam, "genus": acc.split()[0] if acc else "", "source": "WCVP" if fam else ""}

    def genus_family(self, genus: str) -> str:
        return next((fam for sp, fam in _FAMILY.items() if sp.split()[0] == genus), "")

    def same_species_keys(self, name: str) -> set[str]:
        return {"k:" + self.accepted(name)["name"]}

    def canonical_key(self, name: str) -> str:
        return "k:" + self.accepted(name)["name"]

    def genus_keys(self, name: str) -> set[str]:
        return {"n:" + (name.split()[0] if name else "")}

    def chinese_family(self, family: str) -> str:
        return _FAMILY_CN.get(family, "")

    def remote_cn(self, names, budget, *, allow_taxonclean=True, job=None) -> dict:
        with self._lock:
            self.remote_calls.append(list(names))
        return {n: self.remote[n] for n in names if n in self.remote}


class FakeChecklists:
    """ChecklistStore look-alike: {cid: (name, [sci...], {sci: cn})}."""

    def __init__(self, lists: dict | None = None):
        self.lists = dict(lists or {})

    def load(self, cid):
        from florasort.errors import NotFound
        if cid not in self.lists:
            raise NotFound("找不到这个名录")
        _name, names, cn = self.lists[cid]
        return sorted(set(names)), dict(cn)

    def get(self, cid) -> dict:
        name, names, _cn = self.lists[cid]
        return {"id": cid, "name": name, "species": len(names)}

    def list(self) -> list[dict]:
        return [self.get(cid) for cid in self.lists]


def photo_folder(root: Path, plants=PLANTS, *, per_plant: int = 3, start_minute: int = 0, start_index: int = 1,
                 gps: tuple[float, float] | None = (22.31, 111.6), name: str = "2021-8-30") -> Path:
    """<root>/<name>/IMG_####@Genus_epithet.jpg: per_plant photos 10 s apart for each plant, plants
    5 minutes apart (all on 2021-08-30, starting at 10:<start_minute>)."""
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    n = start_index
    for k, (sci, color) in enumerate(plants):
        for j in range(per_plant):
            minute = start_minute + 5 * k
            taken = f"2021:08:30 {10 + minute // 60:02d}:{minute % 60:02d}:{10 * j:02d}"
            tag = sci.replace(" ", "_")
            make_jpeg(folder / f"IMG_{n:04d}@{tag}.jpg", color, taken=taken, gps=gps, noise_seed=n)
            n += 1
    return folder


def make_ctx(home: Path, **overrides):
    """Headless context on `home` with fake sources, engine, resolver and (optionally) checklists."""
    from fakes import FakeBaidu, FakeBotAI, FakeEngine, FakeLatin, FakePlantNet

    from florasort.app import build_context
    defaults = {"plantnet": FakePlantNet(), "baidu": FakeBaidu(configured=False), "latin": FakeLatin(), "botai": FakeBotAI(), "names": FakeResolver(),
                "engine": FakeEngine(cache_dir=Path(home) / "cache")}
    defaults.update(overrides)
    return build_context(home=str(home), mode="headless", **defaults)
