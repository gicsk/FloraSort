"""Generate src/florasort/resources/runtime_manifest.json (SPEC 8.5).

Pins the uv wheel (PyPI JSON API: file, path under the PyPI file hosts, size, sha256) and the
torch + torchvision wheels of each runtime variant (found on the PyTorch wheel mirrors with the
same helpers the installer uses; sha256 from download.pytorch.org's index pages, sizes by HEAD),
then HEAD-checks every mirror. Mirrors that do not serve the pinned files with the right size are
left out of the manifest unless --keep-unverified is given.

    .venv-build\\Scripts\\python tools\\update_runtime_manifest.py [--out PATH] [--keep-unverified]

Only index pages and HEAD requests are sent; nothing large is downloaded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from florasort.bioclip.runtime import DEFAULT_MANIFEST, parse_links, pick_torch_pair, pick_uv_wheel  # noqa: E402
from florasort.fsutil import now_iso, write_json  # noqa: E402

OUT = ROOT / "src" / "florasort" / "resources" / "runtime_manifest.json"
PYPI_JSON = "https://pypi.org/simple/uv/"
SHA_INDEX = "https://download.pytorch.org/whl/{variant}/{pkg}/"
TIMEOUT = 60


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "FloraSort-manifest"
    return s


def head_size(s: requests.Session, url: str) -> int | None:
    try:
        r = s.head(url, timeout=TIMEOUT, allow_redirects=True)
    except requests.RequestException as exc:
        print(f"  HEAD {url}: {type(exc).__name__}")
        return None
    cl = r.headers.get("Content-Length", "")
    if r.status_code != 200 or not cl.isdigit():
        print(f"  HEAD {url}: HTTP {r.status_code}")
        return None
    return int(cl)


def pin_uv(s: requests.Session, hosts: list[str]) -> tuple[dict, list[str]]:
    r = s.get(PYPI_JSON, headers={"Accept": "application/vnd.pypi.simple.v1+json"}, timeout=TIMEOUT)
    r.raise_for_status()
    files = [{"file": f["filename"], "url": f["url"], "sha256": (f.get("hashes") or {}).get("sha256"),
              "size": f.get("size"), "yanked": bool(f.get("yanked"))} for f in r.json()["files"]]
    best = pick_uv_wheel(files)
    if not best:
        raise SystemExit("no Windows uv wheel on PyPI")
    path = best["url"].split("/packages/", 1)[1]
    uv = {"file": best["file"], "path": "packages/" + path, "size": int(best["size"]), "sha256": best["sha256"]}
    ok_hosts = []
    for h in hosts:
        size = head_size(s, h.rstrip("/") + "/" + uv["path"])
        print(f"  uv on {h}: {'ok' if size == uv['size'] else 'FAILED'}")
        if size == uv["size"]:
            ok_hosts.append(h)
    return uv, ok_hosts


def pin_wheels(s: requests.Session, variant: str, mirrors: list[str]) -> tuple[list[dict], list[str]]:
    files: list[dict] = []
    for m in mirrors:
        base = m.rstrip("/") + "/"
        try:
            r = s.get(base, timeout=TIMEOUT)
        except requests.RequestException as exc:
            print(f"  {base}: {type(exc).__name__}")
            continue
        if r.status_code == 200:
            files = parse_links(r.text, base)
            if pick_torch_pair(files, variant):
                break
        print(f"  {base}: HTTP {r.status_code}, no {variant} torch listed")
    pair = pick_torch_pair(files, variant)
    if not pair:
        raise SystemExit(f"no {variant} torch/torchvision pair found on {mirrors}")
    hashes: dict[str, str] = {}
    for pkg in ("torch", "torchvision"):
        page = SHA_INDEX.format(variant=variant, pkg=pkg)
        r = s.get(page, timeout=TIMEOUT)
        r.raise_for_status()
        hashes.update({f["file"]: f["sha256"] for f in parse_links(r.text, page) if f["sha256"]})
    wheels = []
    for f in pair:
        sha = hashes.get(f["file"])
        if not sha:
            raise SystemExit(f"no sha256 for {f['file']} on download.pytorch.org")
        wheels.append({"file": f["file"], "size": None, "sha256": sha})
    ok_mirrors = []
    for m in mirrors:
        sizes = [head_size(s, m.rstrip("/") + "/" + quote(w["file"])) for w in wheels]
        for w, size in zip(wheels, sizes):
            if size and w["size"] is None:
                w["size"] = size
        good = all(size is not None and size == w["size"] for w, size in zip(wheels, sizes))
        print(f"  {variant} on {m}: {'ok' if good else 'FAILED'}")
        if good:
            ok_mirrors.append(m)
    if any(w["size"] is None for w in wheels):
        raise SystemExit(f"could not get the size of the {variant} wheels from any mirror")
    return wheels, ok_mirrors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--keep-unverified", action="store_true", help="keep mirrors whose HEAD check failed")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    man = json.loads(json.dumps(DEFAULT_MANIFEST))
    s = session()
    print("uv:")
    man["uv"], hosts = pin_uv(s, man["pypi_file_hosts"])
    if not args.keep_unverified:
        man["pypi_file_hosts"] = hosts or man["pypi_file_hosts"]
    for variant in ("cu128", "cpu"):
        print(f"{variant}:")
        mirrors = list(man["wheel_mirrors"][variant])
        man["wheels"][variant], ok = pin_wheels(s, variant, mirrors)
        if not args.keep_unverified:
            man["wheel_mirrors"][variant] = ok
    man["generated"] = now_iso()
    man["generator"] = "tools/update_runtime_manifest.py"
    write_json(args.out, man)
    print(f"wrote {args.out}")
    for v in ("cu128", "cpu"):
        print(f"  {v}: " + ", ".join(f"{w['file']} ({w['size'] / 2**20:.0f} MB)" for w in man["wheels"][v]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
