"""Check a built dist folder before it is zipped and shared.

    .venv-build\\Scripts\\python tools\\check_dist.py dist\\FloraSort

Fails (exit 1) when the folder contains settings or key files, a developer API key in clear
text, any torch binaries, is missing a required file, is larger than the size limit, or is older
than the source (a feature added after the last build is not in the exe: run build\\build.ps1).
Developer keys are taken from the environment (PLANTNET_API_KEY, BAIDU_SECRET_KEY, ...) and, if present, read-only from
the old plant-id config.json (only compared, never copied or printed).
"""
import json
import os
import sys
from pathlib import Path

LIMIT_MB = 320
REQUIRED = ["FloraSort.exe", "florasort-cli.exe", "_internal/pbi_worker/run_worker.py", "_internal/data/wcvp.sqlite",
            "_internal/florasort/ui/review.html", "_internal/florasort/resources/models.json",
            "_internal/florasort/resources/runtime_manifest.json", "_internal/florasort/resources/sample.jpg"]
REQUIRED_ANYWHERE = ["WebView2Loader.dll", "Python.Runtime.dll", "_tkinter.pyd"]
FORBIDDEN_NAMES = ("config.json", "secrets.json", "quota.json")
FORBIDDEN_PREFIX = ("torch", "c10", "cudnn", "cublas")
OLD_CONFIG = Path(os.environ.get("PBI_LEGACY_DIR") or "plant-id") / "config.json"
TEXT_EXT = {".py", ".json", ".txt", ".md", ".html", ".js", ".css", ".csv", ".cfg", ".ini", ".toml", ".pth"}


def developer_keys() -> list[str]:
    keys = [v for k, v in os.environ.items() if k.upper().endswith(("_API_KEY", "_SECRET_KEY"))]
    if OLD_CONFIG.exists():
        try:
            cfg = json.loads(OLD_CONFIG.read_text(encoding="utf-8"))
            keys += [str(v) for k, v in cfg.items() if k.endswith(("api_key", "secret_key"))]
        except (OSError, ValueError):
            pass
    return [k for k in keys if len(k) >= 12]


def newer_sources(root: Path) -> list[str]:
    """Source files changed after the exe was built."""
    exe, src = root / "FloraSort.exe", Path(__file__).resolve().parents[1] / "src"
    if not exe.is_file() or not src.is_dir():
        return []
    built = exe.stat().st_mtime
    return sorted(str(p.relative_to(src)) for p in src.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.stat().st_mtime > built)


def main(dist: str) -> int:
    root = Path(dist)
    problems, total = [], 0
    keys = [k.encode() for k in developer_keys()]
    found_anywhere = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        total += path.stat().st_size
        name = path.name.lower()
        found_anywhere.update(n for n in REQUIRED_ANYWHERE if n.lower() == name)
        if name in FORBIDDEN_NAMES or name.startswith("secrets"):
            problems.append(f"settings/key file shipped: {path.relative_to(root)}")
        if name.endswith((".dll", ".pyd")) and name.startswith(FORBIDDEN_PREFIX):
            problems.append(f"torch binary shipped: {path.relative_to(root)}")
        if keys and (path.suffix.lower() in TEXT_EXT or path.stat().st_size < 50_000_000):
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if any(k in data for k in keys):
                problems.append(f"developer API key found in: {path.relative_to(root)}")
    for rel in REQUIRED:
        if not (root / rel).is_file():
            problems.append(f"missing: {rel}")
    for n in REQUIRED_ANYWHERE:
        if n not in found_anywhere:
            problems.append(f"missing anywhere: {n}")
    stale = newer_sources(root)
    if stale:
        problems.append(f"older than the source, rebuild: {len(stale)} file(s) changed since, e.g. {', '.join(stale[:4])}")
    mb = total / 1e6
    if mb > LIMIT_MB:
        problems.append(f"too large: {mb:.0f} MB > {LIMIT_MB} MB")
    print(f"{root}: {mb:.0f} MB, {len(keys)} developer key(s) checked")
    for p in problems:
        print("  PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "dist/FloraSort"))
