"""Entry point of the BioCLIP worker process.

    <python.exe> -s -u -X utf8 run_worker.py [--log worker.log]

Speaks the JSON-lines protocol of protocol.py on stdin/stdout. Exits on ``shutdown`` or
stdin EOF. Never imports ``florasort``; torch/open_clip are only needed by engine.py, and
if they are missing every op except ping/shutdown answers with a clear INTERNAL error.
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import types
from pathlib import Path


def _bootstrap_package() -> None:
    """Make ``pbi_worker`` importable from this script's own directory.

    The package is registered explicitly instead of putting its parent on sys.path, because in
    the frozen app the parent is PyInstaller's ``_internal`` dir (full of partial numpy/PIL dirs).
    The script dir itself is removed from sys.path so its generic module names (engine, protocol,
    templates) cannot shadow third-party top-level modules.
    """
    here = Path(__file__).resolve().parent

    def same(p: str) -> bool:
        try:
            return Path(p or ".").resolve() == here
        except OSError:
            return False

    sys.path[:] = [p for p in sys.path if not same(p)]
    if "pbi_worker" in sys.modules:
        return
    init = here / "__init__.py"
    if init.is_file():
        spec = importlib.util.spec_from_file_location("pbi_worker", init, submodule_search_locations=[str(here)])
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules["pbi_worker"] = module
        spec.loader.exec_module(module)
    else:  # e.g. a bundle that dropped __init__.py: a bare package object is enough
        module = types.ModuleType("pbi_worker")
        module.__path__ = [str(here)]
        sys.modules["pbi_worker"] = module


class _MissingDeps:
    """Fallback handler when torch/open_clip cannot be imported."""

    def __init__(self, error: BaseException):
        self.error = f"{type(error).__name__}: {error}"

    def op_ping(self, args, progress):
        return {}

    def __getattr__(self, name: str):
        if not name.startswith("op_"):
            raise AttributeError(name)
        from pbi_worker.protocol import WorkerFailure

        def fail(args, progress):
            raise WorkerFailure("INTERNAL", f"BioCLIP 运行环境缺少依赖（torch / open_clip）：{self.error}")

        return fail


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FloraSort BioCLIP worker")
    ap.add_argument("--log", help="append log messages to this file")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--version", action="store_true")
    args = ap.parse_args(argv)

    _bootstrap_package()
    from pbi_worker import protocol

    if args.version:
        print(protocol.worker_version())
        return 0

    out = protocol.protect_stdout()
    protocol.setup_logging(args.log, logging.DEBUG if args.debug else logging.INFO)
    log = logging.getLogger("pbi_worker")
    log.info("worker %s starting (python %s, %s)", protocol.worker_version(), sys.version.split()[0],
             sys.executable)
    try:
        from pbi_worker.engine import BioclipWorker

        handler = BioclipWorker()
    except Exception as e:  # noqa: BLE001 - report through the protocol instead of dying silently
        log.exception("cannot initialise engine")
        handler = _MissingDeps(e)
    return protocol.Server(handler, sys.stdin.buffer, out).serve()


if __name__ == "__main__":
    sys.exit(main())
