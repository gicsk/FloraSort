"""Entry point for `python -m florasort`, FloraSort.exe (window) and florasort-cli.exe (console).

Dispatch: a known subcommand goes to cli.main; florasort-cli.exe with no arguments prints the help;
everything else starts the GUI (run_gui handles --browser / --home / --debug).
"""
from __future__ import annotations

import logging
import os
import sys

# numpy's OpenBLAS reserves a buffer per CPU core as soon as it is imported (about 600 MB on 20
# cores). This process only multiplies small matrices; the BioCLIP worker has its own settings.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

if not __package__ and not getattr(sys, "frozen", False):
    # Run as a plain script (e.g. `python src/florasort/__main__.py`): the package directory is
    # then sys.path[0], where our `secrets.py` would shadow the stdlib module. Import the package
    # from its parent directory instead. (Frozen builds import from the PYZ; leave sys.path alone.)
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != os.path.normcase(_here)]
    sys.path.insert(0, os.path.dirname(_here))


def _ensure_streams() -> None:
    """The windowed exe has no console: give print() somewhere harmless to go."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from florasort import cli

    exe = os.path.basename(sys.executable).lower() if getattr(sys, "frozen", False) else ""
    if argv and (argv[0] in cli.COMMANDS or argv[0] in ("-h", "--help", "--version")):
        _ensure_streams()
        return cli.main(argv)
    if exe == "florasort-cli.exe" and not argv:
        return cli.main(["--help"])
    from florasort import app

    code = app.run_gui(argv)
    if __name__ == "__main__":
        # Everything is saved and closed. Leave now: a normal exit waits for every pool thread, so one
        # slow web request would keep a hidden process alive and block the next start.
        logging.shutdown()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
