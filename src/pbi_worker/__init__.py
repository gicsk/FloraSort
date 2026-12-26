"""FloraSort BioCLIP worker (runs in an external Python with torch + open_clip).

This package must never import ``florasort``; the main app talks to it over
JSON lines on stdin/stdout (see protocol.py). Only ``protocol`` is importable
without torch.
"""
