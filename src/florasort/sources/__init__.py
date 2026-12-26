"""Remote identification sources: Pl@ntNet (plantnet.py), Baidu (baidu.py) and BotAI Bot.CLIP / TaxonClean (botai.py).

These clients take (secrets, kv, quota, session_factory), cache every answer in cache.sqlite
(namespaces "plantnet", "baidu", "botclip", "taxonclean") and raise errors.PbiError subclasses with Chinese
messages; key values never appear in messages or details.
"""
from __future__ import annotations

from .. import logs


def redact(text, *keys: str) -> str:
    """Mask the given key values plus everything logs.redact knows (saved keys, api-key=...)."""
    out = str(text)
    for k in keys:
        if k and len(k) >= 4:
            out = out.replace(k, logs.MASK)
    return logs.redact(out)


__all__ = ["redact"]
