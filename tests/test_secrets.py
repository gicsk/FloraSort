import json
import logging
import sys

import pytest

from florasort import logs
from florasort.errors import BadInput
from florasort.secrets import KNOWN, SecretStore, dpapi_protect, dpapi_unprotect

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")

FAKE_PN = "2b10FAKEplantnetKEY0000c024"
FAKE_BOT = "botFAKEkey-1234567890abcd"


@windows_only
def test_dpapi_round_trip():
    data = "密钥 ✓ test".encode("utf-8")
    blob = dpapi_protect(data)
    assert blob != data and data not in blob
    assert dpapi_unprotect(blob) == data


@windows_only
def test_dpapi_wrong_entropy_fails():
    blob = dpapi_protect(b"x" * 10)
    with pytest.raises(Exception):
        dpapi_unprotect(blob, entropy=b"other")


@windows_only
def test_set_get_delete_status(tmp_path):
    path = tmp_path / "secrets.json"
    s = SecretStore(path)
    assert s.get("plantnet_api_key") == ""
    assert s.status() == {n: {"set": False, "last4": "", "source": ""} for n in KNOWN}
    s.set("plantnet_api_key", "  " + FAKE_PN + "\n".strip())
    s.set("botai_api_key", FAKE_BOT)
    assert s.get("plantnet_api_key") == FAKE_PN
    raw = path.read_text(encoding="utf-8")
    assert FAKE_PN not in raw and FAKE_BOT not in raw
    assert set(json.loads(raw)) == {"plantnet_api_key", "botai_api_key"}
    st = s.status()
    assert st["plantnet_api_key"] == {"set": True, "last4": "c024", "source": "dpapi"}
    # a fresh store (new process) decrypts the file
    s2 = SecretStore(path)
    assert s2.get("botai_api_key") == FAKE_BOT
    assert sorted(s2.values()) == sorted([FAKE_PN, FAKE_BOT])
    s2.delete("plantnet_api_key")
    assert s2.get("plantnet_api_key") == ""
    assert SecretStore(path).get("plantnet_api_key") == ""
    assert SecretStore(path).get("botai_api_key") == FAKE_BOT
    s2.set("botai_api_key", "")   # empty value deletes
    assert SecretStore(path).status()["botai_api_key"]["set"] is False


def test_env_overrides_file(tmp_path, monkeypatch):
    s = SecretStore(tmp_path / "secrets.json")
    if sys.platform == "win32":
        s.set("plantnet_api_key", FAKE_PN)
    monkeypatch.setenv("PLANTNET_API_KEY", "envFAKEkey99999999")
    assert s.get("plantnet_api_key") == "envFAKEkey99999999"
    st = s.status()["plantnet_api_key"]
    assert st == {"set": True, "last4": "9999", "source": "env"}
    assert "envFAKEkey99999999" in s.values()
    monkeypatch.delenv("PLANTNET_API_KEY")
    assert s.get("plantnet_api_key") == (FAKE_PN if sys.platform == "win32" else "")


def test_unknown_name_rejected(tmp_path):
    s = SecretStore(tmp_path / "secrets.json")
    with pytest.raises(BadInput):
        s.get("aws_key")
    with pytest.raises(BadInput):
        s.set("aws_key", "x")


@windows_only
def test_undecryptable_file_gives_empty(tmp_path, caplog):
    path = tmp_path / "secrets.json"
    path.write_text(json.dumps({"plantnet_api_key": "bm90IGEgYmxvYg=="}), encoding="utf-8")
    assert SecretStore(path).get("plantnet_api_key") == ""


def test_redact_patterns():
    logs.set_secret_source(lambda: [FAKE_PN])
    try:
        text = (f"GET https://my-api.plantnet.org/v2/identify/all?api-key={FAKE_PN}&lang=zh "
                f"key {FAKE_PN} BotAI-API-Key: abc123secret "
                "url?api-key=otherKEY123&x=1 {'BotAI-API-Key': 'zzz999'} /auth?t=tok123")
        red = logs.redact(text)
        assert FAKE_PN not in red
        assert "otherKEY123" not in red and "abc123secret" not in red and "zzz999" not in red
        assert "tok123" not in red
        assert "api-key=***" in red and "&lang=zh" in red and "&x=1" in red
    finally:
        logs.set_secret_source(None)


def test_redact_filter_masks_args_and_tracebacks():
    logs.set_secret_source(lambda: [FAKE_BOT])
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    h = Capture()
    h.setFormatter(logging.Formatter("%(message)s"))
    h.addFilter(logs.RedactFilter())
    lg = logging.getLogger("pbi.test.redact")
    lg.addHandler(h)
    lg.propagate = False
    try:
        lg.warning("calling with %s", FAKE_BOT)
        try:
            raise ValueError(f"bad url https://x/?api-key={FAKE_BOT}")
        except ValueError:
            lg.exception("failed")
    finally:
        lg.removeHandler(h)
        logs.set_secret_source(None)
    joined = "\n".join(records)
    assert FAKE_BOT not in joined
    assert "calling with ***" in joined
    assert "ValueError" in joined


def test_setup_writes_redacted_app_log(tmp_path, monkeypatch):
    import threading
    from florasort.paths import Paths
    # keep pytest's own hooks: setup() replaces these process-wide
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(logs, "_crash_file", object())   # don't re-point faulthandler
    monkeypatch.setattr(logging.getLogger(), "level", logging.getLogger().level)
    paths = Paths.from_root(tmp_path)
    store = SecretStore(paths.secrets_file)

    class FakeSecrets:
        def values(self):
            return [FAKE_PN]

    logs.setup(paths, FakeSecrets())
    try:
        logging.getLogger("florasort.test").warning("key=%s", FAKE_PN)
    finally:
        logs.shutdown()
        logs.set_secret_source(None)
    text = (paths.logs / "app.log").read_text(encoding="utf-8")
    assert "key=***" in text and FAKE_PN not in text
    assert store.get("plantnet_api_key") == ""
