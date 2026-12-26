"""LLM review (实验性): a multimodal LLM looks at a group's photos together with the pipeline's top
candidates and names the species. It runs after the other sources (pipeline stage "llm").

Same prompt and answer format whichever way the model is reached (llm_vendors.VENDORS):
  cli     Antigravity (`agy -p`), Codex (`codex exec`), Claude Code (`claude -p`): the user's own
          subscription, no per-call charge. The photos are written to a fresh temporary folder that
          is the CLI's working directory; the prompt tells it not to search the web or run commands
          (otherwise it researches for minutes and times out).
  gemini  the Gemini API (generateContent), billed per token.
  openai  any OpenAI-compatible chat/completions service: OpenAI, Claude, DeepSeek, Qwen, Kimi, GLM,
          OpenRouter, relays, a local Ollama / LM Studio.

Photos are re-encoded (at most MAX_SIDE px, no EXIF / GPS), at most `llm.photos_per_group` of them
(first, middle, last). Answers are cached in cache.sqlite namespace "llm" by (photos, provider,
model, prompt version, region, candidate names, effort), so re-running a batch asks nothing again.

What its choice is used for follows from blind tests with Gemini through agy (2026-12, 57 中 / 低 groups
with Pl@ntNet and 68 without, true species known):
  低   its choice replaces the first candidate: in every run it corrected some groups (2-4 of 14-16)
       and spoiled none.
  中   not reordered: over both sets it spoiled more than it corrected (Helium low 7 against 3,
       Hydrogen medium 9 against 3). But it tells which groups need a look: the fused first candidate
       was right in about 80 % of the groups where it agreed, in about 30 % where it did not.
  高   not reordered either (earlier test, 158 groups: 5 corrected, 18 spoiled), only flagged.
Hydrogen, Helium and Neon at low, medium and high effort were within 4 of 57 groups of each other, which
is noise; hence the cheapest, Helium low, is the default.
This holds for Gemini only. DeepSeek V4.1 Flash (1214, through a relay) got 22 of the 57 right where the
pipeline alone had 28 and Helium low 31; in the 低 groups it gained nothing, with thinking on or off. Without the
candidate list it named 4 of 22 groups, Hydrogen 9.
Its own confidence says little; it is shown, not used.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urlsplit

import requests

from ..errors import Cancelled, NoKey, PbiError, QuotaExhausted, Upstream
from ..grouping import pick_photos
from ..imaging import jpeg_bytes
from ..llm_vendors import BY_KEY, EFFORTS, PRICES, VENDORS, Vendor, clean_base_url, clean_model, is_local_host
from ..net import release
from ..paths import resource
from . import redact

log = logging.getLogger(__name__)

NS = "llm"
PROMPT_VERSION = 1
MAX_SIDE = 1280
MAX_CANDIDATES = 5
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# also a command line argument of the CLIs: no leading "-", no quotes, no cmd.exe metacharacters
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:@+]{0,99}$")
_JSON_RE = re.compile(r"\{.*\}", re.S)
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_NETWORK_HINTS = ("eof", "connection", "timed out", "timeout", "reset", "unreachable", "tls", "ssl",
                  "eligibility check failed", "dial tcp", "no such host")
# used up for good (until the user tops up or the day / week is over): waiting a minute does not help
_SPENT_HINTS = ("spending cap", "perday", "per-day", "per day", "insufficient_quota", "insufficient balance",
                "insufficient credits", "credit balance is too low", "余额", "欠费", "已用完", "额度不足")
_LIMIT_403 = re.compile(r"limit\b.{0,80}\b(?:reached|exceeded)", re.S)        # relays say "used up" with a 403
_QUOTA_HINTS = _SPENT_HINTS + ("quota", "rate limit", "limit reached", "resource_exhausted", "usage limit",
                               "hit your limit", "额度")
_AUTH_HINTS = ("login", "log in", "sign in", "unauthenticated", "unauthorized", "not logged", "credentials", "permission")
_MODEL_HINTS = ("model not found", "unknown model", "invalid model", "no such model", "is not found for api",
                "not recognized as a known model", "model_not_found", "model does not exist", "model not exist",
                "model is not supported", "issue with the selected model")
_REGION_HINTS = ("location is not supported", "unsupported_country", "territory not supported",
                 "not available in your region", "not available in your country")
# what a text-only model answers to a picture
_NO_VISION = re.compile(r"unknown variant .{0,3}image|image_url|(?:not|n't) support (?:the )?(?:image|vision|multimodal)|"
                        r"images? (?:input )?(?:is|are) not supported|not a (?:vision|multimodal)", re.I)
_EFFORT_HINT = re.compile(r"reasoning|effort|thinking", re.I)
# "Please retry in 21.5s" / "try again in 850ms" / "retryDelay": "21s" of a per-minute limit
_RETRY_IN = re.compile(r'(?:retry|try again) in ([\d.]+)\s*(ms|s)|"retryDelay"\s*:\s*"([\d.]+)s"', re.I)
MAX_RATE_WAIT = 90
_AGY_MODELS = ("gemini", "claude", "gpt")
# where the installers put the CLIs, for an app started before PATH was updated
_CLI_PLACES = {"agy": (("LOCALAPPDATA", r"agy\bin\agy.exe"),),
               "codex": (("APPDATA", r"npm\codex.cmd"),),
               "claude": (("USERPROFILE", r".local\bin\claude.exe"), ("APPDATA", r"npm\claude.cmd"))}
_LOGIN_CHECK = {"codex": ["login", "status"], "claude": ["auth", "status"]}
# the picture is resources/sample.jpg, a drawn dark green leaf on a light green ground
_TRIAL = ('看{what}：画的是什么？背景是什么颜色？{rule}只输出一行 JSON，不要别的文字：'
          '{{"object": "画的是什么", "color": "背景颜色"}}')
_TRIAL_SEEN = re.compile(r"叶|葉|leaf|leaves", re.I)
_CLI_RULE = "不要搜索网络，不要运行命令、写文件或裁剪图片。"


# "无法鉴定" / "Unknown" / "Not a plant": an answer too (a photo of a dog has no species), not a failure
_NO_SPECIES = re.compile(r"无法|不能|未知|不确定|非植物|不是植物|没有植物|无植物|"
                         r"^(?:unknown|none|null|n/?a|unidentif\w*|undetermined|indeterminate|not|no|cannot)\b", re.I)


def build_prompt(n_photos: int, candidates: list[dict], region: str = "", *, files: list[str] | None = None) -> str:
    """The prompt of the blind tests. `files` (CLI): the photo file names in the working folder."""
    where = f"拍摄地：{region}" if region else "拍摄地未注明"
    photos = f"当前文件夹里的照片 {'、'.join(files)}" if files else f"下面这 {n_photos} 张照片"
    text = (f"你是熟悉植物分类的专家。{photos}拍的是同一株植物（野外或园林，{where}）。"
            "请仔细查看每一张照片，鉴定到种。")
    if candidates:
        lines = "\n".join(f"{i}. {c['sci']} {c.get('cn') or ''}".rstrip() for i, c in enumerate(candidates, 1))
        text += ("\n自动识别（Pl@ntNet、BioCLIP 等）给出的候选如下，按可信度从高到低，可能都不对：\n" + lines +
                 "\n请独立判断：如果某个候选正确就选它；如果都不对，给出你认为正确的种。")
    if files:
        text += "\n不要搜索网络，不要运行命令、写文件或裁剪图片：只查看这几张照片，然后直接给出答案。"
    return text + ('\n只输出一行 JSON，不要别的文字：{"species": "学名（种，不带命名人）", "cn": "中文名", '
                   '"confidence": 0到1之间的数, "reason": "一句话依据"}')


def _find_json(text: str) -> dict | None:
    """The JSON object in a reply. Some models wrap it in prose or print their reasoning first."""
    text = _THINK_RE.sub("", text or "")
    m = _JSON_RE.search(text)
    tries = [m.group(0)] if m else []
    tries += reversed(re.findall(r"\{[^{}]*\}", text))
    for t in tries:
        try:
            data = json.loads(t)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def parse_answer(text: str) -> dict | None:
    """{"species", "cn", "confidence", "reason"} from the model's reply, or None. species is "" when
    the model says that it cannot name one (no plant in the photos, too blurred)."""
    data = _find_json(text)
    if data is None:
        return None
    sp = " ".join(str(data.get("species") or "").split())
    reason = " ".join(str(data.get("reason") or "").split())[:300]
    if _NO_SPECIES.search(sp) or (not sp and reason):
        return {"species": "", "cn": "", "confidence": None, "reason": reason}
    if not re.match(r"^[A-Z][a-z\-]+(?: [×x]?\s?[a-z][a-z\-]+)?", sp):
        return None
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence"))))
    except (TypeError, ValueError):
        conf = None
    return {"species": sp[:120], "cn": " ".join(str(data.get("cn") or "").split())[:40], "confidence": conf,
            "reason": reason}


def find_cli(vendor_id: str) -> str | None:
    """The CLI's executable: on PATH, else where its installer puts it."""
    if vendor_id not in _CLI_PLACES:
        return None
    hit = shutil.which(vendor_id)
    if hit:
        return hit
    for var, rel in _CLI_PLACES[vendor_id]:
        base = os.environ.get(var)
        if base and (Path(base) / rel).is_file():
            return str(Path(base) / rel)
    return None


def _has(low: str, hints: tuple[str, ...]) -> bool:
    return any(h in low for h in hints)


def _classify(text: str, *, default: str = "UPSTREAM") -> str:
    """Error code for what a CLI printed or a service said without a telling HTTP status."""
    low = (text or "").lower()
    for code, hints in (("LLM_REGION", _REGION_HINTS), ("LLM_MODEL", _MODEL_HINTS), ("LLM_QUOTA", _QUOTA_HINTS),
                        ("LLM_AUTH", _AUTH_HINTS), ("NETWORK", _NETWORK_HINTS)):
        if _has(low, hints):
            return code
    return default


def _body_text(r) -> str:
    """The answer as text, with Chinese that was sent as \\uXXXX made readable (for the hints and the user)."""
    text = r.text or ""
    if "\\u" in text:
        try:
            return json.dumps(r.json(), ensure_ascii=False)
        except ValueError:
            pass
    return text


def _http_code(status: int, low: str) -> str:
    """Error code for a rejected API call (`low`: the answer's text in lower case)."""
    if _has(low, _REGION_HINTS):
        return "LLM_REGION"
    if status == 402 or _has(low, _SPENT_HINTS) or (status == 403 and _LIMIT_403.search(low)):
        return "LLM_QUOTA"
    if status in (401, 403) or "api key" in low or "api_key" in low:
        return "LLM_AUTH"
    if status == 404 or _has(low, _MODEL_HINTS):
        return "LLM_MODEL"
    return "LLM_VISION" if _NO_VISION.search(low) else "UPSTREAM"


def _retry_after(headers, text: str) -> float | None:
    """Seconds the service asks to wait after a 429, None when it does not say."""
    m = _RETRY_IN.search(text)
    if m:
        return float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1) if m.group(1) else float(m.group(3))
    try:
        return max(0.0, float(headers.get("retry-after")))
    except (TypeError, ValueError):
        return None


def _kill_tree(p: subprocess.Popen) -> None:
    """End a CLI process and whatever it started."""
    if p.poll() is not None:
        return
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=10, creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        p.kill()
    except OSError:
        pass


class LlmClient:
    """`run` / `sleep` are injectable for tests (subprocess.run / time.sleep). cancel() ends every
    call in progress: running CLI processes are killed, waits stop, nothing is retried."""

    def __init__(self, secrets, kv, config, session_factory: Callable[[], requests.Session], *,
                 run=None, sleep=None, tmp_root: Path | None = None):
        self.secrets, self.kv, self.config = secrets, kv, config
        self._session_factory = session_factory
        self._run, self._sleep = run or self._run_process, sleep
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()
        self._no_effort: set[tuple[str, str]] = set()   # (url, model) that rejected the effort setting
        self._stop = threading.Event()         # replaced by cancel(), so later calls are not affected
        self._mine = threading.local()         # .stop: the event of the review() running in this thread
        self.tmp_root = Path(tmp_root) if tmp_root else None
        if self.tmp_root and self.tmp_root.is_dir():     # photos left behind by a crash or a forced end
            for d in self.tmp_root.glob("pbi-llm-*"):
                shutil.rmtree(d, ignore_errors=True)

    # -- settings ----------------------------------------------------------------------------------
    def _cfg(self, key, default):
        try:
            v = self.config.get(key, default) if self.config is not None else default
        except Exception:
            return default
        return default if v is None else v

    @property
    def vendor(self) -> Vendor:
        return VENDORS.get(str(self._cfg("llm.provider", "agy"))) or VENDORS["agy"]

    @property
    def provider(self) -> str:
        return self.vendor.id

    @property
    def model(self) -> str:
        """The model asked for; "" = the CLI's own default, or nothing chosen yet (custom)."""
        m = clean_model(str(self._cfg("llm.model", "") or ""))
        return m if m and _MODEL_RE.match(m) else self.vendor.default_model

    @property
    def effort(self) -> str:
        e = str(self._cfg("llm.effort", "low"))
        return e if e in EFFORTS else "low"

    @property
    def base_url(self) -> str:
        return self._base_of(self.vendor)

    def _base_of(self, v: Vendor) -> str:
        """The vendor's address; the one in the settings belongs to the selected vendor only, so a
        key never goes to another vendor's server."""
        own = ""
        if v.kind == "openai" and v.id == self.provider:
            try:
                own = clean_base_url(str(self._cfg("llm.base_url", "") or ""))
            except ValueError:
                own = ""
        return own or v.base_url

    @property
    def region(self) -> str:
        return " ".join(str(self._cfg("llm.region", "") or "").split())[:60]

    @property
    def timeout(self) -> int:
        return int(self._cfg("llm.timeout_s", 300) or 300)

    @property
    def photos_per_group(self) -> int:
        return max(1, int(self._cfg("llm.photos_per_group", 3) or 3))

    @property
    def workers(self) -> int:
        return max(1, int(self._cfg("llm.workers", 2) or 2))

    def describe(self) -> str:
        return f"{self.vendor.short} · {self.model or '默认模型'}"

    def state(self) -> tuple[bool, str]:
        """(usable now, Chinese reason when not)."""
        v = self.vendor
        if v.kind == "cli":
            return (True, "") if find_cli(v.id) else (False, f"没有找到 {v.short}（{v.id}）")
        if v.kind == "openai" and not self.base_url:
            return False, f"{v.short}还没有填接口地址"
        if not self.model:
            return False, f"{v.short}还没有填模型名"
        if v.id != "custom" and not self.secrets.get(v.key_name):
            return False, f"还没有设置 {v.short} key"
        return True, ""

    def configured(self) -> bool:
        return self.state()[0]

    def status(self) -> dict:
        v = self.vendor
        ok, reason = self.state()
        return {"provider": v.id, "kind": v.kind, "label": v.short, "model": self.model, "available": ok,
                "reason": reason, "mode": str(self._cfg("llm.mode", "off"))}

    def providers(self) -> list[dict]:
        """The settings page's list. Keys are reported as set / not set by /api/secrets."""
        return [{"id": v.id, "kind": v.kind, "label": v.label, "short": v.short, "models": [m for m in v.models if m],
                 "default_model": v.default_model, "key_name": v.key_name, "key_url": v.key_url,
                 "base_url": v.base_url, "effort": v.effort, "note": v.note,
                 "installed": bool(find_cli(v.id)) if v.kind == "cli" else None} for v in VENDORS.values()]

    def _error(self, code: str, detail: str, key: str = "", vendor: Vendor | None = None) -> PbiError:
        v = vendor or self.vendor
        detail, where = redact(detail, key)[:500], "（在“设置 → LLM 复核”点“保存并测试”看可用的模型）"
        if code == "LLM_QUOTA":
            return QuotaExhausted(f"{v.short} 额度用完或被限流（订阅配额、余额或消费上限），剩下的组已标记待补跑", code=code, detail=detail)
        if code == "LLM_VISION":
            return Upstream(f"模型 {self.model} 可能不能看图，请换一个能看图的模型", code="LLM_MODEL", detail=detail)
        text = {"LLM_AUTH": f"{v.short} 还没有登录或登录已过期（先在终端里登录）" if v.kind == "cli" else f"{v.short} 的 key 无效或没有权限",
                "NETWORK": f"连不上 {self._base_of(v)}（本机或局域网的服务开着吗？）" if self._is_local(v) else
                           f"无法连接 {v.short}（检查网络或代理）",
                "LLM_TIMEOUT": f"{v.short} 回答超时",
                "LLM_MODEL": f"{v.short} 没有模型 {self.model}" + ("，或者接口地址不对" if v.kind == "openai" else "") + where,
                "LLM_REGION": f"{v.short} 不支持当前网络出口所在的地区（换个代理节点再试）",
                }.get(code, f"{v.short} 没有给出可用的回答")
        return Upstream(text, code=code, detail=detail)

    def _is_local(self, v: Vendor) -> bool:
        return v.kind == "openai" and is_local_host(urlsplit(self._base_of(v)).hostname or "")

    # -- one group -----------------------------------------------------------------------------------
    def cache_key(self, fps: list[str], candidates: list[dict]) -> str:
        v = self.vendor
        src = [sorted(fps), v.id, self.model, PROMPT_VERSION, self.region, [c["sci"] for c in candidates]]
        if v.effort and self.effort != "medium":           # medium is what answers without it were made with
            src.append(self.effort)
        if self.base_url != v.base_url:
            src.append(self.base_url)
        return hashlib.sha1(json.dumps(src, ensure_ascii=False).encode("utf-8")).hexdigest()

    def cached(self, fps: list[str], candidates: list[dict]) -> dict | None:
        hit = self.kv.get(NS, self.cache_key(fps, candidates))
        return dict(hit, cached=True) if isinstance(hit, dict) and hit.get("species") else None

    def review(self, paths: list[str], fps: list[str], candidates: list[dict]) -> dict:
        """The LLM's answer for one group: {"species", "cn", "confidence", "reason", "provider",
        "model", "usage", "usd", "cached"}. Raises PbiError (codes NO_KEY, LLM_QUOTA, LLM_AUTH,
        LLM_MODEL, LLM_REGION, NETWORK, LLM_TIMEOUT, UPSTREAM)."""
        self._mine.stop = self._stop
        candidates = [{"sci": c["sci"], "cn": c.get("cn") or ""} for c in candidates[:MAX_CANDIDATES] if c.get("sci")]
        paths, fps = pick_photos(list(paths), list(fps), self.photos_per_group)
        if not paths:
            raise Upstream("这组没有可读的照片", code="UPSTREAM")
        hit = self.cached(fps, candidates)
        if hit:
            return hit
        images = [jpeg_bytes(p, MAX_SIDE, 88) for p in paths]
        region = self.region
        text, usage = self._ask(images, lambda files: build_prompt(len(images), candidates, region, files=files))
        ans = parse_answer(text)
        if not ans:
            raise self._error("UPSTREAM", f"无法解析：{text[:300]}")
        out = {**ans, "provider": self.provider, "model": self.model, "usage": usage, "usd": self.estimate_usd(usage)}
        try:
            self.kv.put(NS, self.cache_key(fps, candidates), out)
        except Exception:
            log.exception("cannot cache the LLM answer")
        return {**out, "cached": False}

    def _ask(self, images: list[bytes], make_prompt: Callable[[list[str] | None], str]) -> tuple[str, dict]:
        """(reply, token usage). make_prompt(file names in the working folder, None for an API)."""
        kind = self.vendor.kind
        if kind == "cli":
            return self._ask_cli(images, make_prompt)
        return (self._ask_gemini if kind == "gemini" else self._ask_openai)(images, make_prompt(None))

    def estimate_usd(self, usage: dict) -> float | None:
        """By list price; None for subscriptions, relays and models without a known price."""
        v = self.vendor
        price = PRICES.get(self.model.split("/")[-1])
        if v.kind == "cli" or self.base_url != v.base_url or not price or not usage:
            return None
        out_tokens = (usage.get("output_tokens") or 0) + (usage.get("thinking_tokens") or 0)
        return round(((usage.get("input_tokens") or 0) * price[0] + out_tokens * price[1]) / 1e6, 5)

    # -- stopping ------------------------------------------------------------------------------------
    def cancel(self) -> None:
        with self._lock:
            stop, self._stop = self._stop, threading.Event()
            stop.set()
            procs = list(self._procs)
        for p in procs:
            _kill_tree(p)

    def _my_stop(self) -> threading.Event:
        return getattr(self._mine, "stop", None) or self._stop

    def _pause(self, stop: threading.Event, seconds: float) -> None:
        if self._sleep is not None:
            self._sleep(seconds)
        else:
            stop.wait(seconds)
        if stop.is_set():
            raise Cancelled("LLM 复核已取消")

    def _run_process(self, cmd, *, timeout, input=None, **kw) -> subprocess.CompletedProcess:
        """subprocess.run whose process can be ended by cancel()."""
        kw.pop("capture_output", None)
        stop = self._my_stop()
        if stop.is_set():
            raise Cancelled("LLM 复核已取消")
        # without a prompt on stdin: the windowed exe has none to inherit, and a CLI must never wait for input
        kw["stdin"] = subprocess.DEVNULL if input is None else subprocess.PIPE
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw) as p:
            with self._lock:
                self._procs.add(p)
            if stop.is_set():                  # cancelled while it was starting
                _kill_tree(p)
            try:
                out, err = p.communicate(input, timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_tree(p)
                raise
            finally:
                with self._lock:
                    self._procs.discard(p)
        return subprocess.CompletedProcess(cmd, p.returncode, out, err)

    # -- command line tools ------------------------------------------------------------------------
    def _cli(self, args: list[str], cwd: str, timeout: int, prompt: str | None = None) -> subprocess.CompletedProcess:
        v = self.vendor
        exe = find_cli(v.id)
        if not exe:
            raise NoKey(f"没有找到 {v.short}（{v.id}）：安装并登录后再用，或在设置里换一种调用方式")
        return self._run([exe, *args], cwd=cwd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout, creationflags=CREATE_NO_WINDOW)

    def _ask_cli(self, images: list[bytes], make_prompt) -> tuple[str, dict]:
        if self.tmp_root:
            self.tmp_root.mkdir(parents=True, exist_ok=True)
        call = {"agy": self._call_agy, "codex": self._call_codex, "claude": self._call_claude}[self.vendor.id]
        stop, last = self._my_stop(), None
        for attempt in range(2):           # one retry: dropped connections are common
            d = tempfile.mkdtemp(prefix="pbi-llm-", dir=str(self.tmp_root) if self.tmp_root else None)
            try:
                files = []
                for i, data in enumerate(images, 1):
                    name = f"photo_{i}.jpg"
                    (Path(d) / name).write_bytes(data)
                    files.append(name)
                try:
                    text, usage, err, code = call(d, files, make_prompt(files))
                except subprocess.TimeoutExpired:
                    raise self._error("LLM_TIMEOUT", f"{self.vendor.id} 超过 {self.timeout} 秒没有结束") from None
                except OSError as exc:
                    raise self._error("UPSTREAM", f"无法运行 {self.vendor.id}：{exc}") from None
            finally:
                shutil.rmtree(d, ignore_errors=True)
            if stop.is_set():
                raise Cancelled("LLM 复核已取消")
            if text:
                return text, usage
            code = code or _classify(err)
            last = self._error(code, err)
            if code != "NETWORK" or attempt:
                break
            self._pause(stop, 5)
        raise last

    # Each _call_* runs its CLI once: (reply or "", usage, error text, error code or "" = from the text).
    # Prompts of Codex and Claude Code go through stdin: npm installs them as .cmd files, and cmd.exe
    # would interpret characters in an argument.
    def _call_agy(self, d: str, files: list[str], prompt: str) -> tuple[str, dict, str, str]:
        p = self._cli(["-p", prompt, "--model", self.model, "--output-format", "json",
                       "--print-timeout", f"{self.timeout}s"], d, self.timeout + 60)
        meta = _last_json(p.stdout)
        u = meta.get("usage") or {}
        usage = {k: u.get(k) for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")}
        if meta.get("status") == "SUCCESS" and meta.get("response"):
            return str(meta["response"]), usage, "", ""
        return ("", usage, str(meta.get("error") or (p.stderr or "")[-300:] or "agy 没有输出"),
                "LLM_TIMEOUT" if meta.get("finished_reason") == "print_timeout" else "")

    def _call_codex(self, d: str, files: list[str], prompt: str) -> tuple[str, dict, str, str]:
        # --image takes any number of values: another option has to follow it, not the "-" (prompt on stdin)
        args = ["exec", "--image", ",".join(files), "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
                "-c", f"model_reasoning_effort={self.effort}", "-c", "web_search=disabled"]
        if self.model:
            args += ["--model", self.model]
        p = self._cli([*args, "--output-last-message", "answer.txt", "-"], d, self.timeout, prompt)
        try:
            text = (Path(d) / "answer.txt").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        if p.returncode == 0 and (text or (p.stdout or "").strip()):
            return text or p.stdout.strip(), {}, "", ""
        return "", {}, ((p.stderr or "").strip() or (p.stdout or "").strip())[-500:] or "codex 没有输出", ""

    def _call_claude(self, d: str, files: list[str], prompt: str) -> tuple[str, dict, str, str]:
        args = ["-p", "--output-format", "json", "--model", self.model, "--effort", self.effort,
                "--tools", "Read", "--allowedTools", "Read", "--max-turns", "12", "--strict-mcp-config",
                "--no-session-persistence"]
        p = self._cli(args, d, self.timeout, prompt)
        meta = _last_json(p.stdout)
        u = meta.get("usage") or {}
        fresh = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        usage = {"input_tokens": fresh, "output_tokens": u.get("output_tokens"), "thinking_tokens": None,
                 "total_tokens": fresh + int(u.get("output_tokens") or 0)} if u else {}
        if meta.get("result") and not meta.get("is_error"):
            return str(meta["result"]), usage, "", ""
        return "", usage, str(meta.get("result") or meta.get("subtype") or (p.stderr or p.stdout or "").strip()[-500:]
                              or "claude 没有输出"), ""

    # -- APIs --------------------------------------------------------------------------------------
    def _key(self, key: str | None = None, vendor: Vendor | None = None) -> str:
        v = vendor or self.vendor
        key = (key or "").strip() or self.secrets.get(v.key_name)
        if not key and v.id != "custom":
            raise NoKey(f"还没有设置 {v.short} key（在“设置 → LLM 复核”填写）")
        return key or ""

    @staticmethod
    def _headers(v: Vendor, key: str) -> dict:
        if v.kind == "gemini":
            return {"x-goog-api-key": key}
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _direct(self, v: Vendor) -> dict:
        """A service on this computer or the local network is not reached through the proxy."""
        host = urlsplit(self._base_of(v)).hostname or "" if self._is_local(v) else ""
        return {"proxies": {"http": None, "https": None, "no_proxy": host}} if host else {}

    def _post(self, url: str, key: str, body: dict) -> dict:
        v = self.vendor
        stop, last_err, code = self._my_stop(), "", "NETWORK"
        for attempt in range(5):
            wait_s = 5 * (attempt + 1)
            s = self._session_factory()
            try:
                r = s.post(url, json=body, headers=self._headers(v, key), timeout=self.timeout, **self._direct(v))
            except requests.RequestException as exc:
                last_err, code = f"{type(exc).__name__}: {exc}", "NETWORK"
            else:
                is_json = "json" in (r.headers.get("content-type") or "")
                body_text = _body_text(r)
                text, low, status = body_text[:600], body_text.lower(), r.status_code
                if status == 200 and is_json:
                    try:
                        return r.json()
                    except ValueError:
                        raise self._error("UPSTREAM", f"HTTP 200: {text}", key) from None
                if status == 429:
                    hint = _retry_after(r.headers, body_text)
                    if _has(low, _SPENT_HINTS) or (hint is None and v.kind == "gemini"):
                        raise self._error("LLM_QUOTA", f"HTTP 429: {text}", key)
                    # a per-minute limit: wait as long as the server says, then go on
                    wait_s = min(MAX_RATE_WAIT, hint + 1) if hint is not None else 2 * wait_s
                    last_err, code = f"HTTP 429: {text[:200]}", "LLM_QUOTA"
                elif status in (408, 500, 502, 503, 504, 529) or (status == 403 and not is_json):
                    last_err = f"HTTP {status}: {text[:200]}"       # 403 without JSON: blocked proxy exit
                    code = "LLM_REGION" if status == 403 else "NETWORK"
                else:
                    raise self._error(_http_code(status, low) if status != 200 else "UPSTREAM", f"HTTP {status}: {text}", key)
            finally:
                release(s)
            log.info("%s attempt %d failed: %s", v.short, attempt + 1, redact(last_err, key)[:200])
            if stop.is_set():
                raise Cancelled("LLM 复核已取消")
            if attempt < 4:
                self._pause(stop, wait_s)
        raise self._error(code, last_err, key)

    def _post_with_effort(self, url: str, key: str, body: dict, add: Callable[[dict], None]) -> dict:
        """POST with the effort setting; a model that does not know it is asked again without."""
        mark = (url, self.model)
        if not self.vendor.effort or mark in self._no_effort:
            return self._post(url, key, body)
        with_effort = dict(body)
        add(with_effort)
        try:
            return self._post(url, key, with_effort)
        except PbiError as exc:
            if exc.code not in ("UPSTREAM", "LLM_MODEL") or not _EFFORT_HINT.search(exc.detail or ""):
                raise
            log.info("%s %s does not take an effort setting: %s", self.vendor.short, self.model, exc.detail[:200])
        data = self._post(url, key, body)
        self._no_effort.add(mark)
        return data

    def _ask_gemini(self, images: list[bytes], prompt: str) -> tuple[str, dict]:
        key = self._key()
        parts: list[dict] = [{"text": prompt}]
        parts += [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in images]
        config = {"responseMimeType": "application/json"}
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
        level = {"thinkingConfig": {"thinkingLevel": self.effort}}
        data = self._post_with_effort(f"{GEMINI_URL}/{quote(self.model, safe='')}:generateContent", key, body,
                                      lambda b: b.update(generationConfig={**config, **level}))
        u = data.get("usageMetadata") or {}
        usage = {"input_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount"),
                 "thinking_tokens": u.get("thoughtsTokenCount"), "total_tokens": u.get("totalTokenCount")}
        cand = (data.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))
        if not text:
            raise self._error("UPSTREAM", f"空回答（{cand.get('finishReason') or '原因未知'}）")
        return text, usage

    def _ask_openai(self, images: list[bytes], prompt: str) -> tuple[str, dict]:
        key, base = self._key(), self.base_url
        if not base or not self.model:
            raise NoKey(self.state()[1] or "LLM 设置不完整")
        content: list[dict] = [{"type": "text", "text": prompt}]
        content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                    for b in images]
        # no temperature, max_tokens or response_format: each is rejected by some of these services
        body = {"model": self.model, "messages": [{"role": "user", "content": content}]}
        effort: dict = {"reasoning_effort": self.effort}
        if "deepseek" in self.model.lower():     # thinks by default at DeepSeek itself, but relays switch it off,
            effort["thinking"] = {"type": "enabled"}     # and the effort alone then changes nothing
        data = self._post_with_effort(base + "/chat/completions", key, body, lambda b: b.update(effort))
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices[0], dict):      # some relays report errors with status 200
            err = json.dumps(data.get("error") if isinstance(data, dict) and data.get("error") else data, ensure_ascii=False)
            raise self._error(_classify(err), f"HTTP 200: {err[:400]}", key)
        text = (choices[0].get("message") or {}).get("content") or ""
        if isinstance(text, list):
            text = "".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
        u = data.get("usage") or {}
        think = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        done = u.get("completion_tokens")
        usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": max(0, done - (think or 0)) if done is not None else None,
                 "thinking_tokens": think, "total_tokens": u.get("total_tokens")}
        if not str(text).strip():
            raise self._error("UPSTREAM", f"空回答（{choices[0].get('finish_reason') or '原因未知'}）")
        return str(text), usage

    # -- checks (settings page) ----------------------------------------------------------------------
    def _list_models(self, v: Vendor, key: str) -> list[str] | None:
        """Names of the service's models (free, no tokens); None when it does not offer a list."""
        base = GEMINI_URL if v.kind == "gemini" else self._base_of(v) + "/models"
        headers = self._headers(v, key)
        if v.id == "anthropic":       # its compatibility layer covers chat/completions; the list is Claude's own API
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        urls = [base + "?pageSize=1000" if v.kind == "gemini" else base]
        if v.id == "openrouter" and base.startswith(v.base_url):
            urls.insert(0, v.base_url + "/key")          # its model list is public: this one checks the key
        r = None
        for url in urls:
            s = self._session_factory()
            try:
                r = s.get(url, headers=headers, timeout=30, **self._direct(v))
            except requests.RequestException as exc:
                raise self._error("NETWORK", f"{type(exc).__name__}: {exc}", key, v) from None
            finally:
                release(s)
            if r.status_code in (404, 405, 501):
                return None
            if r.status_code != 200:
                text = _body_text(r)
                code = _http_code(r.status_code, text.lower())
                raise self._error(code if code != "LLM_MODEL" else "UPSTREAM", f"HTTP {r.status_code}: {text[:300]}", key, v)
        try:
            data = r.json()
            if v.kind == "gemini":
                names = [str(m["name"]).removeprefix("models/") for m in data["models"]
                         if "generateContent" in (m.get("supportedGenerationMethods") or ["generateContent"])]
            else:
                names = [str(m["id"]) for m in data["data"]]
        except (ValueError, KeyError, TypeError):
            return None
        return names

    def test_key(self, key: str | None = None, name: str | None = None) -> dict:
        """Check the key of one vendor (`name`: its entry in secrets.json) by reading its model list."""
        v = BY_KEY.get(name or "") or (self.vendor if self.vendor.key_name else VENDORS["gemini"])
        key = self._key(key, v)
        if not self._base_of(v) and v.kind != "gemini":
            return {"ok": False, "code": "BAD_INPUT", "message": "先填接口地址，再测试 key"}
        models = self._list_models(v, key)
        if models is None:
            return {"ok": True, "message": f"已连上 {v.short}，但它不提供模型列表，key 没有验证（可以用“试看一张图”验证）"}
        return {"ok": True, "models": models, "message": f"{v.short} 的 key 有效，按用量计费" if key else f"已连上 {v.short}"}

    def test(self) -> dict:
        """Check the saved settings without spending anything: is the CLI there and signed in, does the
        key work, does the model exist."""
        v, model = self.vendor, self.model
        ok, reason = self.state()
        if not ok:
            return {"ok": False, "code": "NO_KEY", "message": reason}
        if v.kind == "cli":
            return self._test_cli(v, model)
        models = self._list_models(v, self._key())
        if models is None:
            return {"ok": True, "message": f"已连上 {v.short}，但它不提供模型列表，key 和模型名没有验证（可以用“试看一张图”验证）"}
        return self._model_verdict(v, model, models)

    @staticmethod
    def _model_verdict(v: Vendor, model: str, models: list[str]) -> dict:
        paid = "用你的订阅配额" if v.kind == "cli" else "按用量计费"
        if model not in models:
            return {"ok": False, "code": "LLM_MODEL", "models": models,
                    "message": f"{v.short} 能连上，但它的列表里没有模型 {model}（点模型名输入框可以从 {len(models)} 个里选）"}
        return {"ok": True, "models": models, "message": f"{v.short} 可用，模型 {model}（{paid}）"}

    def _test_cli(self, v: Vendor, model: str) -> dict:
        d = tempfile.mkdtemp(prefix="pbi-llm-")
        try:
            p = self._cli(_LOGIN_CHECK.get(v.id, ["models"]), d, 90)
        except subprocess.TimeoutExpired:
            return {"ok": False, "code": "LLM_TIMEOUT", "message": f"{v.short} 90 秒内没有回答"}
        except OSError as exc:
            return {"ok": False, "code": "UPSTREAM", "message": f"无法运行 {v.short}：{exc}"}
        finally:
            shutil.rmtree(d, ignore_errors=True)
        out = (p.stdout or "") + (p.stderr or "")
        if v.id != "agy":
            if p.returncode:
                return {"ok": False, "code": "LLM_AUTH", "message": f"{v.short} 还没有登录（先在终端里登录）"}
            return {"ok": True, "message": f"{v.short} 已安装并登录（用你的订阅配额）；模型名没有验证，可以点“试看一张图”"}
        models = [ln.split()[0] for ln in out.splitlines() if ln.strip() and ln.split()[0].startswith(_AGY_MODELS)]
        if not models:
            return {"ok": False, "code": _classify(out), "message": f"agy 没有列出模型：{redact(out.strip()[-200:])}"}
        return self._model_verdict(v, model, models)

    def trial(self) -> dict:
        """One real call with the bundled drawing of a leaf: does the model see pictures and keep to the
        answer format? Uses a little quota or money. Raises PbiError like review()."""
        self._mine.stop = self._stop
        ok, reason = self.state()
        if not ok:
            return {"ok": False, "code": "NO_KEY", "message": reason}
        t0 = time.monotonic()
        text, usage = self._ask([jpeg_bytes(str(resource("sample.jpg")), 800, 88)], lambda files: _TRIAL.format(
            what=f"当前文件夹里的图片 {files[0]}" if files else "这张图", rule=_CLI_RULE if files else ""))
        data = _find_json(text)
        usd = self.estimate_usd(usage)
        took = f"{time.monotonic() - t0:.0f} 秒" + (f"，{usage['total_tokens']} tokens" if usage.get("total_tokens") else "") + \
            (f"，约 ${usd:.4f}" if usd else "")
        said = " ".join(redact(text).split())[:120]
        if data is None:
            return {"ok": False, "code": "UPSTREAM", "message": f"模型有回答，但没有按要求的格式（{took}）：{said}"}
        if not _TRIAL_SEEN.search(text):
            return {"ok": False, "code": "LLM_MODEL",
                    "message": f"模型有回答，但好像没看到图片（图里是一片叶子；{took}）：{said}。请换一个能看图的模型"}
        return {"ok": True, "message": f"{self.describe()} 能看图，也按格式回答（{took}）"}


def _last_json(out: str | None) -> dict:
    """The JSON object on the last line of a CLI's output (log lines may come before it), or {}."""
    lines = [ln for ln in (out or "").strip().splitlines() if ln.strip()]
    for text in (lines[-1:] and [lines[-1], "\n".join(lines)]) or []:
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return {}
