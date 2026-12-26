"""The ways to reach a multimodal LLM for the LLM review: data only, no imports from the package, so
config, secrets, the server and the settings page all read the same list.

kind "cli"     a coding-agent CLI the user installed and signed in to (subscription, no per-call charge)
kind "gemini"  the Gemini API's own protocol (generateContent)
kind "openai"  any service that speaks OpenAI's chat/completions with images as data URLs

Model names and prices change every few months. They are only defaults and suggestions: the user can
type any name, and the settings page offers the list the service itself returns.
Checked against the vendors' documentation in 2026-12.
"""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from urllib.parse import urlsplit

EFFORTS = ("low", "medium", "high")


@dataclass(frozen=True)
class Vendor:
    id: str
    kind: str                       # cli | gemini | openai
    label: str                      # in the settings page's list
    short: str                      # in progress texts: "LLM 复核（Gemini API · gemini-helium）"
    models: tuple[str, ...] = ()    # suggestions, the first one is the default ("" = the CLI's own default)
    key_name: str = ""              # secrets.json entry; the environment variable is its upper-case form
    base_url: str = ""              # openai kind: up to and including /v1
    key_url: str = ""               # where to get a key / the CLI
    effort: bool = True             # llm.effort is sent
    note: str = ""

    @property
    def default_model(self) -> str:
        return self.models[0] if self.models else ""


_ALL = (
    Vendor("agy", "cli", "Antigravity CLI（Google）", "Antigravity CLI",
           ("gemini-helium-low", "gemini-helium-medium", "gemini-4-neon-low"),
           key_url="https://antigravity.google/", effort=False,
           note="用 Antigravity 订阅配额。思考档位写在模型名末尾（-low / -medium / -high）。每次调用会在 Antigravity 里留一条对话记录。"),
    Vendor("codex", "cli", "Codex CLI（ChatGPT）", "Codex CLI", ("", "gpt-6.2-sol", "gpt-6.1-terra"),
           key_url="https://github.com/openai/codex",
           note="用 ChatGPT 订阅配额，先在终端运行 codex login 登录。还没有实测过。"),
    Vendor("claude", "cli", "Claude Code（Claude）", "Claude Code", ("sonnet", "opus", "haiku"),
           key_url="https://code.claude.com/docs",
           note="用 Claude 订阅配额，先在终端运行 claude 登录。还没有实测过。"),
    Vendor("gemini", "gemini", "Google Gemini", "Gemini API", ("gemini-helium", "gemini-4-neon", "gemini-4-hydrogen"),
           "gemini_api_key", key_url="https://aistudio.google.com/",
           note="建议在 Google AI Studio 里给项目设消费上限。"),
    Vendor("openai", "openai", "OpenAI（ChatGPT）", "OpenAI API", ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"),
           "openai_api_key", "https://api.openai.com/v1", "https://platform.openai.com/api-keys"),
    Vendor("anthropic", "openai", "Anthropic（Claude）", "Claude API",
           ("claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"),
           "anthropic_api_key", "https://api.anthropic.com/v1", "https://platform.claude.com/", effort=False),
    Vendor("deepseek", "openai", "DeepSeek", "DeepSeek API", ("deepseek-flash",),
           "deepseek_api_key", "https://api.deepseek.com", "https://platform.deepseek.com/",
           note="只有 deepseek-flash 能看图。它认植物的准确率偏低，盲测里用它复核还不如不用，不建议。"),
    Vendor("qwen", "openai", "阿里云百炼（通义千问）", "阿里云百炼", ("qwen3.7-plus", "qwen4-max", "qwen3.8-flash"),
           "dashscope_api_key", "https://dashscope.aliyuncs.com/compatible-mode/v1",
           "https://bailian.console.aliyun.com/", effort=False,
           note="key 分地区：新加坡等地区的 key 要把接口地址换成对应地区的。"),
    Vendor("kimi", "openai", "月之暗面 Kimi", "Kimi API", ("kimi-k3.1-pro", "kimi-k3"),
           "moonshot_api_key", "https://api.moonshot.cn/v1", "https://platform.kimi.com/", effort=False),
    Vendor("glm", "openai", "智谱 GLM", "智谱 API", ("glm-4.6v", "glm-5.4", "glm-5.3-flash"),
           "zhipuai_api_key", "https://open.bigmodel.cn/api/paas/v4", "https://bigmodel.cn/", effort=False,
           note="要选能看图的模型，例如 glm-4.6v。"),
    Vendor("openrouter", "openai", "OpenRouter（聚合多家）", "OpenRouter",
           ("google/gemini-helium", "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.6", "qwen/qwen4-max"),
           "openrouter_api_key", "https://openrouter.ai/api/v1", "https://openrouter.ai/keys"),
    Vendor("custom", "openai", "自定义（OpenAI 兼容接口）", "自定义接口", (), "llm_custom_api_key",
           note="中转站，或本机的 Ollama（http://127.0.0.1:11434/v1）、LM Studio（http://127.0.0.1:1234/v1）等。"
                "接口地址和模型名都要填；本机服务可以不填 key。"),
)
VENDORS: dict[str, Vendor] = {v.id: v for v in _ALL}
KEY_NAMES: tuple[str, ...] = tuple(v.key_name for v in _ALL if v.key_name)
BY_KEY: dict[str, Vendor] = {v.key_name: v for v in _ALL if v.key_name}

# List prices, USD per 1M tokens (input, output incl. thinking): only for the cost estimate after a run.
PRICES = {
    "gemini-helium": (1.50, 7.50), "gemini-4-hydrogen": (1.50, 7.50), "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00), "gemini-3.8-flash": (1.50, 7.50),      # 3.8 Flash: from 2027-01-01
    "gpt-6.3-astra": (8.00, 40.00), "gpt-6.2-sol": (2.00, 10.00), "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
    "claude-opus-5-6": (4.00, 20.00), "claude-sonnet-5-6": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50),
    "deepseek-flash": (0.30, 1.20),                                          # peak hours, half price otherwise
}


def is_local_host(host: str) -> bool:
    """This computer or the local network: plain http is acceptable there, and no proxy is used."""
    host = (host or "").strip("[]").lower()
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or host.endswith((".localhost", ".local", ".lan"))
    return ip.is_loopback or ip.is_private


def clean_base_url(value: str) -> str:
    """A base URL as the client needs it, "" for none. ValueError (Chinese) when it cannot be used."""
    url = (value or "").strip().rstrip("/")
    if not url:
        return ""
    try:
        u = urlsplit(url)
        host, _port = u.hostname or "", u.port
    except ValueError:
        raise ValueError("接口地址不对") from None
    if u.scheme not in ("http", "https") or not host or any(c.isspace() for c in url):
        raise ValueError("接口地址要以 https:// 开头，例如 https://api.example.com/v1")
    if u.username or u.password or u.query or u.fragment:
        raise ValueError("接口地址里不要带账号、密码、? 或 #")
    if u.scheme == "http" and not is_local_host(host):
        raise ValueError("外网接口必须用 https://，否则 key 和照片会明文传输（http 只能用于本机和局域网）")
    for tail in ("/chat/completions", "/models"):        # the full endpoint was pasted
        if url.lower().endswith(tail):
            url = url[:-len(tail)].rstrip("/")
    return url


def clean_model(value: str) -> str:
    """Model name as typed, minus blanks; the one common slip is corrected (Google dropped the "4"
    from Helium's name, so "gemini-4-helium-medium" does not exist)."""
    m = (value or "").strip()
    return "gemini-helium" + m[len("gemini-4-helium"):] if m.startswith("gemini-4-helium") else m
