"""Front-end checks (owner E, SPEC 7 and 9).

- Every page references only local assets (no CDN, no remote script / style / font / frame) and its
  internal links resolve to existing pages.
- Every endpoint the pages and app.js call is listed in SPEC section 7 (method + path), and every
  section-7 endpoint meant for pages is used somewhere; the calls also match the routes the real
  server registers.
- JavaScript parses (node --check) and app.js / the review page's request helpers behave: X-PBI on
  writes, X-Filename uploads, error toasts, job polling, the archive-root picker (needs node; skipped
  without it).
- The real server serves every page and the review page with the copied old results.json fixture.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import warnings
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "src" / "florasort" / "ui"
SPEC = ROOT / "docs" / "SPEC.md"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ui"
PAGES = ("index", "wizard", "checklists", "library", "models", "settings", "review")
SHELL_PAGES = tuple(p for p in PAGES if p != "review")       # review.html is self-contained on purpose
NODE = shutil.which("node")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Section-7 endpoints that no page needs: the shell / CLI use them, or a list endpoint covers them.
NOT_FOR_PAGES = {
    ("POST", "/api/system/focus"),   # second instance -> bring the window forward
    ("POST", "/api/quit"),           # window close / CLI
    ("GET", "/api/batches/{}"),      # index.html reads the list (GET /api/batches) instead
}
# Which API module serves which prefix (to tolerate an owner's module that is not written yet).
MODULE_OF_PREFIX = (("/api/models", "api_models"), ("/api/runtime", "api_models"),
                    ("/api/batches", "api_batches"), ("/api/layers", "api_layers"),
                    ("/api/checklists", "api_checklists"), ("/api/library", "api_library"),
                    ("/api/jobs", "api_jobs"), ("/api/settings", "api_settings"), ("/api/secrets", "api_settings"),
                    ("/b/", "api_review"), ("/api/", "api_system"))


def page_text(name: str) -> str:
    return (UI / f"{name}.html").read_text(encoding="utf-8")


# ---- HTML parsing ---------------------------------------------------------------------------------
class Refs(HTMLParser):
    """Collects asset references, links, inline scripts / styles and the <html lang>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.assets: list[tuple[str, str]] = []      # (tag, url)
        self.links: list[tuple[str, dict]] = []      # (href, attrs) of <a>
        self.scripts: list[str] = []                 # inline script bodies
        self.styles: list[str] = []
        self.lang = None
        self.charset = False
        self.viewport = False
        self.title = ""
        self.tags: set[str] = set()
        self._in: str | None = None

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        self.tags.add(tag)
        if tag == "html":
            self.lang = a.get("lang")
        elif tag == "meta":
            self.charset |= a.get("charset", "").lower() == "utf-8"
            self.viewport |= a.get("name") == "viewport"
        elif tag == "script":
            if "src" in a:
                self.assets.append(("script", a["src"]))
            else:
                self._in = "script"
                self.scripts.append("")
        elif tag == "style":
            self._in = "style"
            self.styles.append("")
        elif tag == "title":
            self._in = "title"
        elif tag == "link":
            self.assets.append((f"link[{a.get('rel', '')}]", a.get("href", "")))
        elif tag in ("img", "source", "audio", "video", "embed", "track", "input") and a.get("src"):
            self.assets.append((tag, a["src"]))
        elif tag == "iframe":
            self.assets.append(("iframe", a.get("src", "")))
        elif tag == "object":
            self.assets.append(("object", a.get("data", "")))
        elif tag == "a" and "href" in a:
            self.links.append((a["href"], a))
        if a.get("style"):
            self.styles.append(a["style"])

    def handle_endtag(self, tag):
        if tag in ("script", "style", "title"):
            self._in = None

    def handle_data(self, data):
        if self._in == "script":
            self.scripts[-1] += data
        elif self._in == "style":
            self.styles[-1] += data
        elif self._in == "title":
            self.title += data


def parse(name: str) -> Refs:
    p = Refs()
    p.feed(page_text(name))
    p.close()
    return p


REMOTE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:)?//", re.I)
CSS_URL = re.compile(r"""url\(\s*['"]?([^'")\s]+)""", re.I)
CSS_IMPORT = re.compile(r"""@import\s+(?:url\()?\s*['"]?([^'");\s]+)""", re.I)
CDN_HINTS = re.compile(r"\bcdn\.[a-z]|cdnjs|jsdelivr|unpkg\.|googleapis\.|gstatic\.|bootstrapcdn|fontawesome\.|cloudflare\.", re.I)


def local_target(url: str) -> Path | None:
    """The ui/ file a same-origin asset URL is served from, or None for a non-static route."""
    path = url.split("#", 1)[0].split("?", 1)[0]
    if path.startswith("/static/"):
        return UI / path[len("/static/"):]
    if path == "/":
        return UI / "index.html"
    m = re.fullmatch(r"/([a-z0-9_-]{1,40})\.html", path)
    return UI / f"{m.group(1)}.html" if m else None


# ---- files and page basics ------------------------------------------------------------------------
def test_all_ui_files_present():
    for name in PAGES:
        assert (UI / f"{name}.html").is_file(), f"missing ui/{name}.html"
    for name in ("app.js", "app.css"):
        assert (UI / name).is_file(), f"missing ui/{name}"
    extra = {p.name for p in UI.iterdir() if p.is_file()} - {f"{n}.html" for n in PAGES} - {"app.js", "app.css"}
    assert not extra, f"unexpected files in ui/ (would be shipped): {sorted(extra)}"


@pytest.mark.parametrize("name", PAGES)
def test_page_basics(name):
    text = page_text(name)
    p = parse(name)
    assert text.lstrip().lower().startswith("<!doctype html>")
    assert p.lang == "zh-CN"
    assert p.charset and p.viewport
    assert re.search(r"[\u4e00-\u9fff]", p.title), "the title should be Chinese"
    assert "FloraSort" in p.title


# ---- only local assets ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", PAGES)
def test_page_uses_only_local_assets(name):
    p = parse(name)
    for tag, url in p.assets:
        assert url, f"{name}.html: empty {tag} reference"
        assert not REMOTE.match(url), f"{name}.html loads a remote asset: {tag} {url}"
        assert not url.lower().startswith(("javascript:", "data:text/html")), f"{name}.html: {tag} {url}"
        assert tag not in ("iframe", "object", "embed"), f"{name}.html embeds {tag} {url}"
        target = local_target(url)
        assert target is not None, f"{name}.html: {tag} {url} is not under /static/"
        assert target.is_file(), f"{name}.html: {tag} {url} -> {target} does not exist"
    css = "\n".join(p.styles)
    for rx in (CSS_URL, CSS_IMPORT):
        for url in rx.findall(css):
            assert url.startswith(("data:", "#")) or not REMOTE.match(url), f"{name}.html CSS loads {url}"
    for script in p.scripts:
        assert not re.search(r"""\bimport\s*\(|\bimportScripts\s*\(|new\s+(?:WebSocket|EventSource|Worker)\s*\(""",
                             script), f"{name}.html: dynamic loading in an inline script"
        assert not re.search(r"""fetch\(\s*["'`](?:https?:)?//""", script), f"{name}.html fetches a remote URL"
    assert not CDN_HINTS.search(page_text(name)), f"{name}.html mentions a CDN"


def test_shared_assets_are_local():
    js = (UI / "app.js").read_text(encoding="utf-8")
    css = (UI / "app.css").read_text(encoding="utf-8")
    assert not CDN_HINTS.search(js) and not CDN_HINTS.search(css)
    for rx in (CSS_URL, CSS_IMPORT):
        for url in rx.findall(css):
            assert url.startswith("data:") or not REMOTE.match(url), f"app.css loads {url}"
    assert not re.search(r"""fetch\(\s*["'`](?:https?:)?//""", js)
    assert not re.search(r"""\bimport\s*\(|new\s+(?:WebSocket|EventSource|Worker)\s*\(""", js)
    # light and dark tokens carried over from the old review page
    for token in ("--bg", "--card", "--ink", "--muted", "--line", "--accent", "--warn", "--low", "--chip"):
        assert re.search(rf"{token}\s*:", css), f"app.css lacks {token}"
    assert "prefers-color-scheme: dark" in css


@pytest.mark.parametrize("name", SHELL_PAGES)
def test_shell_pages_use_shared_files(name):
    p = parse(name)
    assets = {url for _tag, url in p.assets}
    assert "/static/app.css" in assets and "/static/app.js" in assets
    text = page_text(name)
    assert text.index('src="/static/app.js"') < text.rindex("<script>"), "app.js must load before the page script"
    assert re.search(r"PBI\.shell\(\s*\"\w+\"\s*\)", text), f"{name}.html does not mount the shared top bar"


def test_review_page_is_self_contained():
    p = parse("review")
    assert not p.assets, "review.html must work on its own (it is the ported old page)"
    css = "\n".join(p.styles)
    assert "prefers-color-scheme: dark" in css and "--accent" in css


def check_link(where: str, href: str, attrs: dict | None) -> None:
    if REMOTE.match(href):
        assert href.startswith("https://"), f"{where} links to non-https {href}"
        if attrs is not None:
            assert "noopener" in attrs.get("rel", "") and attrs.get("target") == "_blank", \
                f"{where}: external link {href} needs target=_blank rel=noopener"
        return
    if not href.startswith("/") or href.startswith("/b/"):
        return                             # "#", "", relative review links, per-batch review pages
    target = local_target(href)
    assert target is not None and target.is_file(), f"{where} links to {href}, which is not a page"


@pytest.mark.parametrize("name", PAGES)
def test_page_links_resolve_and_external_links_are_safe(name):
    p = parse(name)
    for href, attrs in p.links:
        check_link(f"{name}.html", href, attrs)
    for script in p.scripts:               # links built in page scripts: href="/models.html" ...
        for href in re.findall(r"""href="(/[^"$`{]*)\"""", script):
            check_link(f"{name}.html script", href, None)
        for tag in re.findall(r"""<a\b[^>]*href="https://[^"]*"[^>]*>""", script):
            assert 'target="_blank"' in tag and "noopener" in tag, f"{name}.html script: {tag}"


def test_app_js_links_and_nav_resolve():
    js = (UI / "app.js").read_text(encoding="utf-8")
    nav = re.findall(r"""\[\s*"(\w+)",\s*"(/[^"]*)",\s*"([^"]+)"\s*\]""", js)
    assert [k for k, _h, _l in nav] == ["batches", "checklists", "library", "models", "settings"]
    assert [lbl for _k, _h, lbl in nav] == ["批次", "名录", "参考图库", "本地模型", "设置"]     # SPEC 9
    for _k, href, _l in nav:
        check_link("app.js NAV", href, None)
    for href in re.findall(r"""href="(/[^"$`{]*)\"""", js):
        check_link("app.js", href, None)
    for tag in re.findall(r"""<a\b[^>]*href="https://[^"]*"[^>]*>""", js):
        assert 'target="_blank"' in tag and "noopener" in tag, tag
    assert "Powered by" in js and "Pl@ntNet" in js               # footer attribution


# ---- endpoints vs SPEC section 7 ------------------------------------------------------------------
METHODS = "GET|POST|PUT|PATCH|DELETE"


def norm(path: str) -> str:
    """'/api/jobs/${encodeURIComponent(id)}?x=1' and '/api/jobs/{id}' -> '/api/jobs/{}'."""
    path = path.split("?", 1)[0].split("#", 1)[0]
    path = re.sub(r"\$\{[^}]*\}", "{}", path)
    path = re.sub(r"\{[^}]*\}|<[^>]*>", "{}", path)
    return path


def spec_endpoints() -> set[tuple[str, str]]:
    text = SPEC.read_text(encoding="utf-8")
    start = text.index("## 7.")
    end = text.index("## 8.", start)
    found = re.findall(rf"\b({METHODS})\s+(/(?:api|b)/[A-Za-z0-9_\-./{{}}?=&<>]*)", text[start:end])
    return {(m, norm(p)) for m, p in found}


CALL = re.compile(rf"""\b(?:PBI\.)?api\(\s*["']({METHODS})["']\s*,\s*(`[^`]*`|"[^"]*"|'[^']*'|[A-Za-z_$][\w$]*)""", re.I)
UPLOAD = re.compile(r"""(?<!function )\b(?:PBI\.)?upload\(\s*(`[^`]*`|"[^"]*"|'[^']*'|[A-Za-z_$][\w$]*)""")
VAR = re.compile(r"""\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(`[^`]*`|"[^"]*"|'[^']*')""")
API_LITERAL = re.compile(r"""[`"'](/api/[^`"'\s]*)[`"']""")


def _resolve(expr: str, variables: dict[str, str]) -> str | None:
    if expr[0] in "`\"'":
        s = expr[1:-1]
    else:
        s = variables.get(expr)
        if s is None:
            return None
    m = re.match(r"\$\{([A-Za-z_$][\w$]*)\}", s)       # `${url}/install`
    if m and m.group(1) in variables:
        s = variables[m.group(1)] + s[m.end():]
    return s


def strip_js_comments(source: str) -> str:
    """Drop /* block */ and whole-line // comments (enough for these files; strings keep their //)."""
    source = re.sub(r"/\*[\s\S]*?\*/", "", source)
    return re.sub(r"(?m)^\s*//.*$", "", source)


def js_calls(source: str) -> tuple[set[tuple[str, str]], set[str], list[str]]:
    """((method, path) calls, every '/api/...' literal path, unresolved call expressions)."""
    source = strip_js_comments(source)
    variables = {name: lit[1:-1] for name, lit in VAR.findall(source)}
    # parameters of wrapper functions, e.g. review.html `function post(path, body) { return api("POST", path, body); }`
    params = {p.strip().split("=")[0].strip() for group in re.findall(r"\bfunction\s*[\w$]*\s*\(([^)]*)\)", source)
              for p in group.split(",")}
    calls, unresolved = set(), []
    for method, expr in CALL.findall(source):
        path = _resolve(expr, variables)
        if path is None and expr in params:
            continue                       # forwarded by a helper; its callers are checked instead
        if path is None or not path.startswith("/"):
            unresolved.append(expr)
            continue
        calls.add((method.upper(), norm(path)))
    for expr in UPLOAD.findall(source):
        path = _resolve(expr, variables)
        if path is None and expr in params:
            continue
        if path is None:
            unresolved.append(expr)
            continue
        calls.add(("POST", norm(path)))
    literals = {norm(p) for p in API_LITERAL.findall(source)}
    return calls, literals, unresolved


def ui_sources() -> dict[str, str]:
    out = {"app.js": (UI / "app.js").read_text(encoding="utf-8")}
    for name in PAGES:
        out[f"{name}.html"] = "\n".join(parse(name).scripts)
    return out


def review_calls() -> set[tuple[str, str]]:
    """The review page's relative routes (it lives at /b/<id>/), as section-7 paths."""
    src = "\n".join(parse("review").scripts)
    calls = {("POST", f"/b/{{}}/{p}") for p in re.findall(r"""\bpost\(\s*["']([\w.]+)["']""", src)}
    calls |= {("GET", f"/b/{{}}/{p}") for p in re.findall(r"""\bfetch\(\s*["']([\w.]+)["']""", src)}
    calls |= {("GET", f"/b/{{}}/{p}") for p in re.findall(r"""\bget\(\s*["']([\w.]+)["']""", src)}
    if re.search(r"`photo\?g=", src):
        calls.add(("GET", "/b/{}/photo"))
    if "esc(p.thumb)" in src:              # thumbnails come from results.json: "thumbs/<16 hex>.jpg"
        calls.add(("GET", "/b/{}/thumbs/{}"))
    index = "\n".join(parse("index").scripts)
    if "/b/${encodeURIComponent(" in index:   # the batch list opens the review page itself
        calls.add(("GET", "/b/{}/"))
    return calls


def all_ui_calls() -> dict[tuple[str, str], list[str]]:
    used: dict[tuple[str, str], list[str]] = {}
    for fname, src in ui_sources().items():
        calls, _lits, _un = js_calls(src)
        for c in calls:
            used.setdefault(c, []).append(fname)
    for c in review_calls():
        used.setdefault(c, []).append("review.html")
    return used


def test_spec_parser_finds_section_7():
    spec = spec_endpoints()
    assert len(spec) >= 50, sorted(spec)
    for probe in [("GET", "/api/status"), ("POST", "/api/secrets/{}/test"), ("GET", "/api/jobs"),
                  ("POST", "/api/batches/{}/export"), ("DELETE", "/api/runtime"), ("POST", "/b/{}/apply"),
                  ("GET", "/b/{}/thumbs/{}")]:
        assert probe in spec


def test_ui_calls_match_spec_section_7():
    spec = spec_endpoints()
    spec_paths = {p for _m, p in spec}
    used = all_ui_calls()
    unknown = {c: files for c, files in used.items() if c not in spec}
    assert not unknown, f"calls not listed in SPEC section 7: {unknown}"
    for fname, src in ui_sources().items():
        _calls, literals, unresolved = js_calls(src)
        assert not unresolved, f"{fname}: cannot resolve the path of api()/upload() calls {unresolved}"
        stray = {p for p in literals if p not in spec_paths}
        assert not stray, f"{fname}: '/api/...' paths not in SPEC section 7: {stray}"
    missing = {c for c in spec if c not in used} - NOT_FOR_PAGES
    assert not missing, f"SPEC section 7 endpoints no page uses: {sorted(missing)}"


def test_app_js_core_endpoints():
    """SPEC 9: the shared helpers call exactly these."""
    calls, _lits, _un = js_calls((UI / "app.js").read_text(encoding="utf-8"))
    for c in [("GET", "/api/status"), ("POST", "/api/heartbeat"), ("GET", "/api/jobs/{}"),
              ("POST", "/api/jobs/{}/cancel"), ("POST", "/api/dialog/folder"), ("GET", "/api/jobs"),
              ("POST", "/api/open"), ("GET", "/api/secrets"), ("PUT", "/api/secrets/{}"),
              ("DELETE", "/api/secrets/{}"), ("POST", "/api/secrets/{}/test")]:
        assert c in calls, f"app.js does not call {c}"


def test_ui_calls_have_server_routes(app_ctx):
    """Every call the pages make has a route in the real server (owners' modules not written yet
    are tolerated with a warning)."""
    from florasort.server.app import create_app
    app = create_app(app_ctx, "test-token", 0)
    routes = {(r.method.upper(), norm(r.rule)) for r in app.routes}
    loaded = set(app.config.get("pbi.api_modules") or [])
    absent: list[str] = []
    for (method, path), files in sorted(all_ui_calls().items()):
        if (method, path) in routes:
            continue
        module = next(mod for prefix, mod in MODULE_OF_PREFIX if path.startswith(prefix))
        if module not in loaded:
            absent.append(f"{method} {path} ({module} not loaded)")
            continue
        pytest.fail(f"{method} {path} used by {files} has no server route (module {module} is loaded)")
    if absent:
        warnings.warn("UI endpoints whose module is not written yet: " + "; ".join(absent))


# ---- request helpers (static) ---------------------------------------------------------------------
def test_write_requests_carry_x_pbi():
    js = (UI / "app.js").read_text(encoding="utf-8")
    assert re.search(r"""UNSAFE\s*=\s*new Set\(\[\s*"POST",\s*"PUT",\s*"PATCH",\s*"DELETE"\s*\]\)""", js)
    assert re.search(r"""if \(UNSAFE\.has\(method\)\) headers\["X-PBI"\] = "1";""", js)
    assert '"X-Filename": encodeURIComponent(' in js
    review = "\n".join(parse("review").scripts)
    assert re.search(r"""init\.headers\["X-PBI"\] = "1";""", review)
    # every fetch() in the review page is a plain GET except the one inside api()
    fetches = re.findall(r"\bfetch\(([^)]*)\)", review)
    assert fetches.count("path, init") == 1
    assert all(f.startswith(('"results.json"', '"decisions.json"')) or f == "path, init" for f in fetches), fetches


def test_review_keeps_old_features_and_adds_badges():
    src = page_text("review")
    for needle in ["lbOpen", "lbShow", "lbClose", "evidenceChips", "data-out=", "移出", "asidePhoto", "assignPhotos", "identifyAside", 'data-f="aside"', 'data-c="other"',
                   "applyGroup", "undoGroup", "撤销", "acceptHigh", "moveChosen", 'data-f="todo"', 'data-f="unchosen"',
                   'data-f="低"', 'data-f="moved"', "ArrowLeft", "ArrowRight", "Escape", 'letter === "j"', 'e.key === "0"',
                   'e.key === "Enter"', "beforeunload", "srcOpen", "deletePhoto", "data-del=", "lb-del", '"Delete"']:
        assert needle in src, f"review.html lost {needle!r}"
    assert "alert(" not in src                        # what went wrong is said on the page
    for needle in ["g.calibrated === false", "未校准", "c.in_checklist === false", "名录外", '"pending"', "待补跑",
                   'href="/"', "/api/batches/${encodeURIComponent(BATCH_ID)}/export", 'data-kind="groups"',
                   'data-kind="species"', "/api/heartbeat"]:
        assert needle in src, f"review.html lacks {needle!r}"


def test_ui_fixture_is_an_old_results_file():
    data = json.loads((FIXTURES / "results.json").read_text(encoding="utf-8"))
    assert data["groups"] and isinstance(data["sources"], list) and data["folder"]
    for g in data["groups"]:
        assert isinstance(g["id"], int) and g["photos"] and "confidence" in g
        for p in g["photos"]:
            assert {"path", "thumb", "time"} <= p.keys()
            assert re.fullmatch(r"thumbs/[0-9a-f]{16}\.jpg", p["thumb"])
        for c in g["candidates"]:
            assert {"sci", "cn", "family", "evidence", "share", "target"} <= c.keys()
            for ev in c["evidence"].values():
                assert {"p", "rank"} <= ev.keys()
    dec = json.loads((FIXTURES / "decisions.json").read_text(encoding="utf-8"))
    assert all(isinstance(d, dict) and "choice" in d for d in dec.values())


# ---- JavaScript: syntax and behaviour (node) ------------------------------------------------------
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_node(script: Path, *args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run([NODE, str(script), *args], capture_output=True, text=True, encoding="utf-8",
                          timeout=timeout, creationflags=CREATE_NO_WINDOW)


@needs_node
@pytest.mark.parametrize("name", [*PAGES, "app.js"])
def test_javascript_parses(name, tmp_path):
    sources = [(UI / "app.js").read_text(encoding="utf-8")] if name == "app.js" else parse(name).scripts
    assert sources, f"{name} has no script"
    for i, src in enumerate(sources):
        f = tmp_path / f"{name}.{i}.js"
        f.write_text(src, encoding="utf-8")
        r = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True, encoding="utf-8",
                           timeout=60, creationflags=CREATE_NO_WINDOW)
        assert r.returncode == 0, f"{name} script {i} does not parse:\n{r.stderr}"


NODE_HARNESS = r"""
"use strict";
const fs = require("fs"), vm = require("vm");
const [appJs, reviewJs] = process.argv.slice(2);

function el(tag) {
  return {
    tagName: String(tag).toUpperCase(), children: [], className: "", textContent: "", attrs: {}, listeners: {},
    style: {}, value: "", _html: "", parentNode: null,
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    appendChild(c) { this.children.push(c); c.parentNode = this; return c; },
    prepend(c) { this.children.unshift(c); c.parentNode = this; },
    append(...cs) { cs.forEach(c => { if (typeof c === "object") this.appendChild(c); }); },
    remove() { const p = this.parentNode; if (p) { const i = p.children.indexOf(this); if (i >= 0) p.children.splice(i, 1); } },
    addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); },
    querySelector() { return null; }, querySelectorAll() { return []; },
    get firstElementChild() { return this.children[0] || null; },
    set innerHTML(v) { this._html = String(v); }, get innerHTML() { return this._html; },
  };
}
const body = el("body");
const document = {
  body, hidden: false, addEventListener() {}, createElement: el, querySelectorAll() { return []; },
  querySelector(s) { return s === ".toasts" ? (body.children.find(c => c.className === "toasts") || null) : null; },
};
const calls = [];
let responder = () => ({ status: 200, body: "{}" });
async function fetch(url, init = {}) {
  calls.push({ url, method: init.method || "GET", headers: Object.assign({}, init.headers || {}),
               body: typeof init.body === "string" ? init.body : (init.body ? "<file>" : null) });
  const r = responder(url, init);
  if (r.throw) throw new TypeError("Failed to fetch");
  return { ok: r.status >= 200 && r.status < 300, status: r.status,
           text: async () => r.body, json: async () => JSON.parse(r.body) };
}
const sandbox = { document, fetch, console, setTimeout, clearTimeout, setInterval, clearInterval, Intl,
                  URLSearchParams, location: { search: "", pathname: "/b/2021-8-30-a1b2c3/" },
                  localStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
                  confirm: () => true, CSS: { escape: s => s } };
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(appJs, "utf8"), sandbox, { filename: "app.js" });
const toastTexts = () => {
  const box = body.children.find(c => c.className === "toasts");
  return box ? box.children.map(t => t.children[0].textContent) : [];
};
const clearToasts = () => { const box = body.children.find(c => c.className === "toasts"); if (box) box.children = []; };
const last = () => calls.pop();

(async () => {
  const PBI = sandbox.PBI, out = {};
  responder = () => ({ status: 200, body: JSON.stringify({ a: 1 }) });
  out.get = await PBI.api("GET", "/api/status"); out.getCall = last();
  out.post = await PBI.api("post", "/api/batches", { folder: "D:\\照片" }); out.postCall = last();
  await PBI.api("DELETE", "/api/batches/b1"); out.delCall = last();
  responder = () => ({ status: 202, body: "" });
  out.empty = await PBI.api("POST", "/api/library/scan", {});

  responder = () => ({ status: 412, body: JSON.stringify({ error: { code: "NO_KEY", message: "还没有设置 key", detail: "d" } }) });
  try { await PBI.api("POST", "/api/x", {}); out.err = "resolved"; }
  catch (e) { out.err = { status: e.status, code: e.code, message: e.message, detail: e.detail, api: e instanceof PBI.ApiError }; }
  out.errToasts = toastTexts(); clearToasts();
  try { await PBI.api("GET", "/api/x", null, { quiet: true }); } catch (e) { out.quietCode = e.code; }
  out.quietToasts = toastTexts();
  responder = () => ({ status: 500, body: "<html>oops" });
  try { await PBI.api("GET", "/api/x"); } catch (e) { out.html500 = { code: e.code, message: e.message }; }
  clearToasts();
  responder = () => ({ throw: true });
  try { await PBI.api("GET", "/api/x"); } catch (e) { out.offline = { status: e.status, code: e.code }; }
  out.offlineToasts = toastTexts(); clearToasts();

  responder = () => ({ status: 200, body: JSON.stringify({ id: "c1" }) });
  await PBI.upload("/api/checklists", { name: "云开山 名录.txt", size: 3 }, { "X-Name": "云开山 2021", "X-Empty": "" });
  out.upCall = last();

  calls.length = 0;
  let n = 0;
  responder = () => ({ status: 200, body: JSON.stringify({ id: "j1", state: ++n < 3 ? "running" : "done", stages: [] }) });
  const seen = [];
  const fin = await PBI.pollJob("j 1", j => seen.push(j.state), { interval: 5 });
  out.poll = { seen, final: fin.state, urls: calls.splice(0).map(c => c.url) };
  responder = () => ({ status: 404, body: JSON.stringify({ error: { code: "NOT_FOUND", message: "找不到该任务" } }) });
  try { await PBI.pollJob("j9", () => {}, { interval: 5 }); out.poll404 = "resolved"; } catch (e) { out.poll404 = e.status; }
  out.poll404Toasts = toastTexts();
  calls.splice(0);

  responder = () => ({ status: 200, body: JSON.stringify({ path: "D:\\照片" }) });
  out.pick = await PBI.pickFolder("选择照片文件夹"); out.pickCall = last();
  responder = () => ({ status: 200, body: JSON.stringify({ path: null }) });
  out.pickNull = await PBI.pickFolder("x");
  responder = () => ({ status: 500, body: "" });
  out.pickErr = await PBI.pickFolder("x");
  clearToasts();

  out.strip = [PBI.stripQuotes('  "D:\\a b\\c"  '), PBI.stripQuotes("“D:\\x”"), PBI.stripQuotes("D:\\y"), PBI.stripQuotes(null)];

  const sel = el("select"), roots = ["D:\\A", "E:\\B"], ap = PBI.archivePicker(sel), v = [];
  ap.load(null, roots); v.push(ap.value());
  ap.load("d:\\a", roots); v.push(ap.value());
  ap.load("", roots); v.push(ap.value());
  ap.load("E:\\B", roots); v.push(ap.value());
  ap.choose("D:\\A"); v.push(ap.value());
  ap.choose("F:\\C"); v.push(ap.value());
  sel.value = ""; sel.listeners.change[0](); v.push(ap.value());
  sel.value = "D:\\A"; sel.listeners.change[0](); v.push(ap.value());
  ap.load(undefined, []); v.push(ap.value());
  out.archive = v;
  out.archiveHtml = sel.innerHTML;

  out.fmt = [PBI.fmtMB(512), PBI.fmtMB(2048), PBI.fmtEta(5), PBI.fmtEta(125), PBI.fmtNum(12345), PBI.fmtNum(null)];
  out.jobHtml = PBI.jobHtml({ id: "j1", title: "识别 <x>", state: "running", stage: "identify", eta_s: 140,
    message: "#23 Ficus hirta", warnings: ["w1"], error: null,
    stages: [{ key: "scan", label: "扫描照片", done: 214, total: 214 }, { key: "identify", label: "识别", done: 23, total: 61 },
             { key: "names", label: "补全中文名", done: 0, total: null }] });

  out.report = [PBI.checklistReportHtml({ name: "n", lines: 3, species: 3, encoding: "utf-8", synonyms: [], unresolved: [], not_in_wcvp: [], cn_only_resolved: 0, duplicates: 0 }),
                PBI.checklistReportHtml({ name: "n", lines: 9, species: 0, encoding: "utf-8", synonyms: [{ input: "A", accepted: "B" }], unresolved: [{ line: 2, text: "?" }], not_in_wcvp: ["X"], cn_only_resolved: 4, duplicates: 5 })]
    .map(h => [...h.matchAll(/<b[^>]*>([^<]*)<\/b><span>([^<]*)/g)].map(m => m[1] + m[2]));

  // the review page's own request helper
  const rsrc = fs.readFileSync(reviewJs, "utf8");
  const pick = re => { const m = rsrc.match(re); if (!m) throw new Error("not found: " + re); return m[0]; };
  const helper = [pick(/const HTTP_MSG = \{[\s\S]*?\};/), pick(/async function api\([\s\S]*?\r?\n\}\r?\n/),
                  pick(/function post\(.*\r?\n/)].join("\n") + "\nthis.rApi = api; this.rPost = post;";
  vm.runInContext("const state = { rec: '' };", sandbox);
  vm.runInContext(helper, sandbox, { filename: "review-helpers.js" });
  responder = () => ({ status: 200, body: JSON.stringify({ ok: false, error: "源文件不在批次文件夹内" }) });
  out.rSave = await sandbox.rPost("save", { "1": { choice: "skip" } }); out.rSaveCall = last();
  responder = () => ({ status: 200, body: "{}" });
  await sandbox.rApi("GET", "results.json"); out.rGetCall = last();
  responder = () => ({ status: 404, body: "not json" });
  try { await sandbox.rPost("apply", {}); } catch (e) { out.r404 = e.message; }
  responder = () => ({ status: 409, body: JSON.stringify({ error: { code: "BATCH_BUSY", message: "这个批次正在识别" } }) });
  try { await sandbox.rApi("POST", "/api/batches/x/export", { kind: "groups" }); } catch (e) { out.r409 = e.message; }
  // toasts leave 5-9 s timers behind; do not wait for them
  process.stdout.write(JSON.stringify(out), () => process.exit(0));
})().catch(e => { console.error(e && e.stack || e); process.exit(1); });
"""


@needs_node
def test_app_js_and_review_helpers_behave(tmp_path):
    harness = tmp_path / "harness.js"
    harness.write_text(NODE_HARNESS, encoding="utf-8")
    review_js = tmp_path / "review.js"
    review_js.write_text("\n".join(parse("review").scripts), encoding="utf-8")
    r = run_node(harness, str(UI / "app.js"), str(review_js))
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)

    # api(): X-PBI only on writes, JSON body, errors -> ApiError + toast
    assert out["get"] == {"a": 1}
    assert out["getCall"]["method"] == "GET" and "X-PBI" not in out["getCall"]["headers"]
    pc = out["postCall"]
    assert pc["method"] == "POST" and pc["headers"]["X-PBI"] == "1"
    assert pc["headers"]["Content-Type"] == "application/json" and json.loads(pc["body"]) == {"folder": "D:\\照片"}
    assert out["delCall"]["headers"]["X-PBI"] == "1" and out["delCall"]["body"] is None
    assert out["empty"] == {}
    assert out["err"] == {"status": 412, "code": "NO_KEY", "message": "还没有设置 key", "detail": "d", "api": True}
    assert out["errToasts"] == ["还没有设置 key"]
    assert out["quietCode"] == "NO_KEY" and out["quietToasts"] == []
    assert out["html500"] == {"code": "HTTP_500", "message": "程序内部错误，详情见日志"}
    assert out["offline"] == {"status": 0, "code": "OFFLINE"} and len(out["offlineToasts"]) == 1

    # upload(): raw bytes, URI-encoded X-Filename / extra headers, X-PBI
    up = out["upCall"]
    assert up["method"] == "POST" and up["url"] == "/api/checklists" and up["body"] == "<file>"
    assert up["headers"]["X-PBI"] == "1" and up["headers"]["Content-Type"] == "application/octet-stream"
    assert up["headers"]["X-Filename"] == "%E4%BA%91%E5%BC%80%E5%B1%B1%20%E5%90%8D%E5%BD%95.txt"
    assert up["headers"]["X-Name"] == "%E4%BA%91%E5%BC%80%E5%B1%B1%202021" and "X-Empty" not in up["headers"]

    # pollJob(): polls GET /api/jobs/{id} until the job ends; 404 rejects quietly
    assert out["poll"]["seen"] == ["running", "running", "done"] and out["poll"]["final"] == "done"
    assert out["poll"]["urls"] == ["/api/jobs/j%201"] * 3
    assert out["poll404"] == 404 and out["poll404Toasts"] == []

    # pickFolder(): POST /api/dialog/folder; null when cancelled or failing
    assert out["pick"] == "D:\\照片"
    assert out["pickCall"]["url"] == "/api/dialog/folder" and out["pickCall"]["headers"]["X-PBI"] == "1"
    assert json.loads(out["pickCall"]["body"]) == {"title": "选择照片文件夹", "initial": None}
    assert out["pickNull"] is None and out["pickErr"] is None

    assert out["strip"] == ["D:\\a b\\c", "D:\\x", "D:\\y", ""]
    # archive root: null = follow the first root, "" = none, a path = chosen
    assert out["archive"] == [None, None, "", "E:\\B", None, "F:\\C", "", None, None]
    assert "不设置" in out["archiveHtml"] and "（默认：第一个根目录）" not in out["archiveHtml"]
    assert out["fmt"] == ["512 MB", "2.0 GB", "不到 10 秒", "约 2 分 5 秒", "12,345", "—"]
    jh = out["jobHtml"]
    assert "识别 &lt;x&gt;" in jh and "23 / 61" in jh and "剩余 约 2 分 20 秒" in jh and "data-job-cancel" in jh
    assert "w1" in jh and "progress indet" not in jh         # the running stage has a total

    # import report: a number that is 0 is left out, except lines and species
    assert out["report"] == [["3行", "3个物种"], ["9行", "0个物种", "1异名 → 现行名", "1无法识别的行", "4只写中文名、已反查学名", "5重复", "1WCVP 里查不到"]]

    # review.html helper: X-PBI on POST, relative paths, 200 + ok:false passed through, readable errors
    assert out["rSave"] == {"ok": False, "error": "源文件不在批次文件夹内"}
    assert out["rSaveCall"]["url"] == "save" and out["rSaveCall"]["headers"]["X-PBI"] == "1"
    assert json.loads(out["rSaveCall"]["body"]) == {"1": {"choice": "skip"}}
    assert "X-PBI" not in out["rGetCall"]["headers"]
    assert out["r404"] == "找不到该批次或接口"
    assert out["r409"] == "这个批次正在识别"


# ---- served by the real server --------------------------------------------------------------------
def test_server_serves_every_page_and_asset(live_server):
    for name in PAGES[:-1]:
        status, headers, body = live_server.request("GET", f"/{name}.html", cookie=True, token=False)
        assert status == 200, name
        assert headers["content-type"].startswith("text/html")
        assert body == (UI / f"{name}.html").read_bytes()
        csp = headers.get("content-security-policy", "")
        assert "script-src 'self' 'unsafe-inline'" in csp and "style-src 'self' 'unsafe-inline'" in csp, csp
        assert "https://*.plantnet.org" in csp     # Pl@ntNet reference images on the review page
    status, _h, body = live_server.request("GET", "/", cookie=True, token=False)
    assert status == 200 and body == (UI / "index.html").read_bytes()
    for name, ctype in (("app.js", "javascript"), ("app.css", "text/css")):
        status, headers, body = live_server.request("GET", f"/static/{name}", cookie=True, token=False)
        assert status == 200 and ctype in headers["content-type"], (name, headers.get("content-type"))
        assert body == (UI / name).read_bytes()
    status, _h, _b = live_server.request("GET", "/static/app.js", token=False)
    assert status == 401                                        # no session, no assets


def test_server_serves_review_page_with_old_results(live_server):
    """The ported review page against C's routes, on a copy of a real old run in tmp_path."""
    ctx = live_server.ctx
    if not ctx.batches:
        pytest.skip("BatchStore is not available")
    bid = "2021-8-30-a1b2c3"
    d = ctx.batches.dir(bid)
    (d / "thumbs").mkdir(parents=True)
    shutil.copyfile(FIXTURES / "results.json", d / "results.json")
    results = json.loads((d / "results.json").read_text(encoding="utf-8"))
    thumb = results["groups"][0]["photos"][0]["thumb"].split("/")[-1]
    from PIL import Image
    Image.new("RGB", (40, 30), (80, 120, 90)).save(d / "thumbs" / thumb, "JPEG")

    status, headers, body = live_server.request("GET", f"/b/{bid}/", cookie=True, token=False)
    assert status == 200 and headers["content-type"].startswith("text/html")
    assert body == (UI / "review.html").read_bytes()
    status, _h, body = live_server.request("GET", f"/b/{bid}/results.json", cookie=True, token=False)
    assert status == 200 and json.loads(body)["groups"][0]["id"] == results["groups"][0]["id"]
    status, _h, _b = live_server.request("GET", f"/b/{bid}/decisions.json", cookie=True, token=False)
    assert status == 404                                        # the page starts with empty decisions
    status, headers, _b = live_server.request("GET", f"/b/{bid}/thumbs/{thumb}", cookie=True, token=False)
    assert status == 200 and headers["content-type"] == "image/jpeg"

    # writes need X-PBI (the review page's helper sends it); the old 200 + {"ok"} contract
    page_decisions = {"1": {"choice": "skip", "exclude": []}}
    status, _h, _b = live_server.request("POST", f"/b/{bid}/save", page_decisions, cookie=True, token=False)
    assert status == 403
    status, _h, body = live_server.request("POST", f"/b/{bid}/save", page_decisions,
                                           {"X-PBI": "1", "Origin": live_server.base}, cookie=True, token=False)
    assert status == 200
    reply = json.loads(body)
    assert reply["ok"] is True and reply["decisions"]["1"]["choice"] == "skip"
    assert json.loads((d / "decisions.json").read_text(encoding="utf-8"))["1"]["choice"] == "skip"
    status, _h, body = live_server.request("POST", f"/b/{bid}/undo", {"gid": 999999},
                                           {"X-PBI": "1"}, cookie=True, token=False)
    assert status == 200 and json.loads(body)["ok"] is False


# ---- the development mock backend -----------------------------------------------------------------
def test_mock_server_serves_pages_and_degrades(tmp_path):
    """tests/ui_mock_server.py (for working on the pages without the real modules) stays usable."""
    import http.client
    import ui_mock_server

    def req(srv, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
        try:
            h = dict(headers or {})
            data = None
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                h["Content-Type"] = "application/json"
            conn.request(method, path, body=data, headers=h)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    for fail in ("", "api"):
        srv = ui_mock_server.make_server(0, fail=fail)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            for name in PAGES[:-1]:
                assert req(srv, "GET", f"/{name}.html")[0] == 200
            assert req(srv, "GET", "/static/app.js")[0] == 200
            assert req(srv, "GET", f"/b/{ui_mock_server.BATCH_A}/")[0] == 200
            status, body = req(srv, "GET", f"/b/{ui_mock_server.BATCH_A}/results.json")
            assert status == 200 and json.loads(body)["groups"]
            assert req(srv, "POST", "/api/heartbeat", {})[0] == 403          # X-PBI required, as in the server
            status, body = req(srv, "GET", "/api/status")
            if fail:
                assert status == 500 and json.loads(body)["error"]["message"]
            else:
                assert status == 200 and json.loads(body)["app"] == "FloraSort"
                status, body = req(srv, "PUT", "/api/library", {"roots": ["D:\\A"], "exclude": [], "archive_root": None},
                                   {"X-PBI": "1"})
                assert status == 200 and json.loads(body)["archive_root"] == "D:\\A"
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":                                       # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))


def test_no_placeholders_left_in_the_ui():
    for f in UI.iterdir():
        if f.suffix in (".html", ".js", ".css"):
            assert "@@" not in f.read_text(encoding="utf-8"), f.name


def test_settings_sections_follow_the_table_of_contents():
    src = page_text("settings")
    toc = re.findall(r'href="#(\w+)"', src[src.index('<nav class="toc">'):src.index("</nav>")])
    assert toc == re.findall(r'<section class="card[^"]*" id="(\w+)"', src)
    assert toc[:4] == ["keys", "identify", "bioclip", "llm"]


FORM_HARNESS = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = name => { const i = src.indexOf("function " + name + "("); return src.slice(i, src.indexOf("\n}\n", i) + 3); };
const PBI = { stripQuotes: x => x }, DEFAULTS = { grouping: { level: "normal", gap_s: 300, max_n: 30 } };
const toasts = [], toast = t => toasts.push(t);
let S, dom;
const $ = q => dom[q] || (q.startsWith("input[name=") ? dom.radios[/name=(\w+)/.exec(q)[1]].find(r => r.checked) : { value: "", hidden: true });
const $$ = q => dom.radios[/name=(\w+)/.exec(q)[1]];
const segValue = name => ($(`input[name=${name}]:checked`) || {}).value;
eval(src.slice(src.indexOf("const onlyGrouped"), src.indexOf("function countsHtml(")).replaceAll("const ", "globalThis.") + cut("optsFromSettings") + cut("formBody") + "globalThis.formBody = formBody; globalThis.opts = optsFromSettings;");
const radios = (values, on, usable) => values.map(v => ({ value: v, checked: v === on, disabled: v !== values.at(-1) && !usable }));
const out = [];
for (const [usable, batch] of [[false, true], [true, true], [false, false]]) {
  const old = { batch_id: "b1", settings: { project: "all", botclip_mode: "fallback", use_bioclip: true, layer_id: "L1" } };
  S = { cfg: {}, editing: null, batches: batch ? [old] : [] };
  dom = { "#useBaidu": { checked: false, disabled: !usable }, "#useBioclip": { checked: false, disabled: !usable }, "#layer": { value: "" }, "#checklist": { value: "" },
          "#refreshField": { hidden: false }, "#refresh": { checked: true },
          radios: { mode: radios(["group", "identify"], "identify", true), project: radios(["k-china", "all", "none"], usable ? "k-china" : "none", usable),
                    botclip: radios(["fallback", "off"], "off", usable), llm: radios(["all", "off"], "off", true) } };
  const b = formBody({ folder: "D:\\x", batch_id: "b1" });
  out.push(b && [b.project, b.botclip_mode, b.use_bioclip, b.layer_id]);
  if (!usable && batch) {           // with nothing usable the form refuses; with BioCLIP it goes on
    dom["#useBioclip"] = { checked: true, disabled: false };
    const c = formBody({ folder: "D:\\x", batch_id: "b1" });
    out.push([c.project, c.botclip_mode, c.use_bioclip, c.layer_id]);
  }
  if (!usable && !batch) {          // 仅分组 needs nothing
    dom.radios.mode = radios(["group", "identify"], "group", true); const c = formBody({ folder: "D:\\x" });
    out.push([c.group_only, c.refresh]);
  }
}
S = { cfg: { plantnet: { project: "all" }, botai: { clip_mode: "fallback" }, llm: { mode: "uncertain" }, baidu: { enabled: true } } };
const kept = s => { const o = opts(s); return [o.group_only, o.project, o.botclip_mode, o.llm_mode, o.use_baidu, o.use_bioclip, o.checklist_id]; };
const s = { group_only: true, project: "none", botclip_mode: "off", llm_mode: "off", use_baidu: false, use_bioclip: false, checklist_id: "c" };
const settings = [kept(s), kept({ ...s, sources: ["plantnet"] }), kept({}), [onlyGrouped(s), onlyGrouped({ ...s, sources: ["baidu"] }), verbOf(s), verbOf(undefined)]];
console.log(JSON.stringify({ out, settings, toasts }));
"""


@needs_node
def test_batch_form_keeps_what_the_user_cannot_choose_now(tmp_path):
    """A missing key or model switches the options off by itself; an existing batch keeps its own."""
    harness = tmp_path / "form.js"
    harness.write_text(FORM_HARNESS, encoding="utf-8")
    r = run_node(harness, str(UI / "index.html"))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["out"] == [None,                                     # nothing to identify with
                          ["all", "fallback", True, None],          # no keys: the batch's own flora and mode stay
                          ["k-china", "off", False, None],          # everything usable: what the form says
                          None, [True, False]]                      # 仅分组: nobody is asked, nothing identified again
    assert len(got["toasts"]) == 2 and "仅分组" in got["toasts"][0]
    new, mixed, none, words = got["settings"]
    assert new == [True, "all", "fallback", "uncertain", True, False, "c"]      # was never identified: how to do it is up to the settings
    assert mixed == [True, "none", "off", "off", False, False, "c"] and none[0] is False
    assert words == [True, False, "分组", "识别"]


REVIEW_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const dom = {}, kept = [], toasts = [], statuses = [], sent = [], asked = [], out = {};
const el = () => ({ textContent: "", innerHTML: "", hidden: false, disabled: false, classList: { on: new Set(), toggle(c, v) { v ? this.on.add(c) : this.on.delete(c); } } });
const $ = q => dom[q] ||= el();
const window = { scrollTo() {} }, esc = String, document = { querySelector: () => null }, CSS = { escape: String };
let yes = true;
const confirm = t => { asked.push(t); return yes; }, toast = (t, o) => toasts.push([t, !!(o && o.error)]);
const keep = (t, key) => { unkeep(key); kept.push([key, t]); }, unkeep = key => { for (let i = kept.length; i--;) if (kept[i][0] === key) kept.splice(i, 1); }, isKept = key => kept.some(x => x[0] === key);
let timers = [], answer = {};
const setTimeout = (f, ms) => { timers.push(ms); return timers.length; }, clearTimeout = () => {};
const state = { filter: "unchosen", dec: {}, data: { groups: [1, 2, 3, 4].map(id => ({ id, candidates: [], photos: [{ path: "p" + id }] })) } };
const livePhotos = g => g.photos, isGone = g => false, pendingOf = g => state.waits?.includes(g.id) ? ["llm"] : [], asidePhotos = () => state.aside || [], photosChanged = () => false, lookedUp = async () => {}, safeRender = () => {}, render = () => {}, renderBanner = () => { out.banners = (out.banners || 0) + 1; }, normP = p => p, takeServer = () => {}, OWNED = ["applied", "moved", "added", "gone"], location = { href: "" }, renderAfter = () => {}, reloadDecision = async () => {};
let position; const sendPosition = () => position;
const filled = [], fillCn = id => { if (!state.dec[id].cn && state.dec[id].choice !== "skip") filled.push(id); }, applying = new Set(), names = { jobs: new Map(), need: new Set(), why: new Map(), old: new Map() }, asked2 = [], findSpecies = id => asked2.push(id), leaf = x => x, showGroup = () => {}, renderMeta = () => {};
const setStatus = s => { statuses.push($("#moveChosen").textContent); $("#status").textContent = s; };
const post = async (what, body, extra) => { sent.push([what, JSON.parse(JSON.stringify(body)), extra]); if (what === "save" && answer.save) throw new Error(answer.save); if (what === "save") { answer.during && answer.during(); return { ok: true, decisions: {} }; }
  if (what === "assign") return answer.assign(body);
  if (what === "target") return { ok: true, folder: `${body.decision.sci} ${body.decision.cn || ""}`.trim(), stay: false };
  if (what === "undo") return answer.undo ? { ok: false, error: answer.undo } : { ok: true, decision: { choice: "cand:0", sci: "Ficus hirta" } };
  return answer.apply[body.gid] ? { ok: false, error: answer.apply[body.gid] } : { ok: true, decision: { ...body.decision, applied: "now", moved: [["a", "b"]] } }; };
eval([cut("const lacksSpecies = ", "\n"), "const speciesAwaited = id => !!state.dec[id].awaited;", cut("function canApply("), cut("function visible("), cut("const llmDoubts = ", "\n"), cut("const highToTake = ", "\n"), cut("const byHand = ", "\n"), cut("const CJK = ", ", ").replace(/, $/, ";"), cut("function doneText("), cut("const FILTERS = ", "\n"), cut("function showCounts("),
      cut("async function undoGroup("), "let photoBusy = false;", cut("async function photoAction("), cut("const notIn = ", "\n"), cut("function noteInto("), cut("async function assignPhotos("), cut("function openChoices("), cut("const tooBig = ", "\n"), cut("function saveLeaving("), cut('let closing = "";'), cut("async function leave("), cut("async function save("), cut("async function applyGroup("), cut("async function applyNow("),
      "let failed = [];", cut("function showFailed("), cut('$("#moveChosen").onclick', "\n};\n"), cut("async function moveChosen(")].join("\n")
     + "\nObject.assign(globalThis, { visible, save, showCounts, applyGroup, undoGroup, photoAction, assignPhotos, doneText, tooBig, saveLeaving, leave, beforeClose });");
const chips = () => ["todo", "unchosen", "低", "pending", "moved", "aside"].map(f => $(`.filter[data-f="${f}"]`).textContent), buttons = () => ["#acceptHigh", "#moveChosen"].map(q => [$(q).textContent, $(q).disabled]);
(async () => {
  const pickd = { 1: undefined, 2: { choice: "other", sci: "", cn: "" }, 3: { choice: "other", sci: "Ficus sp.", cn: "" }, 4: { choice: "cand:0", sci: "Ficus hirta" } };
  for (const [k, d] of Object.entries(pickd)) if (d) state.dec[k] = d;
  out.unchosen = state.data.groups.filter(g => visible(g, "unchosen")).map(g => g.id);

  Object.assign(state, { dirty: true, rev: 1 }); answer = { save: "磁盘已满" };
  showCounts(); out.unsaved = [$("#status").textContent, $("#save").hidden];
  out.failed = [await save(), state.dirty, $("#status").textContent, $("#status").classList.on.has("bad"), $("#save").hidden, timers.at(-1)];
  showCounts(); out.stays = $("#status").textContent;
  answer = {};
  out.saved = [await save(), state.dirty, $("#status").textContent, $("#status").classList.on.has("bad"), $("#save").hidden];
  Object.assign(state, { dirty: true }); answer = { during: () => { state.rev++; } };
  out.during = [await save(), state.dirty];

  state.dirty = false; statuses.length = 0;
  for (const g of state.data.groups) state.dec[g.id] = { choice: "cand:0", sci: "Ficus hirta" };
  answer = { apply: { 1: "打不开", 3: "打不开", 4: "被占用" } };
  await $("#moveChosen").onclick();
  out.move = { kept: kept.splice(0), toasts: toasts.splice(0), progress: [...new Set(statuses.filter(s => s.startsWith("正在移动")))], last: [$("#status").textContent, $("#moveChosen").textContent], list: $("#failed").innerHTML };
  answer = { apply: {} };
  await applyGroup(3, false);                       // one of them by its own button: it leaves the list
  out.left = $("#failed").innerHTML;
  await $("#moveChosen").onclick();
  out.again = { toasts: toasts.splice(0), list: $("#failed").innerHTML };

  for (const g of state.data.groups) state.dec[g.id] = { choice: "cand:0", sci: "Ficus hirta" };
  answer = { apply: {} };                           // clicked twice, and #4 moved by its own button while it runs
  await Promise.all([$("#moveChosen").onclick(), $("#moveChosen").onclick(), applyGroup(4, false)]);
  out.twice = { toasts: toasts.splice(0), list: $("#failed").innerHTML, moved: state.data.groups.filter(g => state.dec[g.id].applied).length };

  // one group that cannot be moved: the reason stays, also when something else goes wrong, until it has worked
  for (const g of state.data.groups) state.dec[g.id] = { choice: "cand:0", sci: "Ficus hirta" };
  answer = { apply: { 1: "打不开", 2: "被占用" } };
  await applyGroup(1, false); await applyGroup(2, false); await applyGroup(1, false); await photoAction(async () => ({ ok: false, error: "被占用" }), "移出 a.jpg 时出错");
  out.kept = kept.map(x => x[1]);
  answer = { apply: {} }; await applyGroup(1, false); await photoAction(async () => ({ ok: true }), "移出 a.jpg 时出错"); out.keptLeft = kept.map(x => x[1]);
  answer = { undo: "文件夹打不开" }; await undoGroup(2); out.undoFailed = kept.map(x => x[1]); toasts.length = 0;
  answer = {}; state.dec[2] = { applied: "now", moved: [["a", "b"]] }; await undoGroup(2); state.dec[3] = { applied: "now", in_place: ["a"] }; await undoGroup(3); out.undone = [toasts.splice(0).map(x => x[0]), kept.length];

  // the banner is counted again after a move and after an undo
  const counted = async f => { const n = out.banners || 0; await f(); return (out.banners || 0) - n; };
  state.dec[1] = { choice: "cand:0", sci: "Ficus hirta" }; answer = { apply: {} };
  out.banner = [await counted(() => applyGroup(1, false)), await counted(() => undoGroup(1))]; toasts.length = 0;

  // photos into a group: a message is about these photos, and goes once they are in
  kept.length = 0; state.sel = new Set(); const ok = { ok: true, decision: {} }, refused = { ok: false, error: "被占用" };
  answer = { assign: () => refused }; await assignPhotos(8, ["a"]); answer = { assign: b => ({ ...ok, done: 1 }) }; await assignPhotos(8, ["b"]); out.intoOther = kept.map(x => x[1]);
  await assignPhotos(8, ["a"]); out.intoSame = kept.map(x => x[1]);
  answer = { assign: () => ({ ...ok, done: 1, error: "被占用" }) }; await assignPhotos(9, ["a", "b", "c"]); out.intoPart = kept.map(x => x[1]);
  out.intoToast = toasts.splice(0).map(x => x[0]).at(-1);
  answer = { assign: b => ({ ...ok, done: b.paths.length }) }; await assignPhotos(9, ["b"]); out.intoRest = [kept.map(x => x[1])]; await assignPhotos(9, ["c"]); out.intoRest.push(kept.length);
  answer = { assign: () => refused }; await assignPhotos(8, ["d", "e"]); await assignPhotos(9, ["d"]); answer = { assign: b => ({ ...ok, done: b.paths.length }) };
  await assignPhotos(7, ["d"]); out.intoAny = kept.map(x => x[1]); kept.length = 0;                             // it is in another group now; the user closes the message
  answer = { assign: () => refused }; await assignPhotos(8, ["f"]); out.intoClosed = kept.map(x => x[1]); kept.length = toasts.length = 0;

  // the numbers stand on the filters and the buttons
  const conf = ["高", "高", "低", "中"];
  state.data.groups.forEach((g, i) => { g.confidence = conf[i]; g.candidates = [{ sci: "Ficus hirta" }]; });
  state.dec = { 1: { applied: "now" }, 3: { choice: "cand:0", sci: "Ficus hirta" } }; state.waits = [3]; state.aside = [{}, {}]; showCounts(); out.counts = [chips(), buttons()];
  state.dec = {}; for (const g of state.data.groups) state.dec[g.id] = { applied: "now" }; state.waits = []; state.aside = []; showCounts(); out.none = [chips(), buttons()];
  out.done = [doneText()]; state.aside = [{}, {}]; state.data.incomplete = true; out.done.push(doneText()); state.data.incomplete = false; state.aside = [];

  // leaving: saved first; only when that fails there is a question
  state.dec = { 1: { applied: "now", moved: [["a", "b"]], choice: "cand:0" }, 2: { choice: "other", sci: "Ficus sp.", target: "x", added: ["x"], gone: false } }; Object.assign(state, { dirty: true, rev: 90 }); sent.length = asked.length = 0;
  await leave("/"); out.away = [location.href, sent.map(x => x[0]), asked.length];
  Object.assign(state, { dirty: true, rev: 91, leaving: false }); location.href = ""; answer = { save: "磁盘已满" }; yes = false; await leave("/"); out.stayed = [location.href, asked.splice(0)];
  yes = true; await leave("/"); out.leftAnyway = location.href;
  answer = {}; state.saveError = ""; sent.length = 0; saveLeaving(); saveLeaving(); out.closing = sent.splice(0);        // twice: hidden, then unloaded
  state.dirty = false; state.rev++; saveLeaving(); out.nothingNew = sent.length;
  state.dec[3] = { choice: "other", sci: "x".repeat(70000) }; Object.assign(state, { dirty: true }); state.rev++; saveLeaving(); out.big = [tooBig(), sent[0][2]];

  // the program's own window: it asks until everything is saved, or is told why it cannot be
  const ask = async () => { const said = [beforeClose(true)]; for (let i = 0; i < 50 && said.at(-1) === null; i++) { await new Promise(r => setImmediate(r)); said.push(beforeClose()); } return [said[0], said.at(-1)]; };
  Object.assign(state, { dirty: false, saveError: "" }); sent.length = 0; answer = {}; out.window = [[...await ask(), sent.length]];
  let again = 1; Object.assign(state, { dirty: true, rev: 200 }); answer = { during: () => { if (again--) state.rev++; } }; out.window.push([...await ask(), sent.length, state.dirty]);      // chosen while it is saved
  Object.assign(state, { dirty: true }); answer = { save: "磁盘已满" }; out.window.push(await ask()); answer = {}; out.window.push([...await ask(), state.dirty]);
  position = Promise.resolve(); out.window.push(await ask()); position = undefined;

  // what lacks a name is said before many groups are moved, and before one is
  state.dec = { 1: { choice: "cand:0", sci: "Ficus hirta", cn: "粗叶榕" }, 2: { choice: "cand:0", sci: "Ficus hirta", cn: "" }, 3: { choice: "other", sci: "", cn: "血桐" }, 4: { choice: "skip" } };
  yes = false; asked.length = filled.length = 0; await $("#moveChosen").onclick(); await applyGroup(2); out.filled = filled.slice(); state.dec[2].cn = "粗叶榕"; await applyGroup(2); out.lacking = asked.splice(0); names.why.set("3", "没有查到“血桐”的学名，请接着写上"); await $("#moveChosen").onclick(); asked.length = 0; out.species = asked2; yes = true;
  for (const id of [1, 2]) state.dec[id] = {}; toasts.length = 0; showCounts(); out.noneYet = [$("#moveChosen").disabled, $("#moveChosen").textContent]; await $("#moveChosen").onclick(); out.noneYet.push(toasts.splice(0), asked.length); delete state.dec[3]; showCounts(); out.noneYet.push($("#moveChosen").disabled);

  // 仅分组: no confidence, so nothing about it
  state.data.groups.forEach(g => { g.confidence = ""; }); showCounts(); out.byHand = [$("#acceptHigh").hidden, $('.filter[data-f="低"]').hidden];
  state.data.groups[0].confidence = "高"; showCounts(); out.byHand.push($("#acceptHigh").hidden);

  const high = llm => { Object.assign(state.data.groups[0], { status: { llm: "done" }, llm }); delete state.dec[1]; showCounts(); return $("#acceptHigh").textContent; };
  out.high = [high({ agree: true }), high({ dissent: true }), high({ none: true }), high({ no_plant: true })];

  state.data = null; answer = { during: () => { out.wrote = true; } };
  saveLeaving(); out.nothingLoaded = [await save(), !!out.wrote];  // saving would replace the choices on disk by none
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_review_page_saving_moving_and_unchosen(tmp_path):
    js = tmp_path / "review.js"
    js.write_text(REVIEW_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "review.html"))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["unchosen"] == [1, 2]                        # “其他” without a name is still to be done
    # a save that fails stays in sight, with a button and a new try after 10 s
    assert got["unsaved"] == ["未保存", True]              # the button is only there after a failure
    assert got["failed"] == [False, True, "保存失败：磁盘已满", True, False, 10000] and got["stays"] == "保存失败：磁盘已满"
    assert got["saved"] == [True, False, "已保存", False, True]
    assert got["during"] == [True, True]                    # a choice made while it was being saved is not lost
    # many groups: no message for each, one list by reason
    m = got["move"]
    assert m["kept"] == [] and m["progress"] == [f"正在移动 {i}/4" for i in (1, 2, 3, 4)] and m["last"] == ["已保存", "移动已选 3"]
    assert m["toasts"] == [["已移动 1 组（1 张），可在“已移动”里撤销；3 组没有移动，原因见页面上方", True]]
    assert "3 组没有移动" in m["list"] and m["list"].count("<li>") == 2 and m["list"].count("打不开") == 1
    assert "2 组没有移动" in got["left"] and "#3" not in got["left"]
    assert got["again"] == {"toasts": [["已移动 2 组（2 张），可在“已移动”里撤销", False]], "list": ""}
    assert got["twice"] == {"toasts": [["已移动 3 组（3 张），可在“已移动”里撤销", False]], "list": "", "moved": 4}
    assert got["nothingLoaded"] == [False, False]
    many, one, named = got["lacking"]
    assert got["species"] == [3]                           # once more, but not when it is known that there is none
    assert got["noneYet"] == [False, "移动已选", [["1 组（#3）还没有学名，没有可以移动的组", True]], 0, True]
    assert "把已选好的 2 组" in many and "1 组（#2）没有中文名，新建的文件夹只有学名" in many and "1 组（#3）还没有学名，这次不移动" in many
    assert "没有中文名" in one and "没有中文名" not in named and got["filled"] == [2, 2]          # looked up once more before
    assert got["byHand"] == [True, True, False]
    # failures of single actions: none covers another one, the same one is there once, it goes when the action has worked
    assert got["kept"] == ["#2 移动失败：被占用", "#1 移动失败：打不开", "移出 a.jpg 时出错：被占用"] and got["keptLeft"] == ["#2 移动失败：被占用"]
    assert got["undoFailed"] == ["撤销 #2 时出错：文件夹打不开"]
    assert got["undone"] == [["已撤销 #2，照片已放回原文件夹", "已撤销 #3 的确认"], 0]
    assert got["banner"] == [1, 1]                         # a moved group waits for nothing: the banner is counted again
    assert got["intoOther"] == ["a 没有归入 #8：被占用"] and got["intoSame"] == []
    assert got["intoPart"] == ["2 张照片没有归入 #9：被占用"] and got["intoToast"] == "已把 a 归入 #9"
    assert got["intoRest"] == [["c 没有归入 #9：被占用"], 0]       # one by one
    assert got["intoAny"] == ["e 没有归入 #8：被占用"] and got["intoClosed"] == ["f 没有归入 #8：被占用"]
    # the numbers
    assert got["counts"] == [["待处理 3", "未选 2", "低置信 1", "待补跑 1", "已移动 1", "未分组 2 张"], [["采纳高置信 1", False], ["移动已选 1", False]]]
    assert got["none"] == [["待处理 0", "未选 0", "低置信 0", "待补跑 0", "已移动 4", "未分组"], [["采纳高置信", True], ["移动已选", True]]]
    assert got["high"] == ["采纳高置信 1"] + ["采纳高置信"] * 3              # not where the LLM saw something else
    assert got["done"] == ["没有待处理的组了。", "没有待处理的组了。还有 2 张未分组的照片。识别还没有完成，新结果会自动载入。"]
    # leaving the page
    assert got["away"] == ["/", ["save"], 0]
    assert got["stayed"] == ["", ["最近的选择没有保存成功：磁盘已满\n\n仍然离开？"]] and got["leftAnyway"] == "/"
    # the window is closed: one small request that outlives the page, without what only the server decides
    assert got["closing"] == [["save", {"2": {"choice": "other", "sci": "Ficus sp."}}, {"keepalive": True}]] and got["nothingNew"] == 0
    assert got["big"] == [True, {"keepalive": False}]
    assert got["window"] == [["", "", 0], [None, "", 2, False], [None, "磁盘已满"], [None, "", False], [None, ""]]


LOAD_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
let state, errors, asked, answers;
const $ = () => ({}), HTTP_MSG = {}, normalize = d => d, showLoadError = m => errors.push(m), remapChoices = () => false;
const renderMeta = () => {}, renderBanner = () => {}, safeRender = () => {}, resume = async () => {}, findJob = () => {}, markDirty = () => {};
const fetch = async url => { asked.push(url); const [record, body, status = 200] = answers.shift();
  return { ok: status === 200, status, headers: { get: () => record }, json: async () => body }; };
eval(cut("async function loadOnce(") + "globalThis.loadOnce = loadOnce;");
const run = async list => { state = { dec: {}, rec: "" }; errors = []; asked = []; answers = list; await loadOnce(); return [state.loaded ? [state.data.name, state.dec, state.rec] : null, errors, asked.length]; };
const old = { name: "old", groups: [] }, now = { name: "new", groups: [] };
(async () => console.log(JSON.stringify([
  await run([["", old], ["", { 1: "x" }]]),
  await run([[null, old], [null, {}, 404]]),                              // none yet
  await run([["", old], ["r2", { 1: "y" }], ["r2", now], ["r2", { 1: "y" }]]),    // replaced between the two
  await run([["r2", now], ["r2", {}, 404]]),
  await run(Array.from({ length: 8 }, (_, i) => [i % 2 ? "r2" : "", old])),       // never fits: no endless loop
])))();
"""


@needs_node
def test_review_page_shows_one_record_only(tmp_path):
    """results.json of one record and decisions.json of another: read again, never shown together."""
    js = tmp_path / "load.js"
    js.write_text(LOAD_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "review.html"))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        [["old", {"1": "x"}, ""], [], 2], [["old", {}, ""], [], 2], [["new", {"1": "y"}, "r2"], [], 4],
        [["new", {}, "r2"], [], 2], [None, ["暂时读不到已保存的审核决定"], 8]]


@needs_node
def test_review_page_reads_pasted_names(tmp_path):
    text = page_text("review")
    a = text.index("function readName(text) {")
    code = text[a:text.index("\n}\n", a) + 3]
    cases = {"马缨丹 Lantana camara L.": ["Lantana camara", "马缨丹"], "lantana camara（马缨丹）": ["Lantana camara", "马缨丹"],
             "LANTANA CAMARA": ["Lantana camara", ""], "Platanus × hispanica 二球悬铃木": ["Platanus × hispanica", "二球悬铃木"],
             "Ficus hirta Vahl": ["Ficus hirta Vahl", ""], "Ficus hirta Vahl 粗叶榕": ["Ficus hirta", "粗叶榕"],
             "Rubus sp. 1": ["Rubus sp. 1", ""], "Rubus sp. 2 悬钩子": ["Rubus sp. 2", "悬钩子"], "Rosa chinensis 'Old Blush'": ["Rosa chinensis 'Old Blush'", ""],
             "白花鬼针草 Bidens pilosa L. var. radiata Sch.-Bip.": ["Bidens pilosa var. radiata", "白花鬼针草"],
             "网脉崖豆藤 Millettia reticulata Benth. f. ex Hook.": ["Millettia reticulata", "网脉崖豆藤"], "Rosa chinensis var. spontanea 单瓣月季花": ["Rosa chinensis var. spontanea", "单瓣月季花"],
             "粗叶榕": ["", "粗叶榕"], "Ficus": ["Ficus", ""], "Ficus sp.": ["Ficus sp.", ""], "茜树、越南香楠": ["", "茜树"], "": ["", ""],
             "× Fatshedera lizei": ["× Fatshedera lizei", ""]}
    js = tmp_path / "names.js"
    js.write_text(code + f"\nconst c = {json.dumps(list(cases), ensure_ascii=False)};\nconsole.log(JSON.stringify(c.map(x => {{ const r = readName(x); return [r.sci, r.cn]; }})));", encoding="utf-8")
    out = subprocess.run(["node", str(js)], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert json.loads(out.stdout) == list(cases.values()), out.stderr


BAIDU_HARNESS = r"""
const fs = require("fs"), path = require("path");
const page = n => fs.readFileSync(path.join(process.argv[2], n), "utf8").replace(/\r\n/g, "\n");
const cutter = src => (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const out = {}, esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
// ---- the batch form
const form = cutter(page("index.html"));
let S, dom; const toasts = [], toast = t => toasts.push(t);
let PBI = { stripQuotes: x => x, status: {} }; const DEFAULTS = { grouping: { level: "normal", gap_s: 300, max_n: 30 } };
let $ = q => dom[q] || (q.startsWith("input[name=") ? dom.radios[/name=(\w+)/.exec(q)[1]].find(r => r.checked) : { value: "", hidden: true });
let $$ = q => dom.radios[/name=(\w+)/.exec(q)[1]];
const segValue = name => ($(`input[name=${name}]:checked`) || {}).value;
eval(form("const onlyGrouped", "\n").replace("const ", "globalThis.") + form("function optsFromSettings(") + form("function formBody(") + "globalThis.formBody = formBody; globalThis.opts = optsFromSettings;");
const body = (hidden, checked, settings, cfg = {}, project = "k-china") => {
  S = { cfg, editing: settings ? { batch_id: "b", settings } : null, batches: [] };
  dom = { "#useBaidu": { checked, disabled: hidden }, "#useBioclip": { checked: false }, "#layer": { value: "" }, "#checklist": { value: "" },
          radios: { mode: [{ value: "identify", checked: true }], project: [{ value: project, checked: true }], botclip: [{ value: "off", checked: true }], llm: [{ value: "off", checked: true }] } };
  const b = formBody({ folder: "x" }); return b && b.use_baidu; };
out.form = [body(false, true, null), body(false, false, null), body(true, true, null), body(true, true, null, { baidu: { enabled: false } }),
            body(true, true, { use_baidu: false }), body(false, true, { use_baidu: false }), body(false, true, null, {}, "none"), body(false, false, null, {}, "none"), body(true, true, null, {}, "none")];
out.toasts = toasts;
// ---- what a batch waits for
const list = page("index.html"), src = list.slice(list.indexOf("const SRC_ZH = "), list.indexOf("// the buttons depend on"));
eval(src + "globalThis.retryState = retryState; globalThis.pendingText = pendingText; globalThis.waitsOf = waitsOf;" + form("function retryHtml(") + "globalThis.retryHtml = retryHtml;");
const b = { pending: { plantnet: 3, baidu: 2 }, pending_by: { "plantnet": 1, "plantnet,baidu": 2 }, settings: {} };
PBI.status = { plantnet: { configured: true, remaining: 0, reset: "明天 08:00" }, baidu: { configured: true } };
out.retry = [retryState(b), pendingText(b.pending)];
out.button = [retryHtml(b, false), (PBI.status.baidu.refused = "2026-12-24T10:00:00", retryHtml(b, false)), retryHtml(b, true), retryHtml({ ...b, settings: { use_baidu: false } }, false)];
PBI.status.baidu.configured = false; out.noKey = [retryState(b), waitsOf(b), waitsOf({ pending: { baidu: 2 }, pending_by: { baidu: 2 } }).groups];
PBI.status.baidu.configured = true; out.switchedOff = [retryState({ ...b, settings: { use_baidu: false } }), waitsOf({ ...b, settings: { use_baidu: false } }).groups, waitsOf(b).groups];
// ---- the review page
const rev = cutter(page("review.html"));
eval(rev("const SRC_ZH = ", "\n") .replace("const SRC_ZH", "globalThis.SRC_ZH") + rev("function noLatinHtml(") + rev("function errorsHtml(") + "globalThis.noLatinHtml = noLatinHtml; globalThis.errorsHtml = errorsHtml;");
const state = { dec: {}, data: { settings: {} }, baidu: undefined }, isGone = () => false;
eval(rev("const baiduOff = ", "\n").replace("const baiduOff", "globalThis.baiduOff") + rev("function pendingOf(") + "globalThis.pendingOf = pendingOf;");
const waits = { id: 1, status: { plantnet: "pending", baidu: "pending" }, errors: { baidu: "百度的识别次数已用完" } };
out.off = [pendingOf(waits), (state.baidu = { configured: false }, pendingOf(waits)), errorsHtml(waits), (state.baidu = { configured: true }, state.data.settings.use_baidu = false, pendingOf(waits)), errorsHtml(waits)];
state.data.settings = {}; out.off.push(errorsHtml(waits) !== "");
state.data.settings = {}; state.baidu = { configured: true, enabled: false }; out.oldOff = pendingOf(waits); state.data.settings = { use_baidu: true }; out.oldOn = pendingOf(waits);
out.noLatin = [noLatinHtml({}), noLatinHtml({ baidu: { no_latin: [["怪<b>名", 0.62], ["又一个", 0.05]] } })];
out.errors = errorsHtml({ errors: { baidu: "百度的识别次数已用完（服务器回复：<x>）" } }) + errorsHtml({ errors: { baidu: "读取照片失败" } }) + errorsHtml({ errors: {} });
console.log(JSON.stringify(out));
"""


@needs_node
def test_baidu_in_the_pages(tmp_path):
    js = tmp_path / "baidu.js"
    js.write_text(BAIDU_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    # keys set: what the box says; no keys (the box is off): what the batch has, else the setting, so that it counts later
    assert got["form"] == [True, False, True, False, False, True, True, None, None]
    assert got["toasts"] == ["请至少开一个识别来源：Pl@ntNet、BioCLIP、百度或 Bot.CLIP。如果都不使用，请在“方式”里选择“仅分组”"] * 2
    state, text = got["retry"]
    assert state["can"] == ["baidu"] and state["groups"] == 2 and text == "Pl@ntNet 3 组，百度 2 组"
    # without keys, or switched off for the batch, nothing waits for it: Pl@ntNet can be retried alone
    assert got["noKey"][0]["can"] == [] and "百度" not in got["noKey"][0]["why"] and got["noKey"][1]["groups"] == 3 and "baidu" not in got["noKey"][1]["pend"] and got["noKey"][2] == 0
    assert got["switchedOff"][0]["can"] == [] and got["switchedOff"][1:] == [3, 3]
    assert got["off"] == [["plantnet", "baidu"], ["plantnet"], "", ["plantnet"], "", True]
    assert got["oldOff"] == ["plantnet"] and got["oldOn"] == ["plantnet", "baidu"]              # a batch from before: the setting counts
    # free calls used up: a button that ends the waiting
    b = got["button"]
    assert "不再等百度" not in b[0] and "不再等百度" in b[1] and "补跑 2 组" in b[1] and b[2].count("disabled") == 2 and "不再等百度" not in b[3]
    assert got["noLatin"][0] == "" and "怪&lt;b>名 62%、又一个 5%（没有查到学名）" in got["noLatin"][1]
    assert got["errors"].count('class="err"') == 2 and "百度：百度" not in got["errors"] and "&lt;x>" in got["errors"] and "百度：读取照片失败" in got["errors"]


KEYS_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n  }\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const esc = String, stripQuotes = s => String(s || "").trim(), toasts = [], toast = t => toasts.push(t), calls = [], out = {};
const confirm = () => true, busy = async (b, f) => f(), document = { createElement: () => ({}) };
let secrets, verdict = { ok: true };
const api = async (m, u, b) => { calls.push([m, u.replace("/api/secrets", ""), b]);
  const n = u.split("/")[3];
  if (m === "GET") return secrets;
  if (m === "PUT") return secrets[n] = { set: true, last4: b.value.slice(-4), source: "dpapi" };
  if (m === "DELETE") return secrets[n] = { set: false };
  return verdict; };
const node = () => ({ value: "", innerHTML: "", disabled: false, focus() { this.focused = true; }, firstElementChild: { append() {} } });
function mount(second) {
  const parts = {}, listeners = {};
  const el = { classList: { add() {} }, set innerHTML(v) { this.html = v; }, addEventListener: (t, f) => (listeners[t] = f),
               part: q => q === ".key-in2" && !el.html.includes("key-in2") ? null : parts[q] ||= node(), listeners };
  return el;
}
const $ = (q, el) => el.part(q);
eval(cut("function keyStateHtml(") + cut("function keyEditor(") + "globalThis.keyEditor = keyEditor;");
const tick = () => new Promise(r => setImmediate(r));
(async () => {
  secrets = { a: { set: false }, b: { set: false } };
  const el = mount(), ed = keyEditor(el, "a", { label: "API Key", second: { name: "b", label: "Secret Key", placeholder: "p2" } });
  await tick();
  const k = (x, y) => { el.part(".key-in").value = x; el.part(".key-in2").value = y; };
  const run = async () => { calls.length = 0; const ok = await ed.submit(); return [ok, calls.map(c => [c[0], c[1], c[2]])]; };
  k("", ""); out.empty = await run();
  k("AAAA1", ""); out.one = await run(); out.typed = ed.typed();
  verdict = { ok: false }; k("AAAA1", "SSSS2"); out.refused = await run();
  verdict = { ok: true }; out.both = await run();
  out.after = [ed.typed(), ed.status.set, el.part(".key-state").innerHTML.includes("Secret Key"), el.part('[data-k="test"]').disabled];
  k("", "SSSS3"); out.second = await run();
  calls.length = 0; await el.listeners.click({ target: { closest: () => ({ dataset: { k: "test" } }) } }); out.test = calls.slice();
  calls.length = 0; await el.listeners.click({ target: { closest: () => ({ dataset: { k: "del" } }) } }); out.del = [calls.map(c => c.slice(0, 2)), ed.status.set];
  // one key, as before
  secrets = { a: { set: true, last4: "zzzz", source: "dpapi" } };
  const el1 = mount(), ed1 = keyEditor(el1, "a", {});
  await tick(); out.single = [el1.html.includes("key-in2"), ed1.status.last4];
  calls.length = 0; out.singleEmpty = await ed1.submit();
  el1.part(".key-in").value = "NEW1"; calls.length = 0; out.singleSave = [await ed1.submit(), calls.slice()];
  out.toasts = toasts; console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_key_editor_with_two_keys(tmp_path):
    js = tmp_path / "keys.js"
    js.write_text(KEYS_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "app.js"))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["empty"] == [False, []] and got["one"] == [False, []] and got["typed"] is True
    ask = ["POST", "/a/test", {"value": "AAAA1", "secret": "SSSS2"}]
    assert got["refused"] == [False, [ask]]
    assert got["both"] == [True, [ask, ["PUT", "/a", {"value": "AAAA1"}], ["PUT", "/b", {"value": "SSSS2"}]]]
    assert got["after"] == [False, True, True, False]
    assert got["second"] == [True, [["POST", "/a/test", {"value": None, "secret": "SSSS3"}], ["PUT", "/b", {"value": "SSSS3"}]]]
    assert got["test"] == [["POST", "/a/test", {"value": None, "secret": None}]]
    assert got["del"] == [[["DELETE", "/a"], ["DELETE", "/b"]], False]
    assert got["single"] == [False, "zzzz"] and got["singleEmpty"] is False
    assert got["singleSave"] == [True, [["POST", "/a/test", {"value": "NEW1"}], ["PUT", "/a", {"value": "NEW1"}]]]
    assert got["toasts"] == ["请粘贴 API Key 和 Secret Key", "请粘贴 API Key 和 Secret Key", "请先粘贴 key"]


UNSAVED_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const S = { defaultChecklist: null, cfg: { grouping: { level: "normal", gap_s: 300, max_n: 30 }, paths: { models_dir: null }, network: { proxy: "system", hf_endpoints: ["https://a", "https://b"] }, names: { inat_zh: true } } };
const list = { value: "" }, $ = () => list;
let patch; const PATCHES = { grouping: complete => { if (complete !== false) throw new Error("asked as if it were to be saved"); if (patch instanceof Error) throw patch; return patch; }, identify: () => ({ names: { inat_zh: true } }) };
eval(cut("const plain = ", "\n") + cut("function differs(") + cut("function isUnsaved(") + "globalThis.isUnsaved = isUnsaved;");
const ask = (p, section = "grouping") => { patch = p; return isUnsaved(section); };
const out = [ask({ grouping: { level: "normal", gap_s: 300, max_n: 30 } }), ask({ grouping: { level: "strict", gap_s: 300, max_n: 30 } }), ask(new Error("不是数字")),
  ask({ paths: { models_dir: null } }), ask({ paths: { models_dir: "D:\\m" } }), ask({ paths: { runtime_dir: null } }), ask({ network: { proxy: "system", proxy_url: "", hf_endpoints: ["https://a", "https://b"] } }),
  ask({ network: { hf_endpoints: ["https://b", "https://a"] } }), ask({ names: { inat_zh: false } }), ask(null, "identify"), (list.value = "c1", ask(null, "identify")), (S.defaultChecklist = "c1", ask(null, "identify"))];
console.log(JSON.stringify(out));
"""


@needs_node
def test_settings_know_what_is_not_saved(tmp_path):
    js = tmp_path / "unsaved.js"
    js.write_text(UNSAVED_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "settings.html"))
    assert r.returncode == 0, r.stderr
    # an empty field and a value that is not stored are the same; the order of the addresses counts
    assert json.loads(r.stdout) == [False, True, True, False, True, False, False, True, True, False, True, False]
    src = page_text("settings")
    saved = set(re.findall(r'data-save="(\w+)"', src))
    assert saved == set(re.findall(r"^  (\w+): \(.*?\) => ", src[src.index("const PATCHES = {"):src.index("\n};\n", src.index("const PATCHES = {"))], re.M))


def test_wizard_steps_fit_together():
    src = page_text("wizard")
    n = int(re.search(r"const N = (\d+);", src).group(1))
    loaders = re.search(r"const LOADERS = \[([^\]]+)\]", src).group(1).split(",")
    assert n == 4 == len(loaders)
    assert re.findall(r'<li data-go="(\d)">', src) == re.findall(r'<section class="card step" data-step="(\d)"', src) == list("0123")
    assert [h[0] for h in re.findall(r"<h2>(\S)", src)] == list("①②③④")
    for name in loaders:
        assert f"function {name.strip()}(" in src
    assert "botai" not in src.lower()                       # its key is asked for in the settings only
    # every step is loaded, and saved when it is left, by its own number
    sections = re.findall(r'<section class="card step" data-step="\d".*?</section>', src, flags=re.S)
    has = {name: next(i for i, s in enumerate(sections) if f'id="{box}"' in s)
           for name, box in (("loadPlantnet", "pnKey"), ("loadModels", "mdlChoices"), ("loadLibrary", "libRoots"), ("loadChecklist", "clDrop"))}
    assert [has[x.strip()] for x in loaders] == [0, 1, 2, 3]
    assert re.findall(r"S\.keys\[(\d)\] = ", src) == [str(has["loadPlantnet"])]
    assert re.findall(r"if \(i === (\d) && S\.libRoots", src) == [str(has["loadLibrary"])]
    assert re.search(r"for \(const i of \[([\d, ]+)\]\)", src).group(1) == f'{has["loadPlantnet"]}, {has["loadLibrary"]}'


WIZARD_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const b = {}, $ = q => q === "#mdlInstall" ? b : { value: "m1" }, calls = [], toast = () => {}, renderRuntime = () => {}, loadModels = () => {}, addJob = (id, title) => calls.push(title), bestPython = () => null, busy = async (x, f) => { await f(); x.disabled = false; };
const PBI = { refreshStatus() {} }, api = async (how, url) => { calls.push(`${how} ${url}`); return { job_id: "j" }; };
let S;
eval(cut("const noRuntime = ", "\n") + cut("function selectedModel(", "\n") + cut("function syncInstallBtn(") + cut("async function install(") + cut('$("#mdlInstall").onclick', "\n};\n") + "Object.assign(globalThis, { syncInstallBtn });");
(async () => {
  const out = [];
  for (const [model, active, rt] of [["not_installed", false, "none"], ["installed", false, "error"], ["installed", true, "error"], ["installed", true, "none"], ["installed", true, "installing"], ["installed", true, "ready"], ["installed", true, null]]) {
    S = { rt: rt && { state: rt }, loaded: [], models: { active: "m0", models: [{ id: "m1", title: "M", state: model, active }] } };
    syncInstallBtn(); const before = [b.textContent, b.disabled]; calls.length = 0;
    if (!b.disabled) await b.onclick({ currentTarget: b });
    out.push([before, calls.slice(), [b.textContent, b.disabled]]);
  }
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_wizard_can_install_the_runtime_again(tmp_path):
    """The download of the runtime fails, the model is installed: the button must offer the runtime."""
    js = tmp_path / "wizard.js"
    js.write_text(WIZARD_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "wizard.html"))
    assert r.returncode == 0, r.stderr
    fresh, inactive, *failed, installing, ready, unknown = json.loads(r.stdout)
    runtime = ["POST /api/runtime/install", "安装 BioCLIP 运行环境"]
    assert fresh == [["下载并安装", False], [*runtime, "POST /api/models/m1/install", "安装 M"], ["下载并安装", True]]
    assert inactive[:2] == [["设为当前模型", False], ["POST /api/models/m1/activate"]]
    assert failed == [[["安装运行环境", False], runtime, ["已是当前模型", True]]] * 2
    assert installing == ready == unknown == [["已是当前模型", True], [], ["已是当前模型", True]]


def visible_markup(name):
    """The markup of a page without what is folded away and without the scripts."""
    src = re.sub(r"<script.*?</script>|<style.*?</style>", "", page_text(name), flags=re.S)
    while "<details" in src:                                 # innermost first
        src, n = re.subn(r"<details(?:(?!<details).)*?</details>", "", src, flags=re.S)
        assert n, f"{name}: a <details> without an end"
    return src


def visible_text(name):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", visible_markup(name)))


def test_what_must_not_be_folded_away():
    """Where photos go, what is taken off them, what it costs, what "未校准" and the LLM review do."""
    s = visible_text("settings")
    for needle in ["照片上传前会去掉 GPS 等 EXIF 信息", "每天 500 次", "照片给百度，发送前会去掉 GPS 等 EXIF 信息", "个人账号共送 10,000 次", "约 0.003 元/次", "需先申请",
                   "每天 100 次", "照片会去掉 GPS 等 EXIF 后发给它", "标“未校准”，置信度只作参考", "低置信组把它选的种排到第一；中、高置信组不改顺序，只提示异议",
                   "照片去掉 GPS 等 EXIF 后发给所选的服务商", "API（按用量计费）"]:
        assert needle in s, f"settings: {needle}"
    assert "ai.plantplus.cn" in s
    w = visible_text("wizard")
    assert "去掉 GPS 等全部 EXIF 信息" in w and "每天 500 次" in w
    assert "标“未校准”，置信度只作参考" in visible_text("library") and "坐标和半径会发给 iNaturalist" in visible_text("checklists")
    form = page_text("index")
    for needle in ["每组用 1 次额度；上传前会去掉 GPS 等 EXIF 信息。", "照片去掉 GPS 等 EXIF 后发给百度。", "照片去掉 GPS 等 EXIF 后发给 BotAI。", "照片会发给这个服务。"]:
        assert needle in form, f"index: {needle}"
    for box in ("projectHint", "baiduHint", "botclipHint", "llmHint"):                                # the script writes them there
        assert f'id="{box}"' in visible_markup("index"), f"index: {box} is folded away"
    models = json.loads((ROOT / "src" / "florasort" / "resources" / "models.json").read_text(encoding="utf-8"))["models"]
    assert "只认约 10.9 万种植物" in next(m for m in models if m["id"] == "bioclip-1")["summary"]
    card = page_text("models")
    card = card[card.index("function modelCard("):]
    assert 0 < card.index('<p class="summary">${esc(m.summary)}</p>') < card.index("<details")        # the summary is never folded


BATCH_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const dom = {}, $ = q => dom[q] ||= { innerHTML: "", textContent: "", checked: false, disabled: false }, $$ = () => [], esc = String, setSeg = () => {}, syncLayer = () => {}, syncOnlyBot = () => {}, syncMode = () => {}, onlyGrouped = () => false, existingHint = async () => "";
const PBI = { status: {}, modelName: x => x }, DEFAULTS = {}, S = { cfg: { baidu: { enabled: true, photos_per_group: 3 } }, editing: null };
const asked = [], sent = [], toasts = [], toast = m => toasts.push(m); let yes = true, answer;
const confirm = t => { asked.push(t); return yes; }, api = async (how, url, body) => { sent.push(body); const e = answer.shift(); if (e.code) throw Object.assign(new Error(e.message), e); return e; };
eval(cut("function optsFromSettings(") + cut("async function startRun(") + cut("function applyAvailability(") + "Object.assign(globalThis, { startRun, applyAvailability });");
(async () => {
  const box = () => [dom["#useBaidu"].checked, dom["#useBaidu"].disabled, dom["#baiduHint"].innerHTML], out = {};
  const show = configured => { applyAvailability({ bioclip: { available: true }, baidu: { configured } }); return box(); };
  const bio = available => { applyAvailability({ bioclip: { available }, baidu: {} }); return $("#useBioclip").checked; };
  $("#useBioclip").checked = true; out.bio = [bio(true), ($("#useBioclip").checked = false, bio(true)), bio(false), bio(true)];
  $("#useBaidu").checked = true; $("#useBaidu").disabled = false;
  out.baidu = [show(false), show(true), (dom["#useBaidu"].checked = false, show(true)), (S.editing = { settings: { use_baidu: false } }, show(false), show(true))];
  const no = { code: "FOLDER_READ_ONLY", message: "这个文件夹不能写入（没有写入权限）" };
  answer = [{ job_id: "j1" }]; out.plain = [await startRun("/u", { a: 1 }), asked.length];
  answer = [no, { job_id: "j2" }]; out.goOn = [await startRun("/u", { a: 1 }), sent.at(-1), asked[0]];
  yes = false; answer = [no]; out.stop = [await startRun("/u", { a: 1 }), toasts.length];
  answer = [{ code: "BATCH_BUSY", message: "这个批次正在识别中" }]; try { await startRun("/u", {}); } catch (e) { out.other = [e.code, toasts, asked.length]; }
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_batch_form_baidu_and_start(tmp_path):
    js = tmp_path / "batch.js"
    js.write_text(BATCH_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "index.html"))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    off, on = "需要百度的 API Key 和 Secret Key", "每组发 3 张，每张算 1 次；照片去掉 GPS 等 EXIF 后发给百度。"
    assert got["bio"] == [True, False, False, True]         # the user's choice stays; on again when it can be used again
    first, back, unticked, kept = got["baidu"]
    assert first[:2] == [False, True] and off in first[2] and "/settings.html#keys" in first[2]
    assert back == [True, False, on]                        # the keys were set meanwhile: as the settings say
    assert unticked == [False, False, on]                   # previewed again: the choice stays
    assert kept[:2] == [False, False]                       # what the batch has
    # a folder that cannot be written to
    assert got["plain"] == [{"job_id": "j1"}, 0]
    assert got["goOn"][:2] == [{"job_id": "j2"}, {"a": 1, "read_only_ok": True}] and "移不进物种文件夹。仍然开始？" in got["goOn"][2]
    assert got["stop"] == [None, 0]
    assert got["other"] == ["BATCH_BUSY", ["这个批次正在识别中"], 2]


def test_order_of_the_batch_options():
    """The sources first (what is used most on top), then what is rarely changed; nothing depends on a key to be seen."""
    form = page_text("index")
    form = form[form.index('<div id="opts"'):form.index('id="startNote"')]
    at = [form.index(x) for x in ('id="mode"', 'id="checklist"', 'id="project"', 'id="useBioclip"', 'id="useBaidu"', 'id="botclip"', 'id="llm"', 'id="layer"', 'id="adv"')]
    assert at == sorted(at)
    assert re.findall(r'<div class="field"[^>]*hidden', form) == ['<div class="field" id="refreshField" data-ask hidden']
    # 仅分组: what only concerns identifying is out of sight, the checklist, BioCLIP and the grouping stay
    gone = {re.search(r'id="(\w+)"', form[m.start():])[1] for m in re.finditer(r'<div class="field"[^>]*data-ask', form)}
    assert gone == {"project", "useBaidu", "botclip", "llm", "layer", "refreshField"}
    for name in ("index", "settings", "review", "wizard"):
        assert "区系" not in page_text(name)


SHELL_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n"), rev = require("fs").readFileSync(process.argv[3], "utf8").replace(/\r\n/g, "\n");
const cutter = src => (head, end) => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); }, cut = cutter(src);
const el = {}, $ = () => el, esc = String, fmtTime = String, fmtNum = String, closed = [];
let jobsOpen = false; const toggleJobs = x => { jobsOpen = x; closed.push(x); };
const FINAL = new Set(["done"]), STATE_CLS = {}, STATE_ZH = {}, pct = () => 0, stageCount = () => "", fmtEta = String;
eval(cut("  const modelName = ", "\n") .replace("const modelName", "globalThis.modelName") + cut("  function bioclipPill(", "\n  }\n") + cut("  function renderPills(", "\n  }\n") + cut("  function jobHtml(", "\n  }\n") + "Object.assign(globalThis, { renderPills, jobHtml });");
const bio = { active_model: "bioclip-2.5", runtime: "ready", available: true }, text = () => el.innerHTML.replace(/<[^>]+>/g, "|").replace(/\|+/g, "|");
const show = (b, active = 0) => { renderPills({ plantnet: {}, bioclip: { ...bio, ...b }, jobs: { active } }); return text(); };
const out = { pills: [show({ worker: "stopped" }), show({ worker: "ready", device: "cuda" }), show({ worker: "stopped", active_model: "bioclip-1" }, 2)] };
jobsOpen = true; show({}, 1); show({}, 0); out.closed = closed;
const ids = JSON.parse(process.argv[4]); out.names = ids.map(modelName);
const app = modelName; eval(cutter(rev)("const modelName = ", "\n").replace("const modelName", "globalThis.modelName")); out.review = ids.map(modelName);
out.job = jobHtml({ id: "j", state: "done", summary: ["LLM 复核了 4 / 4 组"], warnings: ["断网"] });
console.log(JSON.stringify(out));
"""


@needs_node
def test_names_of_models_and_pills(tmp_path):
    js = tmp_path / "shell.js"
    js.write_text(SHELL_HARNESS, encoding="utf-8")
    models = json.loads((UI.parent / "resources" / "models.json").read_text(encoding="utf-8"))["models"]
    ids = [m["id"] for m in models]
    r = run_node(js, str(UI / "app.js"), str(UI / "review.html"), json.dumps([*ids, "my-model", ""]))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["names"] == got["review"] == [*(m["short_title"] for m in models), "my-model", ""]
    idle, loaded, busy = got["pills"]
    assert idle.endswith("|BioCLIP 2.5|") and "后台任务" not in idle
    assert loaded.endswith("|BioCLIP 2.5 已加载 · GPU|") and busy.endswith("|BioCLIP（2024）|后台任务 2|")
    assert got["closed"] == [False]                         # the list goes with its button
    # the summary of the LLM review is no warning
    assert '<div class="job-msg">LLM 复核了 4 / 4 组</div>' in got["job"] and got["job"].count("<li>") == 1


LIBRARY_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const dom = {}, $ = q => dom[q] ||= { innerHTML: "", textContent: "" }, esc = String, PBI = { fmtNum: String, fmtTime: String, modelName: x => x };
const S = { lib: null, model: null, bioclipReady: false }, noModel = () => "没有模型";
eval(cut("function renderStats(") + "globalThis.renderStats = renderStats;");
const show = set => { Object.assign(S, set); renderStats(); return [$("#buildBtn").disabled, $("#buildNote").textContent]; };
console.log(JSON.stringify([show({}), show({ model: "m", bioclipReady: true }), show({ lib: { roots: ["D"] } }), show({ lib: { scanned: "2026", photos: 3 } }), show({ model: null, bioclipReady: false })]));
"""


@needs_node
def test_build_button_follows_the_library(tmp_path):
    """The answer about the library comes after the one about the layers: the button must not stay grey."""
    js = tmp_path / "library.js"
    js.write_text(LIBRARY_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "library.html"))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [[True, "没有模型"], [True, "请先扫描图库"], [True, "请先扫描图库"], [False, "用 m 和图库照片生成；会先补算缺的图库特征"], [True, "没有模型"]]
    src = page_text("library")
    load = src[src.index("async function loadLibrary("):]
    assert "renderStats();" in load[:load.index("\n}\n")]


def test_pages_show_no_model_ids():
    """Every place that shows a model goes through modelName()."""
    for name in ("index", "library", "review"):
        for shown in re.findall(r"\$\{[^{}]*\b(?:model_id|S\.model)\b[^{}]*\}", page_text(name)):
            assert "modelName(" in shown or "? " in shown, f"{name}: {shown}"
    assert page_text("index").count("await startRun(") == 2          # from the form and from the list


KEEP_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const from = src.indexOf("function setSeg("), upTo = src.indexOf("$(\"#newBtn\").onclick");
const only = src.indexOf("const onlyGrouped"), code = src.slice(only, src.indexOf("\n", only)) + "\n" + src.slice(from, upTo);
let page;                                       // one page load: its own elements and state, the storage of the window stays
const stored = {}, sessionStorage = { getItem: k => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: k => { delete stored[k]; } };
const server = { lists: [], batches: [], cfg: { plantnet: { project: "k-china" }, baidu: { enabled: true }, botai: { clip_mode: "fallback" }, llm: { mode: "off" }, grouping: { level: "normal", gap_s: 300, max_n: 30 } } };
function load(availability = () => {}) {
  const dom = {}, listeners = {}, toasts = [], previews = [];
  const el = (id, x = {}) => dom["#" + id] = { value: "", checked: false, disabled: false, hidden: false, tagName: "INPUT", options: [], open: false, focus() {}, scrollIntoView() {}, addEventListener: (t, f) => { listeners[id + "." + t] = f; }, ...x };
  const select = id => { let v = ""; const e = el(id, { tagName: "SELECT" }); Object.defineProperty(e, "value", { get: () => v, set: x => { v = e.options.some(o => o.value === x) ? x : ""; } });
    Object.defineProperty(e, "innerHTML", { set: h => { e.options = [...h.matchAll(/<option value="([^"]*)" ?(disabled)?/g)].map(m => ({ value: m[1], disabled: !!m[2] })); } }); return e; };
  for (const id of ["newCard", "newTitle", "folder", "pick", "preview", "opts", "regroupNote", "refreshField", "refresh", "useBaidu", "useBioclip", "gap_s", "max_n", "adv"]) el(id);
  dom["#newCard"].hidden = true; select("checklist"); select("layer"); select("level").options = ["loose", "normal", "strict"].map(value => ({ value }));
  const radios = { mode: ["identify", "group"], project: ["k-china", "all", "none"], botclip: ["off", "fallback", "uncertain", "all"], llm: ["off", "uncertain", "all"] };
  for (const [n, vs] of Object.entries(radios)) { radios[n] = vs.map(value => ({ value, disabled: false, on: false, get checked() { return this.on; }, set checked(v) { radios[n].forEach(r => { r.on = false; }); this.on = v; } })); }
  const $ = q => { const m = /name=(\w+)\](?:\[value="(.*)"\])?(:checked)?/.exec(q); return m ? radios[m[1]].find(r => m[3] ? r.checked : m[2] === undefined || r.value === m[2]) : dom[q]; };
  const $$ = q => radios[/name=(\w+)/.exec(q)[1]], esc = String, S = { cfg: server.cfg, batches: [], checklists: [], layers: [] };
  const PBI = { fmtNum: String, modelName: String, stripQuotes: s => String(s || "").trim(), status: {} }, toast = t => toasts.push(t), window = { scrollY: 7, scrollTo() {}, addEventListener: (t, f) => { listeners[t] = f; } };
  const loadSettings = async () => {}, loadChoices = async () => { S.checklists = server.lists.slice(); }, optsFromSettings = s => s;
  const runPreview = async () => { S.asked = dom["#folder"].value; previews.push(S.asked); availability(dom, radios); };
  const api = new Function("$", "$$", "esc", "S", "PBI", "toast", "window", "loadSettings", "loadChoices", "optsFromSettings", "runPreview", "sessionStorage", code + "\nreturn { openForm, restoreForm, formValues };")($, $$, esc, S, PBI, toast, window, loadSettings, loadChoices, optsFromSettings, runPreview, sessionStorage);
  page = { dom, radios, S, toasts, previews, ...api, runPreview, leave: () => listeners.pagehide(), link: () => listeners["opts.click"]({ target: { closest: () => ({}) } }),
    back: async () => { const there = api.restoreForm(Promise.resolve().then(() => { S.batches = server.batches; })); for (let i = 0; i < 20; i++) await new Promise(r => setImmediate(r)); return there; } };
  return page;
}
const noKeys = (dom, radios) => { dom["#useBaidu"].disabled = true; dom["#useBaidu"].checked = false; radios.llm.slice(1).forEach(r => { r.disabled = true; }); radios.llm[0].checked = true; };
(async () => {
  const out = {};
  let p = load(noKeys); out.nothing = [await p.back(), p.dom["#newCard"].hidden];
  await p.openForm(null); p.dom["#folder"].value = "D:\\\\a"; await p.runPreview();
  p.radios.project[1].checked = true; p.radios.mode[1].checked = true; p.dom["#gap_s"].value = "120"; p.link(); p.leave(); out.stored = JSON.parse(stored["florasort.form"]);
  server.lists.push({ id: "c1", name: "甲", species: 3 }); server.cfg = { ...server.cfg, llm: { mode: "uncertain" } };        // a checklist made, keys and a default set
  p = load(); out.there = await p.back(); out.back = [p.formValues(), p.previews, p.toasts, p.dom["#newCard"].hidden]; p.leave(); out.again = JSON.parse(stored["florasort.form"]).changed;
  server.lists.push({ id: "c2", name: "乙", species: 3 }); server.lists.shift(); p = load(); await p.back(); out.listGone = [p.formValues().checklist, p.toasts];       // the chosen one was deleted, another one made
  p = load(); p.restoreForm(new Promise(() => {})); p.leave(); out.tooEarly = !!stored["florasort.form"];                // left before it was filled in
  p = load(); await p.back(); p.dom["#newCard"].hidden = true; p.leave(); out.closed = { ...stored };
  p = load(); await p.openForm({ batch_id: "b1", name: "B", folder: "D:\\\\b", settings: undefined, ...{ settings: { checklist_id: null, layer_id: null, project: "all", use_baidu: true, botclip_mode: "off", llm_mode: "off", use_bioclip: true, grouping: { level: "normal", gap_s: 300, max_n: 30 } } } });
  p.dom["#refresh"].checked = true; p.leave(); const keep = stored["florasort.form"]; out.edit = JSON.parse(keep);
  server.batches = [{ ...p.S.editing, job_id: "j1" }]; p = load(); await p.back(); out.running = p.dom["#newCard"].hidden;
  server.batches = [{ ...server.batches[0], job_id: null }]; p = load(); await p.back(); out.editBack = [p.S.editing.batch_id, p.dom["#refresh"].checked, p.dom["#folder"].value, p.previews.length];
  stored["florasort.form"] = "{broken"; out.broken = load().restoreForm(Promise.resolve());
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_new_batch_form_survives_another_page(tmp_path):
    js = tmp_path / "keep.js"
    js.write_text(KEEP_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "index.html"))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["nothing"] == [False, True]
    s = got["stored"]
    # only what the user changed: what is greyed or as the settings say is not kept
    assert s["changed"] == {"mode": "group", "project": "all", "gap_s": "120"} and s["previewed"] and s["lists"] == [] and s["batch"] is None and s["y"] == 7
    form, previews, toasts, hidden = got["back"]
    assert got["there"] and not hidden and len(previews) == 1 and previews[0] == s["folder"]
    assert (form["mode"], form["project"], form["gap_s"], form["botclip"]) == ("group", "all", "120", "fallback")
    assert form["useBaidu"] is True and form["llm"] == "uncertain"       # set meanwhile
    assert form["checklist"] == "c1" and toasts == ["已选上刚建的名录“甲”"]
    assert got["again"] == {"mode": "group", "project": "all", "gap_s": "120", "checklist": "c1"}
    assert got["listGone"] == ["", []]                                   # not another one instead
    assert got["tooEarly"] is True and got["closed"] == {}
    assert got["edit"]["batch"] == "b1" and got["edit"]["changed"] == {"refresh": True}
    assert got["running"] is True and got["editBack"][:2] == ["b1", True] and got["editBack"][3] == 1
    assert got["broken"] is False


CARDS_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const part = (from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i); if (i < 0 || j < 0) throw new Error("not found: " + from); return src.slice(i, j); };
// four cards of 300 px each under a header of 60 px, in a window of 800 px; scrollY moves them
let scrolled = 0, active = null, underMouse = null, asked = [];
const card = i => ({ i, tag: "card", dataset: { id: String(i + 1) }, on: false, classList: { contains: () => cards[i].on, toggle: (_, v) => { cards[i].on = v; } }, closest: q => q === ".card" ? cards[i] : null,
  getBoundingClientRect: () => ({ top: 60 + 300 * i - scrolled, bottom: 360 + 300 * i - scrolled }) });
const cards = []; for (let i = 0; i < 4; i++) cards.push(card(i));
const at = (x, y) => { const c = cards.find(c => y >= c.getBoundingClientRect().top && y < c.getBoundingClientRect().bottom); return y < 60 ? { closest: () => null } : c || { closest: () => null }; };
const on = {}, document = { querySelectorAll: () => cards, addEventListener: (t, f) => { (on[t] ||= []).push(f); }, elementFromPoint: at, get activeElement() { return active; } }, innerHeight = 800;
const state = { focus: 0, filter: "todo", pressed: false, dec: {}, data: { groups: [1, 2, 3, 4].map(id => ({ id, candidates: [{ sci: "Ficus hirta", cn: "粗叶榕", target: "T" }, { sci: "Lantana camara", cn: "" }] })) } };
const lb = { open: false, items: [], i: 0 }, headerBottom = () => 60, currentGid = () => (cards.find(c => c.getBoundingClientRect().bottom > 84) || {}).dataset?.id;
let scrollT = 0, timer = null; const setTimeout = f => { timer = f; return 1; }, clearTimeout = () => {}, names = { jobs: new Map() }, settled = [], settleName = id => settled.push(id);
const applying = new Set(), filled = [], fillCn = id => filled.push(id), toasts = [], toast = (t, o) => toasts.push([t, o?.action?.fn]); let dirty = 0; const markDirty = () => { dirty++; };
// the large view: a photo of 6000 x 4000 sent with 2400 x 1600, shown with 900 x 600 at 50, 40 in a window of 1000 x 800, its line of text at 700
const img = { complete: true, naturalWidth: 2400, naturalHeight: 1600, offsetWidth: 900, offsetHeight: 600, dataset: {}, style: {}, matches: q => q.endsWith("img"), closest: () => null,
  getBoundingClientRect() { const m = /translate\((.*)px, (.*)px\) scale\((.*)\)/.exec(this.style.transform) || [0, 0, 0, 1]; return { left: 50 + +m[1], top: 40 + +m[2], width: 900 * m[3], height: 600 * m[3] }; }, replaceWith(b) { shown.push(b.src); Object.assign(img, { naturalWidth: 6000, naturalHeight: 4000 }); img.dataset.full = "1"; } };
const shown = [], boxOn = {}, box = { clientWidth: 1000, clientHeight: 800, classList: { on: new Set(), toggle(c, v) { v ? this.on.add(c) : this.on.delete(c); } }, addEventListener: (t, f) => { boxOn[t] = f; }, setPointerCapture() {} };
const text = {}, $ = q => q === "#lightbox" ? box : q === "#lightbox img" ? img : q === "#lightbox figcaption" ? { getBoundingClientRect: () => ({ top: 700 }) } : text;
const window = { addEventListener() {} }, innerWidth = 1000, devicePixelRatio = 1, calls = [];
class Image { constructor() { this.style = {}; this.dataset = {}; } decode() { asked.push(this.src); return Promise.resolve(); } }
const lbShow = i => calls.push(["show", i]), lbClose = () => calls.push(["close"]), lbDelete = () => calls.push(["delete"]);
eval([cut("function focusCard("), part("/** The keyboard acts on the focused group.", "/** The group the mouse is moved to"), part("const mouse = {", "function scrollToCard("), cut("function setChoice("), cut("function clearChoice("),
      part("const zoom = {", "\nfunction evidenceChips(")].join("\n").replaceAll("const mouse =", "globalThis.mouse =").replaceAll("const zoom =", "globalThis.zoom =").replaceAll("const ZOOM_MAX = 12, PHOTO_SIDE", "globalThis.ZOOM_MAX = 12; globalThis.PHOTO_SIDE").replaceAll("const zoomMove =", "globalThis.zoomMove =").replaceAll("const zoomStep =", "globalThis.zoomStep =").replaceAll("const typingInCard =", "globalThis.typingInCard =")
     + "\nObject.assign(globalThis, { focusCard, followScroll, letGo, setChoice, clearChoice, zoomTo, zoomReset, zoomAxis, lbKey, sharpen });");
const fire = (t, x, y, more = {}) => (on[t] || []).forEach(f => f({ clientX: x, clientY: y, target: at(x, y), ...more })), focus = () => cards.findIndex(c => c.on) + 1;
const tick = () => new Promise(r => setImmediate(r)), out = { side: PHOTO_SIDE };
(async () => {
  focusCard(0);
  fire("pointermove", 500, 500); out.opened = focus();                        // the page has just been opened under the mouse
  fire("pointermove", 503, 503); out.bump = focus(); fire("pointermove", 520, 500); out.moved = [focus(), state.focus];
  fire("pointermove", 520, 30); out.header = focus();                         // off the cards: it stays
  fire("pointermove", 520, 200); out.back = focus();
  mouse.on = false; focusCard(2); fire("pointermove", 520, 205); out.afterKey = focus(); fire("pointermove", 520, 230); out.taken = focus();
  scrolled = 300; fire("pointermove", 520, 230); out.pageMoved = focus();     // Chrome tells of it, but the mouse has not moved
  out.noWheel = [followScroll(), focus()];                                    // 1 is out of sight: the first in sight
  fire("wheel", 520, 500, { ctrlKey: false }); out.wheel = [followScroll(), focus(), followScroll()];
  fire("wheel", 520, 30, { ctrlKey: false }); out.wheelHeader = [followScroll(), focus()];
  fire("wheel", 520, 500, { ctrlKey: false }); timer(); out.wheelEnd = mouse.wheel;            // nothing left to scroll
  fire("pointerdown", 520, 100); out.click = focus();
  let let_go = 0; active = { matches: () => false, closest: () => cards[3], blur() { let_go++; } }; fire("pointermove", 520, 110); active.closest = () => cards[1]; fire("pointermove", 520, 120); out.letGo = [let_go, focus()]; active = null;
  active = { matches: () => true }; fire("pointermove", 520, 700); out.typing = focus(); active = null;
  state.pressed = true; fire("pointermove", 520, 690); out.pressed = focus(); state.pressed = false;
  lb.open = true; fire("pointermove", 520, 600); fire("pointerdown", 520, 600); fire("wheel", 520, 600, {}); out.large = [focus(), mouse.wheel]; lb.open = false;

  // choices
  setChoice(1, "cand:0"); clearChoice(1); out.cleared = [JSON.stringify(state.dec[1]), dirty, toasts.length];
  setChoice(1, "other", { sci: "Ficus sp.", cn: "榕" }); clearChoice(1); out.typed = [JSON.stringify(state.dec[1]), toasts.at(-1)[0]]; toasts.at(-1)[1](); out.undone = { ...state.dec[1] }; out.settled = settled.length;
  names.jobs.set("1", 1); clearChoice(1); toasts.at(-1)[1](); names.jobs.clear(); out.settledAfter = settled.slice();
  clearChoice(1); setChoice(1, "skip"); toasts.at(-1)[1](); out.lateUndo = state.dec[1].choice;           // chosen anew meanwhile
  state.dec[2] = { choice: "cand:0", sci: "Ficus hirta", applied: "now" }; clearChoice(2); out.applied = state.dec[2].choice;
  setChoice(3, "cand:0"); applying.add("3"); clearChoice(3); applying.clear(); out.moving = state.dec[3].choice;
  state.dec[4] = { exclude: ["p"], added: [{ path: "q" }] }; setChoice(4, "cand:1"); clearChoice(4); out.photos = { ...state.dec[4] }; dirty = 0; clearChoice(4); out.nothing = dirty;
  toasts.length = 0; state.filter = "unchosen"; setChoice(4, "cand:0"); out.left = toasts[0][0]; toasts[0][1](); out.leftUndone = state.dec[4].choice ?? null; out.filled = filled.slice();
  setChoice(4, "other", {}); out.otherStays = toasts.length;

  // zoom
  lb.open = true; lb.items = [{ full: "F0" }, { src: "ref" }]; zoomReset();
  const r = () => { const x = img.getBoundingClientRect(); return [x.left, x.top, x.left + x.width, x.top + x.height].map(v => Math.round(v)); }, spot = (x, y) => { const b = img.getBoundingClientRect(); return [(x - b.left) / b.width, (y - b.top) / b.height].map(v => +v.toFixed(3)); };
  const turn = (dy, n = 1, ctrlKey = false) => { for (let i = 0; i < n; i++) boxOn.wheel({ preventDefault() {}, deltaY: dy, deltaMode: 0, ctrlKey, clientX: 500, clientY: 300 }); return +zoom.k.toFixed(2); };
  out.fine = [turn(-3), turn(-3, 40) > 1.2]; zoomReset(); out.pinch = turn(-1, 30, true) > 1.2; out.backOut = turn(10, 60); out.again = turn(-100); zoomReset(); out.outAtFit = [turn(100, 5), turn(-100)];
  zoomReset(); zoomTo(1.05); out.small = r();                                              // narrower than the window: centred
  zoomTo(2, 700, 300); const p = spot(700, 300); boxOn.wheel({ preventDefault() { out.prevented = true; }, deltaY: -100, deltaMode: 0, clientX: 700, clientY: 300 });
  out.keeps = [p, spot(700, 300), +zoom.k.toFixed(2)]; await tick(); out.sharp = asked.length;             // 2400 px are still enough
  zoomTo(4, 0, 0); await tick(); out.asked = [asked.slice(), shown.slice()]; zoomTo(4, 0, 0, 9999, 9999); out.topLeft = r().slice(0, 2); zoomTo(4, 0, 0, -9999, -9999); out.bottomRight = r().slice(2);
  zoomTo(99); out.max = zoom.k; zoomTo(.3); out.min = [zoom.k, img.style.transform, box.classList.on.size]; zoomTo(12); await tick(); out.once = asked.length;
  zoomReset(); img.dataset = {}; img.naturalWidth = 2400; img.naturalHeight = 1600; lb.i = 1; zoomTo(8); lb.i = 0; img.naturalWidth = 1800; img.naturalHeight = 1200; zoomTo(9); await tick(); out.notAsked = asked.length;      // a reference photo; a photo that small
  const key = (key, more = {}) => lbKey({ key, ...more });
  zoomReset(); calls.length = 0; out.keysFit = ["ArrowLeft", "ArrowRight", "PageDown", "ArrowDown", "Home", "a", "Delete"].map(k => key(k)); out.did = calls.splice(0);
  key("+"); key("="); const k2 = zoom.k, x2 = r()[0]; key("ArrowRight"); out.keysZoom = [k2, r()[0] < x2, calls.length]; key("-"); key("0"); out.zero = zoom.k; out.ctrl = [key("+", { ctrlKey: true }), zoom.k];
  zoomTo(3); boxOn.pointerdown({ button: 0, target: img, pointerId: 1, clientX: 500, clientY: 300, preventDefault() {} }); const b0 = r(); boxOn.pointermove({ pointerId: 1, clientX: 502, clientY: 301 }); const still = r(); boxOn.pointermove({ pointerId: 1, clientX: 460, clientY: 280 }); const b1 = r(); boxOn.pointerup({ pointerId: 1 }); boxOn.pointermove({ pointerId: 1, clientX: 100, clientY: 100 });
  const kept = zoom.k; zoomReset(); boxOn.pointerdown({ button: 0, target: img, pointerId: 1, clientX: 500, clientY: 300, preventDefault() {} }); boxOn.pointermove({ pointerId: 1, clientX: 440, clientY: 300 }); out.dragAtFit = [zoom.moved, zoom.k, img.style.transform]; boxOn.pointerup({ pointerId: 1 });
  zoom.k = kept; img.style.transform = `translate(${b1[0] - 50}px, ${b1[1] - 40}px) scale(${kept})`;
  out.axis = [zoomAxis(0, 40, 300, 1.5, 800, 245), zoomAxis(-99, 240, 315, 1.5, 821, 266), zoomAxis(-400, 240, 315, 2.3, 821, 266)].map(Math.round);
  out.drag = [still[0] - b0[0], b1[0] - b0[0], b1[1] - b0[1], r()[0] - b1[0], zoom.moved]; boxOn.pointerdown({ button: 0, target: { matches: () => false } }); out.nextClick = zoom.moved;

  // fingers on the screen
  const finger = (t, id, x, y, more = {}) => boxOn[t]({ pointerType: "touch", isPrimary: id === 11, button: 0, target: img, pointerId: id, clientX: x, clientY: y, preventDefault() {}, ...more });
  zoomReset(); img.naturalWidth = 1800; calls.length = 0; lb.items = [1, 2, 3].map(() => ({}));
  finger("pointerdown", 11, 400, 300); finger("pointerdown", 12, 600, 300); const mid = spot(500, 300);
  for (let i = 1; i <= 40; i++) finger("pointermove", i % 2 ? 11 : 12, i % 2 ? 400 - i * 2.5 : 600 + i * 2.5, 300);          // in small steps from the whole photo
  out.spread = [+zoom.k.toFixed(2), mid, spot(500, 300).map(v => +v.toFixed(2)), zoom.moved];
  const was = r(); finger("pointermove", 11, 302.5, 340); finger("pointermove", 12, 700, 340); const held = r(); out.withThem = [held[0] - was[0], held[1] - was[1]];
  finger("pointerup", 12, 700, 340); finger("pointermove", 11, 282.5, 330); out.oneLeft = [r()[0] - held[0], r()[1] - held[1], calls.length]; finger("pointerup", 11, 282.5, 330);
  finger("pointerdown", 11, 300, 300); finger("pointerdown", 12, 700, 300); finger("pointermove", 11, 480, 300); finger("pointermove", 12, 520, 300); out.closed = [zoom.k, calls.length]; finger("pointercancel", 12, 0, 0); finger("pointerup", 11, 100, 300); out.noSwipe = calls.length;
  finger("pointerdown", 11, 300, 300); finger("pointerdown", 12, 700, 300); finger("pointerdown", 11, 600, 300); finger("pointermove", 11, 500, 310); finger("pointerup", 11, 480, 310); out.swipe = [calls.splice(0), zoom.moved];      // the end of the last touch was missed
  finger("pointerdown", 11, 300, 300); finger("pointermove", 11, 390, 310); finger("pointerup", 11, 400, 310); finger("pointerdown", 11, 300, 300); finger("pointermove", 11, 340, 390); finger("pointerup", 11, 340, 390); out.swipeBack = calls.splice(0);
  finger("pointerdown", 11, 300, 300); finger("pointerup", 11, 301, 300); out.tap = [zoom.moved, calls.length];
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    js = tmp_path_factory.mktemp("cards") / "cards.js"
    js.write_text(CARDS_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "review.html"))
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_the_current_group_follows_the_mouse(cards):
    assert (cards["opened"], cards["bump"]) == (1, 1)                    # "back at #17" is not taken away by a resting mouse
    assert cards["moved"] == [2, 1] and cards["header"] == 2 and cards["back"] == 1
    assert (cards["afterKey"], cards["taken"]) == (3, 1)
    assert cards["pageMoved"] == 1 and cards["noWheel"] == [True, 2]
    assert cards["wheel"] == [True, 3, False] and cards["wheelHeader"] == [False, 3]
    assert cards["wheelEnd"] is False and cards["letGo"] == [1, 2]
    assert cards["click"] == 2 and cards["typing"] == 2 and cards["pressed"] == 2 and cards["large"] == [2, False]


@needs_node
def test_a_choice_can_be_taken_back(cards):
    assert cards["cleared"] == ["{}", 2, 0]
    assert cards["typed"] == ["{}", "已清除 #1 填的名称"]
    assert (cards["undone"]["choice"], cards["undone"]["sci"], cards["undone"]["cn"]) == ("other", "Ficus sp.", "榕")
    assert cards["settled"] == 0 and cards["settledAfter"] == [1]         # its lookup was cut off: once more
    assert cards["lateUndo"] == "skip" and cards["applied"] == "cand:0" and cards["moving"] == "cand:0"
    assert cards["photos"] == {"exclude": ["p"], "added": [{"path": "q"}]} and cards["nothing"] == 0
    assert cards["left"] == "#4 已选 Ficus hirta 粗叶榕" and cards["leftUndone"] is None and cards["otherStays"] == 1
    assert cards["filled"] == [4]                                         # a candidate without its Chinese name: it is looked up


@needs_node
def test_zoom_in_the_large_view(cards):
    from florasort.server import api_review
    assert cards["side"] == api_review.PHOTO_SIDE < api_review.FULL_SIDE
    assert cards["fine"] == [1, True] and cards["pinch"] is True         # the small steps of a touchpad
    assert cards["backOut"] == 1 and cards["again"] == 1.22 and cards["outAtFit"] == [1, 1.22]
    assert cards["dragAtFit"] == [True, 1, ""]                             # no click, and nothing moved
    left, top, right, bottom = cards["small"]
    assert abs(left + right - 1000) <= 1 and abs(top + bottom - 680) <= 1
    before, after, k = cards["keeps"]
    assert cards["prevented"] and before == after and k == 2.44
    assert cards["sharp"] == 0 and cards["asked"] == [["F0"], ["F0"]] and cards["once"] == 1 and cards["notAsked"] == 1
    assert cards["topLeft"] == [0, 0] and cards["bottomRight"] == [1000, 700]        # not under the line of text
    assert cards["axis"] == [-75, -157, -400]                              # a small picture stays above the text, a larger one can be moved
    assert cards["max"] == 12 and cards["min"] == [1, "", 0]
    assert cards["keysFit"] == [True] * 5 + [False, True]
    assert cards["did"] == [["show", -1], ["show", 1], ["show", 1], ["delete"]]
    assert cards["keysZoom"] == [2.25, True, 0] and cards["zero"] == 1 and cards["ctrl"] == [False, 1]
    assert cards["drag"] == [0, -40, -20, 0, True] and cards["nextClick"] is False


@needs_node
def test_two_fingers_on_a_touch_screen(cards):
    k, before, after, moved = cards["spread"]
    assert k == 1.99 and before == pytest.approx(after, abs=.02) and moved is True       # what is between the fingers stays there
    assert cards["withThem"] == [0, 40]                                     # both down: the photo goes with them
    assert cards["oneLeft"] == [-20, -10, 0]                                 # the finger that stays moves the photo
    assert cards["closed"] == [1, 0] and cards["noSwipe"] == 0
    assert cards["swipe"] == [[["show", 1]], True] and cards["swipeBack"] == [["show", -1]] and cards["tap"] == [False, 0]


NAME_HARNESS = r"""
const src = require("fs").readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const cut = (head, end = "\n}\n") => { const i = src.indexOf(head); if (i < 0) throw new Error("not found: " + head); return src.slice(i, src.indexOf(end, i) + end.length); };
const line = head => cut(head, "\n").replace("const ", "globalThis.");
// three groups with one name field each; what is typed there goes through the page's own functions
let shown, state, typing = false, answer, local, inChinese, applied = [];
const lb = { open: false }, mouse = { on: true }, asked = [], toasts = [], went = [], fields = {}, notes = {}, applying = new Set();
const names = { jobs: new Map(), need: new Set(), slow: new Set(), why: new Map(), old: new Map(), was: null };
const part = (id, q) => q.includes("name") ? fields[id] : q.includes("note") ? notes[id] : {};
const card = id => ({ dataset: { id }, querySelector: q => q === ".other" ? { q: s => part(id, s) } : null, querySelectorAll: () => [], q: s => part(id, s) });
const $ = (q, el) => el && el.q ? el.q(q) : { open: false }, cardOf = id => fields[id] ? card(String(id)) : null, api = async (_how, url) => { asked.push("cn"); return { cn: inChinese || "" }; };
const document = { querySelectorAll: () => shown.map(card), activeElement: null };
const toast = t => toasts.push(t), saveSoon = () => {}, markDirty = () => {}, showCounts = () => {}, unselect = () => {}, typeName = (c, more) => went.push((more ? "end" : "field") + c.dataset.id), showFocused = () => went.push("to" + shown[state.focus]);
const typingInCard = () => typing, safeRender = () => { if (state.filter === "unchosen") shown = shown.filter(id => !state.dec[id]?.sci); }, chosenNames = () => [];
const canApply = d => !!d && /[a-z]/i.test(d.sci || ""), groupOf = id => state.data.groups.find(g => String(g.id) === String(id));
const findNames = async (q, online) => { asked.push(online || "here"); return online ? answer : { names: local }; };
eval(["const byHand", "const lanes", "const CJK", "const fullName", "const typedName", "const bareGenus", "const sameSpecies", "const sameName", "const wasNamed"].map(line).join("").replace(/, cardOf =.*/, ";")
  + ["async function inLane(", "async function nameEntered(", "function settleName(", "function findSpecies(", "function readName(", "function lookUp(", "function fillCn(", "function chooseName(", "function showChoice(", "function nameNote(", "function noteOther(", "function askedName(", "function setChoice(", "function clearChoice("].map(h => cut(h)).join("") + cut("function showNote(", "\n")
  + "Object.assign(globalThis, { inLane, nameEntered, settleName, noteOther, askedName, nameNote, chooseName });");
const T = { sci: "Macaranga tanarius", cn: "血桐" }, M = { sci: "Mallotus paniculatus", cn: "白楸" }, tick = () => new Promise(r => setTimeout(r, 0)), out = {};
const enter = id => { const d = state.dec[id] || {}; names.was = d.choice === "other" ? { id, sci: d.sci || "", cn: d.cn || "", auto: d.auto || "", autoSci: !!d.autoSci } : { id }; };
/** Type into the field of the current group (its first one, unless at), then Enter. */
const run = async (text, more = {}) => {
  if (!more.on) {
    names.why.clear(); names.old.clear(); shown = ["1", "2", "3"]; shown.forEach(id => { fields[id] = { value: "" }; notes[id] = { textContent: "" }; });
    state = { focus: more.at || 0, filter: more.filter || "todo", dec: {}, data: { groups: [1, 2, 3].map(id => ({ id, confidence: more.hand ? "" : "低", candidates: more.cands || [] })) } }; Object.assign(state.dec, more.dec);
  } else state.focus = 0;
  typing = false; local = more.local || []; answer = more.answer || { names: [] }; inChinese = more.cn; asked.length = toasts.length = went.length = 0;
  const id = String(state.focus + 1), c = card(id); enter(id);
  if (text !== fields[id].value) { fields[id].value = text; noteOther(c); out.last = askedName({ value: text, closest: () => c }); const now = { ...state.dec[id] }; settleName(id); if (more.mid) more.mid.push(now); }
  if (more.mid) more.mid.push({ ...state.dec[id] });
  const p = nameEntered(id, more.ids || shown.slice()); more.meanwhile?.(); await p; for (let i = 0; i < 6; i++) await tick();
  const d = state.dec[id] || {};
  return { went: went.slice(), name: fields[id].value, d: [d.choice ?? null, d.sci ?? null, d.cn ?? null], note: notes[id].textContent, asked: asked.slice(), toast: toasts.at(-1) || "" };
};
(async () => {
  // Enter
  out.latin = await run("Ficus hirta", { cn: "粗叶榕" }); out.empty = await run(""); out.atEnd = await run("Ficus hirta", { at: 2 });
  out.unchosen = await run("Ficus hirta", { filter: "unchosen" });
  out.local = await run("血桐", { local: [T] }); out.online = await run("血桐", { answer: { names: [T] } });
  out.two = await run("血桐", { answer: { names: [T, { sci: "Ficus hirta", cn: "血桐" }] } });
  out.none = await run("血桐", { answer: { names: [{ sci: "Ficus hirta", cn: "小血桐" }] } }); out.failed = await run("血桐", { answer: { names: [], failed: true } });
  out.gone = await run("血桐", { answer: { names: [T] }, meanwhile: () => { state.focus = 2; } });
  out.typing = await run("血桐", { answer: { names: [T] }, meanwhile: () => { typing = true; } });
  out.goneNone = await run("血桐", { meanwhile: () => { state.focus = 2; } });
  out.candidate = await run("血桐", { cands: [{ sci: "Ficus hirta", cn: "粗叶榕" }, T] });
  // both names at once, and one of them changed later
  out.pair = await run("macaranga tanarius（血桐）"); out.ownName = await run("Ficus hirta 五指毛桃", { cands: [{ sci: "Ficus hirta", cn: "粗叶榕" }] });
  await run("红背山麻秆"); out.finished = await run("红背山麻秆 Alchornea trewioides", { on: true }); out.finishedAsk = out.last;
  const mid = []; await run("血桐", { local: [T] }); out.otherSci = await run("Mallotus paniculatus 血桐", { on: true, cn: "白楸", mid }); out.mid = [mid[0].sci, mid[0].cn];
  await run("血桐", { local: [T] }); out.otherCn = await run("Macaranga tanarius 白楸", { on: true, local: [M] }); out.otherCnAsk = out.last;
  const during = []; await run("血桐", { local: [T] }); out.label = await run("Macaranga tanarius 流血桐", { on: true, mid: during }); out.during = canApply(during[1]); out.kept = names.old.get("1");
  out.again = await run("流血桐", { on: true, answer: { names: [{ ...T, cn: "流血桐" }] } });                       // Enter once more: now it is known there
  await run("血桐", { local: [T] }); out.alias = await run("Macaranga tanarius 流血桐", { on: true, local: [{ ...T, cn: "流血桐" }, { sci: "Aaa bbb", cn: "流血桐" }] });
  await run("Macaranga tanarius", { cn: "血桐" }); out.typedSci = await run("Macaranga tanarius 白楸", { on: true, local: [M] });          // the scientific name was typed: it stays
  await run("血桐", { local: [T] }); out.emptied = await run("", { on: true }); out.rare = await run("Aaa bbb 䓬\u{20BB7}");
  await run("血桐", { local: [T] }); out.same = await run("Macaranga tanarius 血桐", { on: true });
  out.bare = await run("Ficus hirta"); await run("Ficus pumila", { cn: "薜荔" }); out.stale = await run("Ficus obscura 薜荔", { on: true, meanwhile: () => { document.activeElement = fields[2]; } }); document.activeElement = null;
  // 仅分组: from field to field
  out.hand = await run("血桐", { local: [T], hand: true }); out.handNext = await run("血桐", { local: [T], hand: true, dec: { 2: { choice: "skip" } } }); out.handOpen = await run("血桐", { local: [T], hand: true, dec: { 2: { choice: "other", sci: "", cn: "某草" }, 3: { choice: "other", sci: "Ficus hirta", cn: "" } } }); out.handEmpty = await run("", { hand: true }); out.handNone = await run("血桐", { hand: true });
  out.fromList = await run("", { hand: true, filter: "unchosen", dec: { 1: { choice: "other", sci: "Ficus hirta", cn: "粗叶榕" } }, ids: ["1", "2", "3"] });         // chosen from the list: it has left this one already
  // the field shows at once that the species is in doubt: going back into it must not bring the old one back
  await run("血桐", { local: [T] }); answer = new Promise(r => setTimeout(() => r({ names: [] }), 5)); fields[1].value = "Macaranga tanarius 鬼针"; enter("1"); noteOther(card("1")); settleName("1"); out.atOnce = [fields[1].value, notes[1].textContent];
  await new Promise(r => setTimeout(r, 30));
  // three at a time, and a free lane is taken
  let now = 0, most = 0; const order = [], slow = (n, ms) => inLane(async () => { most = Math.max(most, ++now); await new Promise(r => setTimeout(r, ms)); now--; order.push(n); });
  await Promise.all([slow(1, 60), slow(2, 5), slow(3, 5), slow(4, 5), slow(5, 5)]); out.lanes = [most, order.at(-1), lanes.busy];
  out.handUnchosen = await run("血桐", { hand: true, filter: "unchosen", answer: { names: [T] } });
  delete out.last; console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_the_name_field(tmp_path):
    js = tmp_path / "name.js"
    js.write_text(NAME_HARNESS, encoding="utf-8")
    r = run_node(js, str(UI / "review.html"))
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    T, went = ["other", "Macaranga tanarius", "血桐"], {k: v["went"] for k, v in o.items() if isinstance(v, dict)}
    # Enter: on to the next group once this one has its species, else the cursor goes back to where the name ends
    assert went["latin"] == ["to2"] and went["empty"] == [] and went["atEnd"] == [] and went["unchosen"] == ["to2"]
    assert o["latin"]["name"] == "Ficus hirta 粗叶榕" and o["latin"]["note"] == ""
    assert o["local"]["asked"] == ["here"] and o["local"]["d"] == T and o["local"]["name"] == "Macaranga tanarius 血桐" and went["local"] == ["to2"]
    assert o["online"]["asked"] == ["here", "all"] and o["online"]["d"] == T and went["online"] == ["to2"]
    assert went["two"] == ["end1"] and o["two"]["d"] == ["other", "", "血桐"] and "2 个种都叫“血桐”" in o["two"]["note"] and o["two"]["toast"] == ""
    assert went["none"] == ["end1"] and o["none"]["name"] == "血桐" and o["none"]["note"] == "没有查到“血桐”的学名，请接着写上"
    assert went["failed"] == ["end1"] and "没能联网查" in o["failed"]["note"]
    assert went["gone"] == [] and o["gone"]["d"] == T and went["typing"] == []
    assert o["goneNone"]["toast"] == "#1：" + o["none"]["note"] and went["goneNone"] == []        # out of sight: told as well
    assert o["candidate"]["d"] == ["cand:1", "Macaranga tanarius", "血桐"] and o["candidate"]["name"] == ""        # it is one of the candidates
    # both names: they stay as typed
    assert o["pair"]["d"] == T and o["pair"]["asked"] == [] and o["pair"]["name"] == "Macaranga tanarius 血桐"
    assert o["ownName"]["d"] == ["other", "Ficus hirta", "五指毛桃"]                    # not the candidate's Chinese name
    assert o["finished"]["d"] == ["other", "Alchornea trewioides", "红背山麻秆"] and o["finishedAsk"] == "Alchornea trewioides" and o["finished"]["note"] == ""
    # one of them changed: what had been filled in follows, what was typed stays
    assert o["mid"] == ["Mallotus paniculatus", ""] and o["otherSci"]["d"] == ["other", "Mallotus paniculatus", "白楸"]
    assert o["otherCn"]["d"] == ["other", "Mallotus paniculatus", "白楸"] and o["otherCnAsk"] == "白楸"
    # the new Chinese name is not known: the species of the old one goes, and is offered; while that is not clear nothing can be moved
    assert o["label"]["d"] == ["other", "", "流血桐"] and "没有查到“流血桐”" in o["label"]["note"] and went["label"] == ["end1"]
    assert o["during"] is False and o["kept"] == "Macaranga tanarius" and o["again"]["d"] == ["other", "Macaranga tanarius", "流血桐"]
    assert o["alias"]["d"] == ["other", "Macaranga tanarius", "流血桐"]                    # it has several species, this one among them
    assert o["stale"]["name"] == "Ficus obscura"                                         # not the Chinese name of the species before
    assert o["typedSci"]["d"] == ["other", "Macaranga tanarius", "白楸"] and o["typedSci"]["asked"] == []
    assert o["emptied"]["d"] == [None, None, None] and o["rare"]["d"] == ["other", "Aaa bbb", "䓬\U00020BB7"]
    assert o["same"]["d"] == T and o["same"]["asked"] == [] and o["bare"]["note"] == "没有中文名，可以接着写上"
    # 仅分组
    assert went["hand"] == ["to2", "field2"] and went["handNext"] == ["to3", "field3"] and went["handEmpty"] == went["handOpen"] == ["to2", "field2"]
    assert went["handNone"] == went["handUnchosen"] == ["to2", "field2"] and o["handUnchosen"]["d"] == T        # nothing is waited for
    assert went["fromList"] == ["to2", "field2"] and o["atOnce"] == ["鬼针", ""] and o["lanes"] == [3, 1, 0]
    assert o["handNone"]["toast"] == "#1：没有查到“血桐”的学名，请接着写上"


def test_keys_while_a_name_is_looked_up():
    """Typed on too early, "s" must not skip the group whose name has just been typed."""
    s = page_text("review")
    keys = s[s.index("  const card = cards[state.focus];"):]
    guard = keys.index('if (speciesAwaited(card.dataset.id) && /^[1-9s]$|^Enter$|^Backspace$/i.test(e.key)) { e.preventDefault(); return; }')
    assert guard < keys.index('setChoice(id, "skip")') < keys.index("applyGroup(card.dataset.id)")


def test_click_on_what_is_chosen():
    """Only the click handler decides that: a number key or a line of 各来源排名 never takes a choice back."""
    s = (UI / "review.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert "back = c => { if (e.detail < 2 && down.was === c && !down.sel) clearChoice(id); }" in s
    keys = s[s.index('document.addEventListener("keydown", e => {\n  if ($("#pick").open) return;'):]
    assert 'e.key === "Backspace"' in keys[:3500] and keys[:3500].count("clearChoice") == 1
    assert 'data-act="clear"' in s and "取消选择" in s
