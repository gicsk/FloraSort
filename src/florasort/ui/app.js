/* FloraSort shared front-end helpers (SPEC 9). Vanilla ES2020, no build step, no CDN.
 *
 * Everything lives on window.PBI so pages (and the standalone review page) never clash on globals:
 *   PBI.api(method, path, body, {quiet})   JSON request; sends X-PBI: 1 on writes; toasts error.message
 *   PBI.upload(path, file, headers)        raw bytes + X-Filename (encodeURIComponent)
 *   PBI.pollJob(id, onUpdate)              polls /api/jobs/{id} every second until the job ends
 *   PBI.pickFolder(title, initial)         native folder dialog through POST /api/dialog/folder
 *   PBI.shell(active)                      top bar (nav + status pills, refreshed every 5 s),
 *                                          footer ("Powered by Pl@ntNet") and the 15 s heartbeat
 *   PBI.toast(msg, kind, {action, timeout})
 *   PBI.jobHtml(job) / PBI.renderJob(el, job)  staged progress panel used by every page
 */
(() => {
  "use strict";

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const FINAL = new Set(["done", "error", "cancelled"]);
  const UNSAFE = new Set(["POST", "PUT", "PATCH", "DELETE"]);

  class ApiError extends Error {
    constructor(status, code, message, detail = "") {
      super(message);
      this.status = status; this.code = code; this.detail = detail;
    }
  }

  const HTTP_MSG = {
    401: "会话已失效：请关闭此页，再从 FloraSort 程序打开",
    403: "请求被拒绝",
    404: "接口不存在（对应的功能模块可能尚未加载）",
    413: "上传内容过大",
    500: "程序内部错误，详情见日志",
    503: "该组件暂不可用",
  };

  // ---- HTTP ---------------------------------------------------------------------------------
  async function request(method, path, init, opts) {
    let r;
    try {
      r = await fetch(path, init);
    } catch (e) {
      const err = new ApiError(0, "OFFLINE", "无法连接到 FloraSort（程序可能已经退出）");
      if (!opts.quiet) toast(err.message, "error");
      throw err;
    }
    const text = await r.text();
    let data = null;
    if (text) { try { data = JSON.parse(text); } catch (e) { data = null; } }
    if (!r.ok) {
      const e = (data && data.error) || {};
      const msg = e.message || HTTP_MSG[r.status] || `请求失败（HTTP ${r.status}）`;
      const err = new ApiError(r.status, e.code || `HTTP_${r.status}`, msg, e.detail || "");
      if (!opts.quiet) toast(msg, "error");
      throw err;
    }
    return data ?? {};
  }

  /** JSON API call. Writes carry X-PBI: 1 (required by the server's CSRF guard). */
  function api(method, path, body = null, opts = {}) {
    method = method.toUpperCase();
    const headers = { "Accept": "application/json" };
    const init = { method, headers, credentials: "same-origin", cache: "no-store" };
    if (UNSAFE.has(method)) headers["X-PBI"] = "1";
    if (body !== null && body !== undefined) {
      headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    return request(method, path, init, opts);
  }

  /** Raw upload (application/octet-stream); the file name goes in X-Filename, URI-encoded. */
  function upload(path, file, extraHeaders = {}, opts = {}) {
    const headers = {
      "Accept": "application/json", "X-PBI": "1", "Content-Type": "application/octet-stream",
      "X-Filename": encodeURIComponent(file.name || "upload.bin"),
    };
    for (const [k, v] of Object.entries(extraHeaders || {}))
      if (v !== null && v !== undefined && v !== "") headers[k] = encodeURIComponent(String(v));
    return request("POST", path, { method: "POST", headers, body: file, credentials: "same-origin", cache: "no-store" }, opts);
  }

  /** Poll a job every `interval` ms until it ends. Resolves with the final job (any state);
   * rejects only when the job is unknown (404) or the server stays unreachable. `.stop()` ends it. */
  function pollJob(id, onUpdate, { interval = 1000 } = {}) {
    let stopped = false, fails = 0;
    const p = new Promise((resolve, reject) => {
      const tick = async () => {
        if (stopped) return;
        try {
          const job = await api("GET", `/api/jobs/${encodeURIComponent(id)}`, null, { quiet: true });
          fails = 0;
          try { onUpdate && onUpdate(job); } catch (e) { console.error(e); }
          if (FINAL.has(job.state)) { resolve(job); return; }
        } catch (e) {
          if (e.status === 404 || ++fails >= 30) { reject(e); return; }
        }
        setTimeout(tick, interval);
      };
      tick();
    });
    p.stop = () => { stopped = true; };
    return p;
  }

  async function cancelJob(id) {
    await api("POST", `/api/jobs/${encodeURIComponent(id)}/cancel`, {});
    toast("已请求取消，当前步骤结束后停止");
  }

  /** Native folder picker; null when cancelled or unavailable (the user can paste a path). */
  async function pickFolder(title = "选择文件夹", initial = null) {
    try {
      const r = await api("POST", "/api/dialog/folder", { title, initial: initial || null });
      return r.path || null;
    } catch (e) {
      return null;
    }
  }

  async function openPath(path) {
    if (!path) return;
    await api("POST", "/api/open", { path });
  }

  /** Pasted Windows paths often come wrapped in quotes ("Copy as path"). */
  function stripQuotes(s) {
    return String(s ?? "").trim().replace(/^["'“”‘’]+|["'“”‘’]+$/g, "").trim();
  }

  // ---- formatting ---------------------------------------------------------------------------
  const nf = new Intl.NumberFormat("zh-CN");
  const fmtNum = n => (n === null || n === undefined || n === "" || Number.isNaN(+n)) ? "—" : nf.format(+n);
  function fmtMB(mb) {
    if (mb === null || mb === undefined || Number.isNaN(+mb)) return "—";
    mb = +mb;
    return mb >= 1024 ? `${(mb / 1024).toFixed(mb >= 10240 ? 0 : 1)} GB` : `${Math.round(mb)} MB`;
  }
  const fmtBytes = b => (b === null || b === undefined) ? "—" : fmtMB(+b / 1048576);
  function fmtEta(s) {
    if (s === null || s === undefined || !Number.isFinite(+s) || +s < 0) return "";
    s = Math.round(+s);
    if (s < 10) return "不到 10 秒";
    if (s < 60) return `约 ${s} 秒`;
    if (s < 3600) return `约 ${Math.floor(s / 60)} 分 ${s % 60} 秒`;
    return `约 ${Math.floor(s / 3600)} 小时 ${Math.round((s % 3600) / 60)} 分`;
  }
  /** "2026-11-18T10:20:00" (now_iso) or the old plant-id run stamp "20261118-1020" -> "2026-11-18 10:20". */
  function fmtTime(iso) {
    if (!iso) return "—";
    const s = String(iso);
    const old = s.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/);
    return old ? `${old[1]}-${old[2]}-${old[3]} ${old[4]}:${old[5]}` : s.replace("T", " ").slice(0, 16);
  }
  const pct = (done, total) => total ? Math.max(0, Math.min(100, Math.round(100 * done / total))) : 0;
  const STATE_ZH = { queued: "排队中", running: "进行中", done: "已完成", error: "出错", cancelled: "已取消" };
  const STATE_CLS = { queued: "", running: "info", done: "ok", error: "bad", cancelled: "warn" };

  // ---- toasts -------------------------------------------------------------------------------
  function toast(msg, kind = "info", { action = null, timeout = null } = {}) {
    let box = $(".toasts");
    if (!box) {
      box = document.createElement("div");
      box.className = "toasts"; box.setAttribute("role", "status"); box.setAttribute("aria-live", "polite");
      document.body.appendChild(box);
    }
    while (box.children.length >= 4) box.firstElementChild.remove();
    const t = document.createElement("div");
    t.className = `toast ${kind === "info" || kind === "ok" ? "" : kind}`;
    const span = document.createElement("span");
    span.textContent = msg;
    t.appendChild(span);
    if (action) {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = action.label;
      b.onclick = () => { t.remove(); action.fn(); };
      t.appendChild(b);
    }
    const x = document.createElement("button");
    x.type = "button"; x.className = "x"; x.textContent = "×"; x.title = "关闭"; x.onclick = () => t.remove();
    t.appendChild(x);
    box.appendChild(t);
    setTimeout(() => t.remove(), timeout ?? (kind === "error" ? 9000 : action ? 9000 : 5000));
    return t;
  }

  /** Run `fn` with the button disabled and spinning; errors are already toasted by api(). */
  async function busy(btn, fn) {
    if (btn) { btn.disabled = true; btn.classList.add("busy"); }
    try { return await fn(); }
    catch (e) { if (!(e instanceof ApiError)) { console.error(e); toast(String(e.message || e), "error"); } return undefined; }
    finally { if (btn) { btn.disabled = false; btn.classList.remove("busy"); } }
  }

  // ---- job panel ----------------------------------------------------------------------------
  function isByteStage(st) {
    return /download|下载/i.test(`${st.key || ""} ${st.label || ""}`) && (st.total || 0) > 100000;
  }
  function stageCount(st) {
    if (st.total === null || st.total === undefined) return st.done ? fmtNum(st.done) : "";
    if (isByteStage(st)) return `${fmtBytes(st.done)} / ${fmtBytes(st.total)}`;
    return `${fmtNum(st.done)} / ${fmtNum(st.total)}`;
  }

  function jobHtml(job, { cancel = true, title = null } = {}) {
    if (!job) return "";
    const stages = job.stages || [];
    const curIdx = stages.findIndex(s => s.key === job.stage);
    const active = !FINAL.has(job.state);
    const rows = stages.map((st, i) => {
      const cur = active && i === curIdx;
      const finished = job.state === "done" || (curIdx >= 0 && i < curIdx);
      let bar;
      if (st.total) bar = `<div class="progress${job.state === "error" && cur ? " err" : ""}"><i style="width:${finished ? 100 : pct(st.done, st.total)}%"></i></div>`;
      else if (cur && job.state === "running") bar = `<div class="progress indet"><i></i></div>`;
      else bar = `<div class="progress"><i style="width:${finished ? 100 : 0}%"></i></div>`;
      return `<span class="lbl${cur ? " cur" : ""}">${esc(st.label || st.key)}</span>${bar}<span class="cnt">${esc(stageCount(st))}</span>`;
    }).join("");
    const eta = active && job.eta_s ? `<span class="muted small">剩余 ${esc(fmtEta(job.eta_s))}</span>` : "";
    const summary = (job.summary || []).map(x => `<div class="job-msg">${esc(x)}</div>`).join("");
    const warns = (job.warnings || []);
    const warnHtml = warns.length ? (warns.length > 3
      ? `<details><summary class="warn-text small">${warns.length} 条警告</summary><ul class="job-warn">${warns.map(w => `<li>${esc(w)}</li>`).join("")}</ul></details>`
      : `<ul class="job-warn">${warns.map(w => `<li>${esc(w)}</li>`).join("")}</ul>`) : "";
    const err = job.error ? `<div class="notice bad job-err"><b>${esc(job.error.message || "任务出错")}</b>${job.error.code ? ` <span class="small">（${esc(job.error.code)}）</span>` : ""}${job.error.detail ? `<details><summary class="small">详情</summary><div class="mono small">${esc(job.error.detail)}</div></details>` : ""}</div>` : "";
    return `<div class="job" data-job="${esc(job.id)}">
      <div class="job-head"><b>${esc(title || job.title || job.kind)}</b>
        <span class="badge ${STATE_CLS[job.state] || ""}">${esc(STATE_ZH[job.state] || job.state)}</span>${eta}
        <span class="spacer"></span>
        ${cancel && active ? `<button class="sm danger" data-job-cancel="${esc(job.id)}">取消</button>` : ""}</div>
      ${job.notice ? `<div class="notice info small">${esc(job.notice)}</div>` : ""}
      ${job.message ? `<div class="job-msg">${esc(job.message)}</div>` : ""}
      ${rows ? `<div class="stages">${rows}</div>` : ""}
      ${summary}${warnHtml}${err}
    </div>`;
  }

  function renderJob(el, job, opts) {
    if (!el) return;
    // keep an open <details> open across refreshes
    const open = !!el.querySelector("details[open]");
    el.innerHTML = jobHtml(job, opts);
    if (open) el.querySelectorAll("details").forEach(d => { d.open = true; });
  }

  document.addEventListener("click", async e => {
    const b = e.target.closest("[data-job-cancel]");
    if (!b) return;
    e.preventDefault();
    if (!confirm("确定取消这个任务吗？已完成的部分会保留。")) return;
    await busy(b, () => cancelJob(b.dataset.jobCancel));
  });

  // ---- shell: top bar, footer, status, heartbeat --------------------------------------------
  const NAV = [
    ["batches", "/", "批次"],
    ["checklists", "/checklists.html", "名录"],
    ["library", "/library.html", "参考图库"],
    ["models", "/models.html", "本地模型"],
    ["settings", "/settings.html", "设置"],
  ];
  const LEAF = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 19c0-8 5-13 15-14-1 10-6 15-14 15"/><path d="M5 19 13 11"/></svg>`;
  const statusListeners = [];
  let lastStatus = null, statusTimer = null, jobsOpen = false, jobsTimer = null;

  function shell(active) {
    const top = document.createElement("header");
    top.className = "topbar";
    top.innerHTML = `<a class="brand" href="/">${LEAF}FloraSort</a>
      <nav class="nav">${NAV.map(([k, href, label]) => `<a href="${href}"${k === active ? ' class="on" aria-current="page"' : ""}>${label}</a>`).join("")}</nav>
      <span class="spacer"></span>
      <span class="pills" id="pbi-pills"><span class="pill">正在连接…</span></span>`;
    document.body.prepend(top);
    const foot = document.createElement("footer");
    foot.className = "foot";
    foot.innerHTML = `<span>Powered by <a class="pn" href="https://plantnet.org" target="_blank" rel="noopener noreferrer">Pl@ntNet</a></span>
      <span>本地模型 <a href="https://huggingface.co/imageomics/bioclip-2" target="_blank" rel="noopener noreferrer">BioCLIP</a>（Imageomics）</span>
      <span>学名 <a href="https://powo.science.kew.org/" target="_blank" rel="noopener noreferrer">WCVP</a>（Kew）</span>
      <span id="pbi-version">FloraSort</span><span>开源软件 · GPL v3</span>
      <a href="/settings.html#about">第三方声明与引用</a><span class="spacer"></span><span id="pbi-datadir" class="path"></span>`;
    document.body.appendChild(foot);
    refreshStatus();
    statusTimer = setInterval(() => { if (!document.hidden) refreshStatus(); }, 5000);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshStatus(); });
    startHeartbeat();
    document.addEventListener("click", e => {
      if (e.target.closest("#pbi-jobs")) { toggleJobs(); return; }
      if (jobsOpen && !e.target.closest(".job-list")) toggleJobs(false);
    });
  }

  function onStatus(fn) {
    statusListeners.push(fn);
    if (lastStatus) { try { fn(lastStatus); } catch (e) { console.error(e); } }
  }

  async function refreshStatus() {
    let st = null, err = null;
    try { st = await api("GET", "/api/status", null, { quiet: true }); }
    catch (e) { st = null; err = e; }
    lastStatus = st || lastStatus;
    renderPills(st, err);
    if (st) {
      const v = $("#pbi-version"); if (v) v.textContent = `FloraSort v${st.version || ""}`;
      const d = $("#pbi-datadir"); if (d) { d.textContent = st.data_dir ? `数据目录 ${st.data_dir}` : ""; }
      statusListeners.forEach(fn => { try { fn(st); } catch (e) { console.error(e); } });
    }
    return st;
  }

  /** "bioclip-2.5" -> "BioCLIP 2.5": the short_title of resources/models.json, also for a model that is no longer listed. */
  const modelName = id => id === "bioclip-1" ? "BioCLIP（2024）" : String(id || "").replace(/^bioclip-(?=\d)/, "BioCLIP ");

  function bioclipPill(b) {
    if (!b) return `<a class="pill" href="/models.html">BioCLIP —</a>`;
    const model = b.active_model;
    if (b.runtime === "installing") return `<a class="pill info" href="/models.html">BioCLIP 安装中</a>`;
    if (b.runtime === "error") return `<a class="pill bad" href="/models.html" title="运行环境出错">BioCLIP 出错</a>`;
    if (!model || b.runtime !== "ready")
      return `<a class="pill" href="/models.html" title="可选：安装本地模型后参与打分">BioCLIP 未安装</a>`;
    if (b.enabled === false) return `<a class="pill" href="/settings.html#bioclip" title="在设置里关闭了">BioCLIP 已关闭</a>`;
    if (b.available === false) return `<a class="pill bad" href="/models.html" title="装好了，但现在用不了，见“本地模型”页">BioCLIP 不可用</a>`;
    const worker = { starting: "启动中", ready: "已加载", busy: "计算中", error: "出错" }[b.worker] || "";
    const cls = b.worker === "error" ? "bad" : (b.worker === "busy" || b.worker === "starting") ? "info" : "ok";
    const dev = b.device ? ` · ${b.device === "cuda" ? "GPU" : b.device.toUpperCase()}` : "";
    return `<a class="pill ${cls}" href="/models.html" title="${esc(b.device_name || "")}">${esc(modelName(model))}${worker && " " + worker}${esc(dev)}</a>`;
  }

  function renderPills(st, err = null) {
    const el = $("#pbi-pills");
    if (!el) return;
    if (!st) {
      el.innerHTML = !err || err.code === "OFFLINE"
        ? `<span class="pill bad" title="无法访问 /api/status，程序可能已经退出">未连接到程序</span>`
        : `<span class="pill bad" title="${esc(err.message)}">状态读取失败</span>`;
      return;
    }
    const pn = st.plantnet || {}, ba = st.botai || {};
    const pnPill = !pn.configured
      ? `<a class="pill warn" href="/settings.html#keys">Pl@ntNet 未设置 key</a>`
      : pn.remaining === null || pn.remaining === undefined
        ? `<a class="pill" href="/settings.html#keys" title="今天识别一次后，这里显示剩余次数">Pl@ntNet 已设置</a>`
        : `<a class="pill ${pn.remaining < 50 ? "warn" : ""}" href="/settings.html#keys" title="今日剩余次数，更新于 ${esc(fmtTime(pn.as_of))}${pn.reset ? `；${esc(pn.reset)} 重置` : ""}">Pl@ntNet 剩余 ${fmtNum(pn.remaining)}</a>`;
    const limit = ba.clip_limit || 100;
    const left = Math.max(0, limit - (ba.clip_used_today || 0));
    const baPill = !ba.configured ? ""
      : `<a class="pill ${ba.clip_exhausted || left === 0 ? "bad" : ""}" href="/settings.html#keys" title="${ba.clip_exhausted ? "BotAI 拒绝过请求（已达上限），今天不再重试" : `今日剩余次数，每天 ${limit} 次，由本机计数`}">${ba.clip_exhausted ? "Bot.CLIP 已达上限" : `Bot.CLIP 剩余 ${left}`}</a>`;
    const bd = st.baidu || {};               // what is left of it is never known: only shown when it is used up
    const bdPill = bd.configured && bd.refused && bd.enabled !== false
      ? `<a class="pill bad" href="/settings.html#keys" title="百度在 ${esc(fmtTime(bd.refused))} 回复次数已用完。开通付费后，下次识别会自动再用；不想付费就在“设置 → 识别”里取消百度">百度次数已用完</a>` : "";
    const n = (st.jobs && st.jobs.active) || 0;
    const jobPill = n ? `<button class="pill info" id="pbi-jobs" type="button" title="查看后台任务">后台任务 ${n}</button>` : "";
    if (!n && jobsOpen) toggleJobs(false);          // the button that would close the list is gone
    const un = st.unavailable && typeof st.unavailable === "object" ? Object.keys(st.unavailable) : [];
    const unPill = un.length
      ? `<span class="pill warn" title="这些组件没能加载，相关功能暂不可用（详情见日志）：${esc(un.join("、"))}">${un.length} 个组件不可用</span>` : "";
    el.innerHTML = pnPill + bdPill + baPill + bioclipPill(st.bioclip) + jobPill + unPill;
  }

  async function toggleJobs(force) {
    jobsOpen = force === undefined ? !jobsOpen : force;
    let box = $(".job-list");
    clearInterval(jobsTimer);
    if (!jobsOpen) { if (box) box.remove(); return; }
    if (!box) {
      box = document.createElement("div");
      box.className = "job-list";
      $(".topbar").appendChild(box);
    }
    const fill = async () => {
      let jobs = [];
      try { jobs = await api("GET", "/api/jobs?active=1", null, { quiet: true }); }
      catch (e) { box.innerHTML = `<p class="err-text small">无法读取任务列表：${esc(e.message)}</p>`; return; }
      box.innerHTML = jobs.length ? jobs.map(j => jobHtml(j)).join("") : `<p class="muted small">没有正在运行的任务。</p>`;
    };
    await fill();
    jobsTimer = setInterval(() => { if (jobsOpen) fill(); }, 1500);
  }

  function startHeartbeat() {
    // The browser fallback exits when no page has called in for ui.auto_exit_s seconds.
    const beat = () => api("POST", "/api/heartbeat", {}, { quiet: true }).catch(() => {});
    beat();
    setInterval(beat, 15000);
  }

  // ---- small utilities used by several pages ------------------------------------------------
  const qs = name => new URLSearchParams(location.search).get(name);
  function setBusyText(el, html) { if (el) el.innerHTML = html; }
  function errorBox(e, what = "加载") {
    return `<div class="notice bad">${esc(what)}失败：${esc(e && e.message ? e.message : e)}</div>`;
  }
  function store(key, value) {
    try {
      if (value === undefined) return localStorage.getItem("pbi." + key);
      if (value === null) localStorage.removeItem("pbi." + key); else localStorage.setItem("pbi." + key, value);
    } catch (e) { /* storage may be unavailable */ }
    return null;
  }

  /** Show a job's staged progress in `el` until it ends; toasts the outcome.
   * opts: {title, onDone(job), onEnd(job), doneToast: string | (job) => string, cancel} */
  function trackJob(el, jobId, opts = {}) {
    if (!jobId) return null;
    const { title = null, onDone = null, onEnd = null, doneToast = null, cancel = true } = opts;
    if (el) el.innerHTML = `<p class="muted small">正在读取任务进度…</p>`;
    const poll = pollJob(jobId, job => renderJob(el, job, { title, cancel }));
    poll.then(job => {
      const name = title || job.title || "任务";
      if (job.state === "done") {
        if (doneToast) toast(typeof doneToast === "function" ? doneToast(job) : doneToast, "ok");
        if (onDone) onDone(job);
      } else if (job.state === "error") {
        toast(`${name}出错：${(job.error || {}).message || "未知错误"}`, "error");
      } else if (job.state === "cancelled") {
        toast(`${name}已取消`, "warn");
      }
      if (onEnd) onEnd(job);
    }).catch(e => {
      if (el) el.innerHTML = errorBox(e, "读取任务进度");
      if (onEnd) { try { onEnd({ id: jobId, state: "unknown", error: { message: e.message } }); } catch (err) { console.error(err); } }
    });
    return poll;
  }

  // ---- API key editor (wizard + settings) -----------------------------------------------------
  function keyStateHtml(name, st, brief = false) {
    if (!st) return `<span class="muted">状态未知</span>`;
    if (!st.set) return `<span class="badge">未设置</span>`;
    const tail = st.last4 ? `••••${esc(st.last4)}` : "已设置";
    if (brief) return `<span class="badge ok">${tail}</span>`;
    if (st.source === "env")
      return `<span class="badge ok">${tail}</span> <span class="hint">来自环境变量 ${esc(name.toUpperCase())}（优先于这里保存的 key）</span>`;
    return `<span class="badge ok">${tail}</span> <span class="hint">已加密保存在本机</span>`;
  }

  /** Mount a write-only key editor into `el`. The saved key is never shown, only its last 4 chars.
   * opts: {onChange(status), onResult(test answer), before() = async, runs before every test, placeholder,
   * second: {name, label, placeholder}: a service with two keys (Baidu), tested and saved together; label: of the first}.
   * Returns {refresh(), status, typed(), submit()}: is there a key in the field that is not saved; test and
   * save it (true when it was saved). */
  function keyEditor(el, name, opts = {}) {
    if (!el) return null;
    const { onChange = null, onResult = null, before = null, placeholder = "粘贴 API key", label = "", second = null } = opts;
    const names = second ? [name, second.name] : [name], field = (cls, text) =>
      `<input type="password" class="${cls}" autocomplete="off" spellcheck="false" placeholder="${esc(text)}" aria-label="${esc(text)}" style="flex:1;min-width:220px">`;
    el.classList.add("key-editor");
    el.innerHTML = `<div class="key-state small">正在读取…</div>
      <div class="row" style="margin-top:6px">
        ${field("key-in", placeholder)}${second ? field("key-in2", second.placeholder) : ""}
        <button type="button" class="primary" data-k="save">测试并保存</button>
        <button type="button" data-k="test" title="测试已经保存的 key">测试已保存的</button>
        <button type="button" class="danger" data-k="del">删除</button>
      </div>
      <div class="key-out"></div>`;
    const input = $(".key-in", el), input2 = $(".key-in2", el), out = $(".key-out", el), stateEl = $(".key-state", el);
    let status = null;
    const saved = {};                      // name -> status of each key
    const show = part => {
      Object.assign(saved, part);
      const each = names.map(n => saved[n] || { set: false }), st = second ? { ...each[0], set: each.every(s => s.set) } : each[0];
      status = st;
      stateEl.innerHTML = !second || !each.some(s => s.set) ? keyStateHtml(name, st)
        : names.map((n, i) => `${esc(i ? second.label : label)} ${keyStateHtml(n, each[i], !i && each[0].source === each[1].source)}`).join(" &nbsp; ");
      $('[data-k="test"]', el).disabled = !st.set;
      $('[data-k="del"]', el).disabled = !each.some(s => s.set && s.source !== "env");
      if (onChange) onChange(st);
    };
    const refresh = async () => {
      try { show(await api("GET", "/api/secrets", null, { quiet: true })); }
      catch (e) { stateEl.innerHTML = `<span class="err-text">无法读取 key 状态：${esc(e.message)}</span>`; }
    };
    const result = (r, extra = "") => {
      if (onResult) onResult(r);
      out.innerHTML = r.ok
        ? `<div class="notice ok small">✓ ${esc(r.message || "Key 有效")}${extra}</div>`
        : `<div class="notice bad small">✗ ${esc(r.message || "Key 无效")}${r.code ? `（${esc(r.code)}）` : ""}${extra}</div>`;
    };
    /** values: one per key, "" = keep the saved one */
    const save = async values => {
      for (const [i, value] of values.entries())
        if (value) { show({ [names[i]]: await api("PUT", `/api/secrets/${encodeURIComponent(names[i])}`, { value }) }); [input, input2][i].value = ""; }
    };
    const question = values => second ? { value: values[0] || null, secret: values[1] || null } : { value: values[0] || null };
    const submit = async () => {
      const values = [input, input2].filter(Boolean).map(x => stripQuotes(x.value));
      const missing = values.findIndex((v, i) => !v && (!second || !(saved[names[i]] || {}).set || !values.some(Boolean)));
      if (missing >= 0) { toast(second ? `请粘贴 ${label} 和 ${second.label}` : "请先粘贴 key", "warn"); [input, input2][missing].focus(); return false; }
      let done = false;
      await busy($('[data-k="save"]', el), async () => {
        out.innerHTML = `<p class="muted small">正在联网测试…</p>`;
        let r;
        try {
          if (before) await before();
          r = await api("POST", `/api/secrets/${encodeURIComponent(name)}/test`, question(values), { quiet: true });
        }
        catch (err) { r = { ok: false, message: `无法测试：${err.message}`, code: err.code }; }
        if (r.ok) { await save(values); done = true; result(r, "，已保存"); return; }
        result(r);
        const force = document.createElement("button");
        force.type = "button"; force.className = "sm"; force.textContent = "仍然保存";
        force.title = "网络不通时也可以先保存，之后再测试";
        force.onclick = () => busy(force, async () => { await save(values); out.innerHTML = `<div class="notice small">已保存（未通过测试）。</div>`; });
        out.firstElementChild.append(" ", force);
      });
      return done;
    };
    el.addEventListener("click", async e => {
      const b = e.target.closest("button[data-k]");
      if (!b) return;
      const k = b.dataset.k;
      if (k === "save") await submit();
      else if (k === "test") {
        await busy(b, async () => {
          out.innerHTML = `<p class="muted small">正在联网测试…</p>`;
          try {
            if (before) await before();
            result(await api("POST", `/api/secrets/${encodeURIComponent(name)}/test`, question([]), { quiet: true }));
          }
          catch (err) { result({ ok: false, message: `无法测试：${err.message}`, code: err.code }); }
        });
      } else if (k === "del") {
        if (!confirm("删除保存的 key？之后需要重新粘贴。")) return;
        await busy(b, async () => {
          for (const n of names) show({ [n]: await api("DELETE", `/api/secrets/${encodeURIComponent(n)}`) });
          out.innerHTML = `<div class="notice small">已删除。</div>`;
        });
      }
    });
    el.addEventListener("keydown", e => { if (e.key === "Enter" && e.target.matches("input")) $('[data-k="save"]', el).click(); });
    refresh();
    return { refresh, submit, typed: () => [input, input2].some(x => x && stripQuotes(x.value)), get status() { return status; } };
  }

  // ---- editable list of folders (wizard + library) ---------------------------------------------
  /** opts: {pickTitle, placeholder, onChange(paths)}; returns {get(), set(paths), typed()}. get() also adds what is
   * typed in the field; typed(): is there such a text. */
  function pathList(el, paths = [], opts = {}) {
    const { pickTitle = "选择文件夹", placeholder = "粘贴文件夹路径，回车添加", onChange = null } = opts;
    let items = [...(paths || [])];
    el.innerHTML = `<ul class="plist"></ul>
      <div class="row"><input type="text" class="pl-in" placeholder="${esc(placeholder)}" spellcheck="false" style="flex:1;min-width:220px">
        <button type="button" data-pl="add">添加</button><button type="button" data-pl="pick">选择文件夹…</button></div>`;
    const ul = $(".plist", el), input = $(".pl-in", el);
    const draw = () => {
      ul.innerHTML = items.length ? items.map((p, i) => `<li><span class="path">${esc(p)}</span>
          <button type="button" class="sm ghost" data-pl="open" data-i="${i}" title="在资源管理器中打开">打开</button>
          <button type="button" class="sm danger" data-pl="del" data-i="${i}">移除</button></li>`).join("")
        : `<li class="muted small">还没有添加文件夹。</li>`;
      if (onChange) onChange([...items]);
    };
    const add = p => {
      p = stripQuotes(p);
      if (p.length > 3) p = p.replace(/[\\/]+$/, "");   // keep a bare drive root such as D:\
      if (!p) return;
      if (items.some(x => x.toLowerCase() === p.toLowerCase())) { input.value = ""; toast("这个文件夹已经在列表里了", "warn"); return; }
      items.push(p); input.value = ""; draw();
    };
    el.addEventListener("click", async e => {
      const b = e.target.closest("button[data-pl]");
      if (!b) return;
      const k = b.dataset.pl;
      if (k === "add") add(input.value);
      else if (k === "pick") { const p = await pickFolder(pickTitle, items[items.length - 1] || null); if (p) add(p); }
      else if (k === "del") { items.splice(+b.dataset.i, 1); draw(); }
      else if (k === "open") openPath(items[+b.dataset.i]).catch(() => {});
    });
    input.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); add(input.value); } });
    draw();
    return { get: () => { if (stripQuotes(input.value)) add(input.value); return [...items]; },
             set: list => { items = [...(list || [])]; draw(); }, typed: () => !!stripQuotes(input.value) };
  }

  // ---- archive root picker (wizard + library) --------------------------------------------------
  /** <select> for library.archive_root with the server's three states (SPEC 4.10, PUT /api/library):
   * null = follow the first root (the default), "" = none, a path = chosen on purpose.
   * Returns {fill(roots), load(serverValue, roots), choose(path), value()}; value() is what to PUT. */
  function archivePicker(sel) {
    const same = (a, b) => String(a || "").toLowerCase() === String(b || "").toLowerCase();
    let cur = null, roots = [];
    const fill = (rs = roots) => {
      roots = [...(rs || [])];
      const want = cur === null ? (roots[0] || "") : cur;
      const opts = [...roots];
      if (want && !opts.some(r => same(r, want))) opts.push(want);
      sel.innerHTML = `<option value="">不设置</option>` + opts.map(r =>
        `<option value="${esc(r)}">${esc(r)}${cur === null && same(r, roots[0]) ? "（默认：第一个根目录）" : ""}</option>`).join("");
      sel.value = want ? (opts.find(r => same(r, want)) || "") : "";
    };
    sel.addEventListener("change", () => {
      cur = sel.value && same(sel.value, roots[0]) ? null : sel.value;
      fill();
    });
    return {
      fill,
      /** Adopt the server's value; one equal to roots[0] counts as the default so it keeps following. */
      load(value, rs) {
        roots = [...(rs || [])];
        cur = (typeof value !== "string" || (value && same(value, roots[0]))) ? null : value;
        fill(roots);
      },
      choose(path) { cur = path && same(path, roots[0]) ? null : (path || ""); fill(); },
      value: () => cur,
    };
  }

  // ---- checklist import report (checklists + wizard) -------------------------------------------
  function checklistReportHtml(r) {
    if (!r) return "";
    const syn = Array.isArray(r.synonyms) ? r.synonyms : [];
    const unres = Array.isArray(r.unresolved) ? r.unresolved : [];
    const niw = Array.isArray(r.not_in_wcvp) ? r.not_in_wcvp : [];
    const stat = (n, label, warn = false) => +n ? `<div class="stat"><b${warn ? ` class="warn-text"` : ""}>${fmtNum(n)}</b><span>${label}</span></div>` : "";
    const list = (items, fn, max = 300) => `<div class="scroll-list"><ul class="plain">${items.slice(0, max).map(fn).join("")}</ul>${
      items.length > max ? `<p class="muted small">… 另有 ${items.length - max} 条</p>` : ""}</div>`;
    return `<div class="report">
      <div class="stats">
        <div class="stat"><b>${fmtNum(r.lines)}</b><span>行</span></div>
        <div class="stat"><b>${fmtNum(r.species)}</b><span>个物种</span></div>
        ${stat(syn.length, "异名 → 现行名")}${stat(unres.length, "无法识别的行", true)}${stat(r.cn_only_resolved, "只写中文名、已反查学名")}
        ${stat(r.duplicates, "重复")}${stat(niw.length, "WCVP 里查不到")}
      </div>
      <p class="hint">编码 ${esc(r.encoding || "—")} · 已保存为“${esc(r.name || r.id || "")}”</p>
      ${syn.length ? `<h3>异名已换成现行名（${syn.length}）</h3>${list(syn, s => `<li><i>${esc(s.input)}</i> → <i>${esc(s.accepted)}</i></li>`)}` : ""}
      ${unres.length ? `<h3 class="warn-text">无法识别的行（${unres.length}）</h3>${list(unres, u => `<li><span class="muted">第 ${esc(u.line)} 行</span> ${esc(u.text)}</li>`)}` : ""}
      ${niw.length ? `<h3>WCVP 里查不到（保留原名，${niw.length}）</h3>${list(niw, n => `<li><i>${esc(typeof n === "string" ? n : n.sci || n.text || JSON.stringify(n))}</i></li>`)}` : ""}
    </div>`;
  }

  // ---- hardware summary (wizard + models) ------------------------------------------------------
  function hardwareHtml(hw) {
    if (!hw) return `<p class="muted small">没有硬件信息。</p>`;
    const gpus = Array.isArray(hw.gpus) ? hw.gpus : [];
    const gpu = gpus.length
      ? gpus.map(g => `${esc(g.name || "未知显卡")}${g.vram_mb ? `（显存 ${fmtMB(g.vram_mb)}）` : ""}${g.driver ? ` · 驱动 ${esc(g.driver)}` : ""}`).join("<br>")
      : "没有检测到独立显卡";
    return `<dl class="kv">
      <dt>显卡</dt><dd>${gpu}</dd>
      <dt>内存</dt><dd>${fmtMB(hw.ram_mb)}</dd>
      <dt>CPU</dt><dd>${hw.cpus ? `${esc(hw.cpus)} 线程` : "—"}</dd>
      <dt>数据盘剩余</dt><dd>${fmtMB(hw.disk_free_mb)}</dd></dl>`;
  }
  const VARIANT_ZH = { cu128: "GPU 版（CUDA 12.8）", cpu: "CPU 版" };
  /** Recommendation box; `models` (optional) maps ids to titles. */
  function recommendHtml(rec, models = []) {
    if (!rec) return "";
    const title = id => ((models || []).find(m => m.id === id) || {}).title || id;
    const notes = Array.isArray(rec.notes) ? rec.notes : [];
    const head = rec.model_id
      ? `推荐：<b>${esc(title(rec.model_id))}</b>${rec.fp16 ? "（fp16）" : ""}，运行环境用 <b>${esc(VARIANT_ZH[rec.runtime_variant] || rec.runtime_variant || "—")}</b>`
      : `这台电脑不建议安装本地模型。`;
    return `<div class="notice ok">${head}${notes.length ? `<ul>${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}</div>`;
  }

  const MODEL_STATE_ZH = { installed: "已安装", partial: "下载未完成", not_installed: "未安装", installing: "安装中" };
  function modelBadges(m, recommendedId = null) {
    const out = [];
    if (m.active) out.push(`<span class="badge solid">当前</span>`);
    if (recommendedId && m.id === recommendedId) out.push(`<span class="badge ok">推荐</span>`);
    out.push(m.calibrated ? `<span class="badge ok" title="融合参数和置信度规则用本项目的盲测校准过">已校准</span>`
                          : `<span class="badge" title="融合参数沿用 BioCLIP 2 的，结果会标“未校准”">未校准</span>`);
    if (m.experimental) out.push(`<span class="badge warn">实验性</span>`);
    return out.join(" ");
  }
  function modelReqText(m) {
    const r = m.requires || {};
    const parts = [];
    if (r.vram_gb) parts.push(`显存 ${r.vram_gb} GB`);
    if (r.ram_gb) parts.push(`内存 ${r.ram_gb} GB`);
    if (r.disk_gb) parts.push(`磁盘 ${r.disk_gb} GB`);
    return parts.join(" · ");
  }

  /** <input type=file> + drag-and-drop zone. opts: {accept, onFile(file)} */
  function dropZone(el, opts = {}) {
    const { accept = "", onFile = () => {}, label = "把文件拖到这里，或" } = opts;
    el.classList.add("drop");
    el.innerHTML = `${esc(label)} <label class="btn sm" style="display:inline-flex">选择文件…<input type="file" accept="${esc(accept)}" hidden></label>
      <div class="hint drop-name"></div>`;
    const input = $("input[type=file]", el);
    const pick = f => { if (!f) return; $(".drop-name", el).textContent = `${f.name} · ${fmtBytes(f.size)}`; onFile(f); };
    input.addEventListener("change", () => { pick(input.files[0]); input.value = ""; });
    el.addEventListener("dragover", e => { e.preventDefault(); el.classList.add("over"); });
    el.addEventListener("dragleave", () => el.classList.remove("over"));
    el.addEventListener("drop", e => { e.preventDefault(); el.classList.remove("over"); pick(e.dataTransfer.files[0]); });
    return el;
  }

  window.PBI = {
    $, $$, esc, sleep, api, upload, pollJob, cancelJob, pickFolder, openPath, stripQuotes, toast, busy,
    jobHtml, renderJob, trackJob, modelName, shell, onStatus, refreshStatus, get status() { return lastStatus; },
    keyEditor, keyStateHtml, pathList, archivePicker, checklistReportHtml, dropZone, hardwareHtml, recommendHtml, VARIANT_ZH,
    modelBadges, modelReqText, MODEL_STATE_ZH,
    fmtNum, fmtMB, fmtBytes, fmtEta, fmtTime, pct, qs, errorBox, setBusyText, store,
    ApiError, FINAL, STATE_ZH,
  };
})();
