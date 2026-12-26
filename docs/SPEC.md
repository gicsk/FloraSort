# FloraSort 实施规格

> 改名：1.0 以前的测试版叫 PlantBatchID。改了程序名、Python 包（`florasort`）、两个 exe（`FloraSort.exe`、`florasort-cli.exe`，后者以前是 `pbi.exe`）。
> 下面这些有意保留旧名，改了会读不出已有的数据，或让新旧两版同时改同一份数据：旧数据目录 `%LOCALAPPDATA%\PlantBatchID`（存在就继续用）、DPAPI 的 entropy、批次记录的
> `format`、单实例互斥量。内部缩写 `pbi`（`X-PBI` 请求头、`PBI_*` 环境变量、`PbiError`、`pbi_worker`、学习层扩展名 `.pbilayer.npz`）也不改。

> 交给并行实现的工程师。原则：以三份方案为素材，每个问题只取一种做法，选能满足需求的最简单方案。代码标识符、命令、路径保持英文。
> 新项目：`D:\FloraSort\`（里面已有 `.venv-build`，基于 uv CPython 3.12，已装 bottle 0.13.4、pywebview 6.2.1、pythonnet 3.2.1、numpy 1.26.4、pillow 13.0.0、pillow-heif 1.8.1、openpyxl 3.1.5、requests 2.34.2、pyinstaller 6.22.3）。
> 旧代码：`D:\plant-id\`（只读参考，不修改；**绝不复制其中的 `config.json`**，里面是真实 key）。

---

## 0. 决策摘要（三份方案的冲突与裁决）

| # | 问题 | 采用 | 否决或延后 | 理由 |
|---|---|---|---|---|
| 1 | 界面外壳 | pywebview 6.2.1（EdgeChromium/WebView2）窗口，加载本地 HTTP 页面。缺 WebView2 或带 `--browser` 时改用后备模式：Edge `--app` 窗口或默认浏览器，靠心跳自动退出，文件夹对话框用 tkinter | Edge-app + 托盘（robust 方案）、Qt、Electron/Tauri | build venv 里已经装好；关窗口即退出；有原生对话框；后备模式覆盖缺 WebView2 的机器 |
| 2 | 本地服务 | Bottle 0.13.4，跑在 `wsgiref` 的 ThreadingWSGIServer 上，只绑 `127.0.0.1`，端口由系统随机分配；进度靠前端每秒轮询 | FastAPI/uvicorn（hiddenimports 多，还要带 pydantic-core）、裸 http.server | 单文件、零依赖、已安装 |
| 3 | BioCLIP 运行时 | 外部 Python 子进程运行 `pbi_worker`（torch + open_clip_torch 3.3.0），用 stdin/stdout 逐行 JSON 通信。Python 来源：uv 管理的独立 venv（cu128 或 cpu），或“使用已有 Python” | ONNX + DirectML（robust 方案）延后到 v0.3 | ONNX 需要维护者导出 3 个模型、做数值一致性校验、自建托管，一次会话内做不完；torch 路线今天就能直接用官方 HF 文件（经 hf-mirror）；本机 `plant-id\.venv` 可以直接当 worker |
| 4 | 模型下载 | 主进程自己的下载器，从官方 HF 仓库经 `hf-mirror.com` 下载（回退 `huggingface.co`），固定 revision 和 sha256，支持断点续传。ToL 嵌入下完整文件后在本地切出植物子集，存 fp16 | 自建 ModelScope 包；用 HTTP Range 只下植物列（v0.2） | 实现简单，可以逐文件校验 |
| 5 | WCVP | 构建时用本机 `wcvp_names.csv` 生成精简 SQLite，打进包里；本地查不到再在线查 GBIF | 首次运行时下载 Kew zip | Kew 在国内是否可达未知；内置后启动无需等待 |
| 6 | 缓存 | SQLite：`cache.sqlite`（键值表）加每个模型一个 `emb_<model>.sqlite`。键用照片指纹 = sha1(文件大小 + 前 64 KiB + 后 64 KiB) | 按路径做键 | 照片移进物种文件夹后缓存仍能命中，不重复花额度 |
| 7 | 参考图库 | 只有一个图库，可以有多个根目录 | 多图库 | 够用 |
| 8 | 学习层文件 | `*.pbilayer.npz`，`kind` 分 `prototype`（原型）和 `linear`（线性头）两种，读取时 `allow_pickle=False` | pickle / .pt | 安全；也能导入用户自己训练的线性头 |
| 9 | Bot.CLIP | 没有 BotAI key 时不用；填了 key 后默认 fallback。四档：off / fallback（推荐：只查 Pl@ntNet 和百度都没有结果的中、低置信组）/ uncertain（只查中、低置信组）/ all；每组发前 2 张；权重 1.0，界面标“未校准” | 默认开 | 每天只有 100 次 |
| 9b | 百度植物识别 | 用户自己的 API Key 和 Secret Key，两个都填好才用；没填时批次结果和以前完全一样。每组都查，发 2 张，权重 1.0，参与校准 | 每组发全部照片；每批次多档位 | 455 组盲测：首选正确率 73.4% → 76.5%，没有 BioCLIP 时 44.8% → 62.2%；2 张和全部照片在有 BioCLIP 时最多差约 1.2 个百分点，没有时最多差 3.5 个。免费的 10,000 次是一次性的 |
| 10 | 发布 | PyInstaller onedir，打成 zip。两个 exe 共用 `_internal`：`FloraSort.exe`（窗口版）和 `florasort-cli.exe`（控制台 CLI） | onefile、UPX；Inno 安装包放 v0.2 | 杀软误报少，启动快 |
| 11 | 导出 | CSV（UTF-8 带 BOM）：组表和物种名录 | xlsx 放 v0.2 | |
| 12 | 只有 Pl@ntNet 时的分组 | 和 BioCLIP 同一套规则，特征换成颜色直方图，系数单独拟合（之前是 30 s + 余弦 ≥ 0.8） | dHash | dHash 对同一株的不同构图区分不开 |

---

## 1. 运行架构

```
FloraSort.exe / florasort-cli.exe   (冻结的 Python 3.12，不含 torch)
 ├─ 主线程: pywebview 窗口 ──HTTP(cookie)──▶ Bottle 应用（线程服务器 127.0.0.1:<随机端口>）
 ├─ JobManager 三条通道: compute(串行) download(串行) net(并发 2)
 ├─ 客户端: Pl@ntNet / 百度 / BotAI / GBIF / iNaturalist / Wikidata (requests)
 ├─ 本地数据: WCVP SQLite（内置）、cache.sqlite、emb_<model>.sqlite
 └─ WorkerClient ──stdin/stdout 逐行 JSON──▶ <python.exe> run_worker.py（torch + open_clip，GPU/CPU）
                                            python.exe 来源: 环境变量 PBI_WORKER_PYTHON > config.bioclip.python_exe
                                                             > <data>\runtime\venv\Scripts\python.exe
```
主进程**不得** import torch、pandas、open_clip。融合、名录打分、图库加分、学习层全部在主进程里用 numpy 计算；worker 只负责编码图片、在 ToL 上做 softmax/top-k、编码文本。

---

## 2. 源码树与归属

负责人：**A** 平台（启动、外壳、服务骨架、配置、密钥、任务、缓存、打包、selftest、测试基础设施）· **B** 名称与数据（names、名录、图库、WCVP 构建）· **C** 识别流程（imaging、识别来源、融合、分组、学习层、批次流程、批次存储、移动、导出、旧数据迁移）· **D** BioCLIP（worker、运行时、模型、下载、硬件、client、engine）· **E** 前端。

```
FloraSort\
  pyproject.toml  requirements-build.txt  README.md  README.en.md  LICENSE(GPL-3.0)
  THIRD_PARTY_NOTICES.md  CLAUDE.md  .gitignore                                    [A]
  build\  FloraSort.spec  version_info.txt  icon.ico  build.ps1                 [A]
  tools\  check_dist.py  make_icon.py                                              [A]
          make_wcvp_db.py  make_family_zh.py                                       [B]
          make_fusion_golden.py  tune_weights.py                                   [C]
          update_model_manifest.py  update_runtime_manifest.py  make_dev_pack.py   [D]
  data_bundled\ wcvp.sqlite             （构建产物，gitignore）                    [B]
  .devdata\                             （开发测试用的 PBI_HOME，gitignore）
  src\florasort\
    __init__.py (__version__="1.0")  __main__.py  app.py  cli.py  selftest.py     [A]
    errors.py  fsutil.py  paths.py  config.py  secrets.py  logs.py  net.py
    jobs.py  cache.py                                                              [A]
    imaging.py  quota.py  fusion.py  grouping.py  layers.py  pipeline.py
    batches.py  mover.py  export.py  transfer.py  legacy.py                                     [C]
    names\ __init__.py parse.py wcvp.py gbif.py inat.py resolver.py                [B]
    checklists.py  library.py                                                      [B]
    sources\ __init__.py plantnet.py baidu.py botai.py                                      [C]
    bioclip\ __init__.py hardware.py models.py download.py tol.py
             runtime.py client.py engine.py                                        [D]
    server\ wsgi.py app.py security.py http.py api_system.py api_settings.py api_jobs.py  [A]
            api_checklists.py api_library.py                                       [B]
            api_batches.py api_review.py api_layers.py                             [C]
            api_models.py                                                          [D]
    shell\ window.py browser.py instance.py dialogs.py                             [A]
    resources\ models.json runtime_manifest.json                                   [D]
               family_zh.json                                                      [B]
               sample.jpg sample.heic icon.png                                     [A]
    ui\ index.html wizard.html checklists.html library.html models.html
        settings.html review.html app.js app.css                                   [E]
  src\pbi_worker\ run_worker.py protocol.py engine.py templates.py
                  requirements.txt VERSION                                         [D]
  tests\ conftest.py fakes.py fake_worker.py fixtures\                             [A]
         test_<module>.py           （各模块负责人写自己模块的测试）
```
`.gitignore`：`.venv*/ dist/ build/work/ .devdata/ data_bundled/*.sqlite *.log config.json secrets*.json __pycache__/`。
项目 `CLAUDE.md`（A 写）：构建和测试命令；“不复制 plant-id\config.json；测试不移动用户的真实照片，先复制到 tmp”。

---

## 3. 公共约定（A 在开工后第 1 小时内合入，之后冻结）

### 3.1 `errors.py`
```python
class PbiError(Exception):
    code = "INTERNAL"; status = 500
    def __init__(self, message: str, *, code: str | None = None, status: int | None = None, detail: str = ""): ...
    def to_dict(self) -> dict  # {"code","message","detail"}
class BadInput(PbiError): code, status = "BAD_INPUT", 400
class NotFound(PbiError): code, status = "NOT_FOUND", 404
class Conflict(PbiError): code, status = "CONFLICT", 409
class NoKey(PbiError): code, status = "NO_KEY", 412
class QuotaExhausted(PbiError): code, status = "QUOTA", 429   # 子类按 code 区分: PLANTNET_QUOTA / BAIDU_QUOTA / BOTAI_DAILY_LIMIT（本机计的 100 次用完）/ BOTAI_LIMIT（服务器拒绝）
class Upstream(PbiError): code, status = "UPSTREAM", 502       # 子类按 code 区分: PLANTNET_AUTH / BAIDU_AUTH / BOTAI_AUTH / NETWORK
class Cancelled(PbiError): code, status = "CANCELLED", 499
```
完整错误码表：`BAD_INPUT NOT_FOUND CONFLICT BATCH_BUSY FOLDER_READ_ONLY NO_KEY LLM_AUTH LLM_QUOTA LLM_MODEL LLM_REGION LLM_TIMEOUT PLANTNET_AUTH PLANTNET_QUOTA BAIDU_AUTH BAIDU_QUOTA BOTAI_AUTH BOTAI_DAILY_LIMIT BOTAI_LIMIT UPSTREAM NETWORK WORKER_NOT_INSTALLED WORKER_START WORKER_CRASHED WORKER_TIMEOUT CUDA_OOM MODEL_NOT_INSTALLED MODEL_MISMATCH DOWNLOAD_FAILED CHECKSUM DISK_FULL MOVE_FAILED CANCELLED INTERNAL`。`message` 一律写中文。

### 3.2 `fsutil.py`
```python
def read_json(path, default=None) -> Any
def write_json(path, obj, indent=1) -> None      # 先写 tmp 再 os.replace；ensure_ascii=False；utf-8
def now_iso() -> str                              # "2026-11-18T10:20:00"，本地时间，精确到秒
def slug(text: str, maxlen=40) -> str             # 保留字母、数字、汉字和 -_.()，其余换成 _
def short_id(prefix_text: str) -> str             # slug(text)[:32] + "-" + 4 位随机 hex
```

### 3.3 `jobs.py`
```python
class Job:
    id: str            # "j1", "j2"…
    kind: str          # "batch" | "library_scan" | "library_embed" | "layer_build" | "model_install"
                       # | "runtime_install" | "runtime_test" | "checklist_taxonclean" | "legacy_import"
    lane: str; title: str; meta: dict
    state: str         # "queued" | "running" | "done" | "error" | "cancelled"
    def stage(self, key: str, label: str, total: int | None = None) -> None   # 开始一个新阶段
    def progress(self, done: int | None = None, *, inc: int = 0, total: int | None = None,
                 message: str | None = None) -> None
    def warn(self, msg: str) -> None
    def check(self) -> None                       # 收到取消请求时抛 Cancelled
    @property
    def cancel_requested(self) -> bool
    def to_dict(self) -> dict                     # 格式见 §7.4

class JobManager:
    def __init__(self, lanes: dict[str, int] | None = None)   # 默认 {"compute":1,"download":1,"net":2}
    def submit(self, kind, fn: Callable[[Job], dict | None], *, lane="compute", title="", meta=None) -> Job
    def get(self, job_id) -> Job | None
    def list(self, active_only=False) -> list[Job]            # 最近 50 个
    def find_active(self, kind=None, **meta) -> Job | None    # 防止同一批次重复启动
    def cancel(self, job_id) -> bool
    def cancel_all(self) -> None
    def active_count(self) -> int
```
`fn` 抛 `Cancelled` → state=cancelled；抛 `PbiError` → state=error，`error = e.to_dict()`；其他异常 → state=error，code 为 INTERNAL，并记录日志。`eta_s` 按当前阶段的速率估算。任务状态只存在内存里，程序重启后不保留。

### 3.4 `AppContext`（`app.py`）
```python
@dataclass
class AppContext:
    mode: str                    # "window" | "browser" | "headless"
    paths: Paths; config: Config; secrets: SecretStore; kv: KvCache; jobs: JobManager; quota: Quota
    wcvp: Wcvp; names: NameResolver; checklists: ChecklistStore; library: Library; layers: LayerStore
    models: ModelManager; runtime: RuntimeManager; engine: BioclipEngine
    plantnet: PlantNetClient; botai: BotAIClient; batches: BatchStore; runner: BatchRunner
    baidu: BaiduClient; latin: LatinNames
    shell: "ShellBridge | None" = None     # pick_folder(title, initial) / focus() / quit()
    def http(self) -> requests.Session     # net.session(self.config)，每次调用返回新的 Session

def build_context(home: str | None = None, mode="window", **overrides) -> AppContext
    # 按依赖顺序构造；overrides 用来在测试里注入假对象（如 plantnet=FakePlantNet()）
def run_gui(argv) -> int
def shutdown(ctx) -> None                 # jobs.cancel_all() → engine.shutdown() → 停止服务
```

### 3.5 其他约定
- 日志：一律 `logging.getLogger(__name__)`，库代码里不 `print`。所有日志经过 `logs.RedactFilter`，把 key 替换成 `***`。
- 时间：元数据用 `now_iso()`；照片拍摄时间沿用旧格式 `"YYYY-MM-DD HH:MM:SS"`。
- 识别来源的内部 key 固定为：`plantnet` `baidu``checklist` `bioclip` `learned` `botclip`。显示标签见 `fusion.SOURCE_LABELS`。
- 所有 JSON 文件写入都走 `fsutil.write_json`（原子写）。
- 所有 subprocess 调用都带 `creationflags=subprocess.CREATE_NO_WINDOW`。

---

## 4. 数据目录与文件格式

### 4.1 根目录怎么定
1. `--home DIR` 参数或环境变量 `PBI_HOME`；
2. 便携模式：`<exe目录>\portable.txt` 存在时，用 `<exe目录>\data`；
3. 默认：`%LOCALAPPDATA%\FloraSort`；没有它、但有改名前的 `%LOCALAPPDATA%\PlantBatchID` 时，继续用旧的（看里面有没有 `batches` 文件夹）。

`config.paths.models_dir` 和 `config.paths.runtime_dir` 可以单独指向别的盘（绝对路径）。

### 4.2 目录树
```
<root>\
  config.json  secrets.json  quota.json
  logs\      app.log（5×2MB 轮转）  worker.log  runtime-install.log  crash.log
  run\       server.json  webview\（WebView2 的用户数据）
  cache\     cache.sqlite  emb_<model_id>.sqlite  heic\<fp>.jpg  tmp\
  models\    <model_id>\…   .partial\<model_id>\…
  runtime\   uv\uv.exe  python\  venv\  downloads\  runtime.json
  checklists\<id>\  checklist.json  source.<ext>
  library\   library.json  index.json
  layers\    <id>.pbilayer.npz
  batches\<batch_id>\  batch.json  results.json  decisions.json  moves.csv  thumbs\
  exports\   diag\
```

### 4.3 `config.json`（不含密钥；`Config.update` 深度合并后原子保存；未知键丢弃）
```json
{"schema": 2, "wizard_done": false,
 "ui": {"mode": "window", "auto_exit_s": 90},
 "plantnet": {"project": "k-china", "nb_results": 3, "lang": "zh", "concurrency": 2},
 "bioclip": {"enabled": true, "active_model": null, "device": "auto", "precision": "fp16",
             "python_exe": null, "idle_unload_min": 10, "unload_after_batch": true, "batch_size": 16},
 "baidu": {"enabled": true, "photos_per_group": 2},
 "botai": {"clip_mode": "fallback", "clip_photos_per_group": 2, "taxonclean": true},
 "grouping": {"level": "normal", "gap_s": 300, "max_n": 30},
 "fusion": {"weights": {"plantnet": 1.0, "checklist": 1.5, "bioclip": 1.0, "learned": 3.0, "botclip": 1.0, "baidu": 1.0},
            "per_source": 3},
 "names": {"gbif_online": true, "inat_zh": true, "remote_cn_budget": 150, "simplify_cn": true},
 "llm": {"mode": "off", "provider": "agy", "model": "", "effort": "low", "base_url": "", "region": "",
         "photos_per_group": 3, "workers": 2, "timeout_s": 300},
 "filing": {"folder_pattern": "{accepted} {cn}"},
 "network": {"proxy": "system", "proxy_url": "", "timeout_s": 60,
             "hf_endpoints": ["https://hf-mirror.com", "https://huggingface.co"],
             "pypi_index": "https://mirrors.aliyun.com/pypi/simple/",
             "python_mirror": "https://registry.npmmirror.com/-/binary/python-build-standalone"},
 "paths": {"models_dir": null, "runtime_dir": null},
 "default_checklist": null,
 "photo_exts": [".jpg", ".jpeg", ".png", ".heic", ".heif"]}
```
`network.proxy` 取值：`"system"`（requests 默认读系统设置）、`"none"`（trust_env=False）、`"custom"`（用 proxy_url）。

### 4.4 `secrets.json`
```json
{"plantnet_api_key": "<base64(DPAPI blob)>", "baidu_api_key": "…", "baidu_secret_key": "…", "botai_api_key": "<base64(DPAPI blob)>"}
```
DPAPI 用 CurrentUser 范围，entropy 为 `b"PlantBatchID-v1"`（改名后不变，否则已存的 key 解不开）。环境变量 `PLANTNET_API_KEY` / `BAIDU_API_KEY` / `BAIDU_SECRET_KEY` / `BOTAI_API_KEY` 优先于文件。

### 4.5 `quota.json`
```json
{"plantnet": {"remaining": 463, "as_of": "2026-11-18T10:20:00"},
 "botclip": {"date": "2026-11-18", "used": 12, "exhausted": false},
 "baidu": {"9f86d081884c": {"used": 214, "refused": null}}}
```
Pl@ntNet 以服务器返回的 `remainingIdentificationRequests` 为准；Bot.CLIP 按本地日期在本地计数，上限 100，日期一变就归零。百度的免费次数是一次性的，服务器从不说还剩多少：只累计本机发出、服务器收到过的次数，按账号分开记（键是 API Key 的短哈希，换 key、删了再填都不会丢），`refused` = 服务器最近一次说次数用完的时间，只用于显示，下次运行照样会问，有回答就清掉。

### 4.6 缓存
- `cache.sqlite`（WAL 模式，每个线程一个连接）：表 `kv(ns TEXT, key TEXT, value TEXT, updated REAL, PRIMARY KEY(ns, key))`，value 存 JSON。命名空间：`gbif`、`inat_zh`、`taxonclean`、`plantnet`、`botclip`、`baidu`、`wikidata_zh`、`wikidata_cn`、`inat_cn_search`。
  - Pl@ntNet 键：`sha1(json.dumps([sorted(fps), project, {"nb-results":nb,"lang":lang,"include-related-images":"true"|"false"}]))`。保留旧 `_cached` 的逻辑：同一组照片如果已有 nb 更大的缓存，就截取后复用。404“Species not found”也照样缓存。
  - Bot.CLIP 键：单张照片的 `fp`。百度键同样是 `fp`，值 `[{"name":中文名,"score","text":百科简介前 300 字}]`。
  - `wikidata_zh` 键：中文名，值 `{"hits":[[是否正式标签,学名],…],"at":日期}`；查不到的 90 天后重查，其余长期保留。
  - `wikidata_cn`键：学名，值 `{"cn":中文名或 "","at":日期}`；保留规则同上。
- `emb_<model_id>.sqlite`：表 `emb(key TEXT PRIMARY KEY, vec BLOB)`，vec 为 float16 小端字节，读出后转 float32。图片的键是 `<fp>`，文本嵌入的键是 `txt:<name>`。
- 照片指纹 `fp` = `sha1(str(size).encode() + 前 65536 字节 + 后 65536 字节).hexdigest()[:20]`。

### 4.7 模型包 `models\<model_id>\`
```
model.json  open_clip_config.json  open_clip_model.safetensors | open_clip_pytorch_model.bin
tol_plants_f16.npy     float16 [D, N_plants]，C 顺序，方向与旧 tol_plantae.npz 的 emb 相同
tol_plants.json        {"names":["Abelia chinensis",…],"families":["Caprifoliaceae",…],
                        "source_file":"embeddings/txt_emb_species.npy","source_sha256":"…","n_all":867455}
```
`model.json`：内容是 `resources/models.json` 里该模型的条目，再加上安装信息：
```json
{"id":"bioclip-2","title":"BioCLIP 2（2025，ViT-L/14）","repo":"imageomics/bioclip-2",
 "revision":"2957b322090f9cb17ae72c71981c7218a28d81e0","dim":768,"preprocess":"tol_resize",
 "n_plants":350398,"installed_at":"2026-11-18T11:00:00","app_version":"1.0",
 "fusion":{"open_s0":0.85,"open_w":40.0,"checklist_s0":0.8,"checklist_w":5.0,"calibrated":true}}
```

### 4.8 `runtime\runtime.json`
```json
{"variant":"cu128","python":"3.12.12","torch":"2.11.0+cu128","open_clip":"3.3.0",
 "installed_at":"…","worker_protocol":1}
```

### 4.9 名录 `checklists\<id>\checklist.json`
```json
{"schema":1,"id":"yunkai-a3f0","name":"云开山标本记录","created":"…","source_file":"source.txt","encoding":"utf-8-sig",
 "entries":[{"line":3,"raw":"Callerya reticulata 网络鸡血藤","sci":"Callerya reticulata","cn":"网络鸡血藤",
             "accepted":"Wisteriopsis reticulata","family":"Fabaceae",
             "status":"accepted|synonym|cn_only|not_in_wcvp|unresolved",
             "resolved_by":"WCVP|GBIF|TaxonClean|library|"}],
 "stats":{"lines":1080,"species":1076,"synonyms":83,"unresolved":4,"duplicates":3,"cn_only":5}}
```
默认名录记在 `config.default_checklist` 里。

### 4.10 图库
`library\library.json`：`{"roots":["D:\\照片\\植物归档"],"exclude":["0 未鉴定"],"archive_root":"D:\\照片\\植物归档"}`（archive_root 默认取 roots[0]，可以清空）。

`library\index.json`：
```json
{"schema":1,"scanned":"…","n_files":4700,"n_unlabeled":100,"skipped_cloud_only":0,
 "unparsed_dirs":["D:\\…\\某某待查"],
 "photos":[{"path":"D:\\…\\Cymbidium ensifolium 建兰\\IMG_1.JPG","fp":"a1b2c3…","species":"Cymbidium ensifolium",
            "infra":"","cn":"建兰","label_folder":"Cymbidium ensifolium 建兰","top_folder":"兰科 Orchidaceae",
            "family_folder":"兰科 Orchidaceae","taken":"2020-05-01T10:00:00"}]}
```
`photos` 里只存有学名标签的照片。图库照片的嵌入放在 `emb_<model_id>.sqlite`，键是 fp，和批次照片共用。

### 4.11 学习层 `layers\<id>.pbilayer.npz`
用 `np.savez_compressed` 写，`np.load(allow_pickle=False)` 读：
| 数组 | dtype / 形状 | 说明 |
|---|---|---|
| `W` | float16 [n, D] | prototype：每行已 L2 归一化；linear：权重矩阵 |
| `b` | float32 [n] | 只有 linear 才有 |
| `species` | `<U100` [n] | 学名 |
| `cn` | `<U50` [n] | 中文名，可以为空 |
| `meta` | 0 维 `<U` | JSON 字符串，见下 |

```json
{"format":"pbi-layer","version":1,"kind":"prototype","model_id":"bioclip-2","dim":768,"n_species":258,"n_photos":1074,
 "alpha":1.0,"threshold":0.98,"weight":3.0,"logit_scale":100.0,"name":"云开山 2021","created":"…","app_version":"1.0","note":""}
```
预测规则：prototype 的 `p = softmax(logit_scale · W·x)`；linear 的 `p = softmax(W·x + b)`。`max(p) ≥ threshold` 时返回 `[(species[i], p_max)]`，否则返回 `[]`；prototype 还要和该种够像（见 6.6）。
导入校验：只允许上表中的数组名；`format` 和 `version` 必须一致；`W` 的形状为 `[n, dim]`，数值有限；n ≤ 50000；prototype 的行范数在 1±0.01 内；文件 ≤ 300 MB。`model_id` 与当前模型不一致时仍允许导入，但列表里标 `compatible:false`，新建批次时不能选它。

### 4.12 批次 `batches\<batch_id>\`
- `batch_id` = `slug(文件夹名, 40) + "-" + sha1(normcase(normpath(folder)))[:6]`，例如 `2021-8-30-a1b2c3`。仍是一个文件夹对应一个批次：`find_by_folder` 遍历各批次的 `batch.json` 来查。
- `batch.json`（批次列表用，每次 `save_results` 时重写）：
```json
{"batch_id":"2021-8-30-a1b2c3","name":"2021-8-30","folder":"D:\\…\\2021-8-30","created":"…","updated":"…",
 "groups":61,"conf":{"高":30,"中":20,"低":11},"moved":12,"pending":{"plantnet":0,"botclip":3},"pending_groups":3,"pending_by":{"botclip":3},"incomplete":false,
 "settings":{…与 results.settings 相同…}}
```
- `results.json`（schema 2，是旧结构的超集；旧审核页读取的字段名不变）：
```json
{"schema":2,"app_version":"1.0","batch_id":"2021-8-30-a1b2c3","folder":"D:\\…\\2021-8-30",
 "created":"…","updated":"…","incomplete":false,
 "settings":{"checklist_id":"yunkai-a3f0","checklist_name":"云开山标本记录","project":"k-china",
             "model_id":"bioclip-2","layer_id":null,"botclip_mode":"uncertain",
             "grouping":{"level":"normal","gap_s":300,"max_n":30,"similarity":"bioclip"}},
 "project":"k-china","checklist":"云开山标本记录","learn":false,
 "sources":["Pl@ntNet","BioCLIP·名录内","BioCLIP·全库"],
 "pending":{"plantnet":[],"botclip":[41,42]},
 "groups":[{"id":12,
   "photos":[{"path":"D:\\…\\DSC_0908.JPG","fp":"…","thumb":"thumbs/81aeb63b5655b928.jpg",
              "time":"2021-08-30 10:12:03","gps":[22.31,111.6]}],
   "confidence":"高","calibrated":true,
   "status":{"plantnet":"done","bioclip":"done","botclip":"off"},
   "errors":{"plantnet":"","botclip":""},"plantnet_error":"",
   "candidates":[{"sci":"Ficus hirta","aliases":[],"cn":"粗叶榕","cn_source":"checklist",
     "family":"Moraceae","family_cn":"桑科","accepted":"","share":0.71,
     "evidence":{"Pl@ntNet":{"p":0.62,"rank":1},"BioCLIP·名录内":{"p":0.93,"rank":1}},
     "in_checklist":true,"gallery_ref":"thumbs/….jpg","gallery_sim":0.88,
     "related":["https://bs.plantnet.org/image/s/…"],
     "target":"D:\\…\\2021-8-30\\Ficus hirta 粗叶榕","target_exists":false,
     "archive_target":"D:\\…\\桑科 Moraceae\\Ficus hirta 粗叶榕","target_note":""}],
   "sources":{"Pl@ntNet":[[0,0.62]],"BioCLIP·名录内":[[0,0.93]]}}]}
```
  - 用到百度时另有 `status.baidu`、`errors.baidu`；没用到时这两项不出现。有结果的组带 `"baidu":{"fps":[用了哪几张照片的回答],"names":{"中文名":"学名"},"no_latin":[["中文名",0.62],…]}`：`fps` 里的照片后来删掉了，结果照样有效（移出的不算）；`names` 让另一台连不上 Wikidata 的电脑也能沿用学名；`no_latin` 是没查到学名的名字，只显示，不进候选，没有时不写。没识别完的批次另有顶层的 `"ungrouped":[指纹]`：还没进组的照片，百度可能已经回答过，导出批次记录时把这些回答一起带上。
  - `status[src]` 取值：`done | pending | error | off | skipped`。`pending` 列表由各组的 status 推出。
  - 中文名来自在线来源（`plantnet|baidu|botclip|taxonclean|inat|llm`）时经 `names/zh.py` 整理：只取第一个名字，去掉括号里的别名，繁体转简体（`names.simplify_cn`，用 Windows 自带的字符映射）；名录和图库里的名字原样使用。以前保存的批次在读取时同样整理。
  - `in_checklist`：没选名录时为 `null`。`cn_source` 取值：`checklist|library|plantnet|baidu|botclip|taxonclean|inat|llm|""`。
  - 仅分组的组：`confidence` 是 `""`，`calibrated` 是 null，`status` 全是 `"off"`，没有候选。审核页据此不显示置信度；以后不勾“重新识别”时，“全部组”的 Bot.CLIP 和 LLM 也不查它们。
  - LLM 复核（实验性）：`status.llm`、`errors.llm`；复核过的组有 `"llm":{"species","cn","confidence","reason","provider","model","usd","cached","pick":0-n,"agree","reordered","dissent","extra","none"}`（`none`：它说认不出，例如照片里没有植物，此时 `species` 为空，候选不变；`pick` 是它选的候选在原融合顺序里的位置，从 1 起，0 = 候选外；只给它看前 5 个，但它可能说出排在后面的）。它选的候选 `evidence` 里有 `"LLM":{"p":null,"rank":1}`；候选外的种作为 `"llm_extra":true`、`share=0` 的候选加在最后。
  - 缩略图文件名 = `fp[:16] + ".jpg"`。
- `decisions.json`：格式与旧 `mover.py` **完全一致**：`{"<gid>":{"choice":"cand:N|other|skip","sci":"…","cn":"…","target":"…","exclude":["<path>",…],"applied":"2026-11-18 10:00:00","moved":[["from","to"],…]}}`。
  另有服务器写的 `"deleted":["<path>",…]`（审核页删除的照片）和 `"deleted_fp":{"<path>":"<fp>"}`（删除时文件的 fp，还原时用它核对）、`"gone":true`（这组的照片全删了，状态算 `deleted`：不显示、不计数、不再参与识别）。`applied / moved / in_place / deleted / deleted_fp / gone` 都以服务器为准，页面保存时不接受。`results.json` 不改：识别进行中会从内存整份重写它。
- `moves.csv`：与旧版一致，utf-8-sig，列为 `time,group,action,from,to`。批次文件夹本身就是所选物种的文件夹（名字解析出同一物种，含异名）时不再建同名子文件夹，照片原地不动，记 `action=in_place`，decisions 里记 `"in_place":[…]`、`"moved":[]`；“撤销确认”只清除这条记录。和照片同名的 RAW（照片旁边或 `RAW\` 子文件夹里，扩展名见 `mover.RAW_EXTS`）跟着移动，`RAW\` 里的进物种文件夹的 `RAW\`，decisions 里另记 `"raw":[["from","to"],…]`（`moved` 只记照片），撤销时一起移回；重名时照片和 RAW 用同一个编号；任何一个文件移不动，整组放回（新建的空文件夹删掉，原有的留着）。撤销时已不在物种文件夹里的 RAW 不拦撤销，返回里用 `raw_lost` 列出名字，页面提示。删除照片时 RAW 留在原处，页面会提示。
  - **一组现在有哪些照片**（`batches.members`）：results.json 的 `photos` 是识别时的照片，之后的变动记在 decisions 里：`deleted` 删除的，`exclude` 移出的（早期测试版由页面保存，含义只是不跟着移动），`added` 从别的组归入的（完整的照片条目，不受 `deleted` / `exclude` 影响，后两者只管这组自己的照片）。四个字段都只由服务端改，页面自动保存时忽略。被某组 `exclude`、又不在任何一组里的照片就是“未分组”照片（`batches.aside_photos`，不另存）；重新识别后成为新的组，`photos` 里列着它，于是不再算移出。删除和还原记在最后一个列着它的组（`batches.origins`）。一组的照片都删除或移出后标 `gone`，从列表消失，归回一张就恢复。`g.used` = 算候选时用的照片指纹（和 `photos` 不同时才有）；有照片移出或归入时，页面标“候选待更新”（只是删除的不算）；用移出的照片问来的 Pl@ntNet 答案重算时不再用，问不了就标 pending。只识别移出的照片的运行不改批次的 `incomplete` 和 `refresh_left`。

### 4.13 `run\server.json`
`{"app":"FloraSort","port":51234,"token":"<token_urlsafe(32)>","pid":1234,"mode":"window","started":"…"}`。token 每次启动重新生成，退出时删除这个文件。`app` 是改名时加的：再次启动时发现已经在运行的程序没有写它，就是改名前的 PlantBatchID，提示先关闭旧版。

---

## 5. 模块接口（签名即契约）

### 5.1 A：平台
```python
# paths.py
@dataclass(frozen=True)
class Paths:
    root: Path; config_file: Path; secrets_file: Path; quota_file: Path; logs: Path; run: Path
    cache: Path; models: Path; runtime: Path; checklists: Path; library: Path; layers: Path
    batches: Path; exports: Path; diag: Path; tmp: Path
    @classmethod
    def resolve(cls, home: str | None = None) -> "Paths"   # 规则见 §4.1；models/runtime 的覆盖在读完 config 后由 apply_overrides 处理
    def apply_overrides(self, config: "Config") -> "Paths"
    def ensure(self) -> None
def is_frozen() -> bool
def resource(rel: str) -> Path      # 开发时: src/florasort/resources/<rel>，wcvp.sqlite 则在 data_bundled/；冻结后: _MEIPASS/…
def ui_dir() -> Path
def worker_script() -> Path         # 开发时: src/pbi_worker/run_worker.py；冻结后: _MEIPASS/pbi_worker/run_worker.py
def long_path(p: str) -> str        # 长度 ≥ 240 时加 \\?\ 前缀
def is_cloud_only(p: str) -> bool   # st_file_attributes 含 0x400000 或 0x1000

# config.py
DEFAULTS: dict
class Config:
    def __init__(self, path: Path)
    def get(self, dotted: str, default=None)
    def data(self) -> dict                    # 深拷贝
    def update(self, patch: dict) -> dict     # 深度合并 + 类型校验 + 原子保存，返回完整配置
# secrets.py
KNOWN = ("plantnet_api_key", "baidu_api_key", "baidu_secret_key", "botai_api_key", *llm_vendors.KEY_NAMES)   # 环境变量 = 名字的大写
class SecretStore:
    def __init__(self, path: Path)
    def get(self, name) -> str                # 未设置返回 ""
    def set(self, name, value: str) -> None
    def delete(self, name) -> None
    def status(self) -> dict                  # {name: {"set":bool,"last4":"c024","source":"env|dpapi|"}}
    def values(self) -> list[str]             # 给脱敏用
# logs.py
def setup(paths: Paths, secrets: SecretStore, debug=False) -> None   # 冻结窗口版下 stdout/stderr 为 None，先重定向到 app.log；faulthandler 写 crash.log
def redact(text: str) -> str                  # 已知 key 原文 + 正则 api-key=、access_token=、client_secret=、BotAI-API-Key:
# net.py
def session(config: Config) -> requests.Session   # UA "FloraSort/1.0"；代理模式；GET 用 urllib3 Retry(3)
# 两种 Session 都不会重发已经发出去的 POST（net._Adapter）：只有请求体还没交给连接时才重连（最多 3 次）。以前走代理时回答丢了、或读回答时
# TLS 出错，urllib3 会把同一个 POST 再发 3 次，多用额度。异常带 pbi_sent = 服务器可能已经收到
class SharedSessions(config)   # 给 Pl@ntNet / BotAI / GBIF / iNat 的 session_factory：每个线程复用同一个 Session（省去每次 TLS 握手），
                               # 代理或超时设置一变就换新的；调用方用 release(s) 代替 close()；shutdown 时 close_all()。下载仍用 session_factory（每次新建）
# cache.py
class KvCache:
    def __init__(self, path: Path)
    def get(self, ns, key) -> Any | None
    def put(self, ns, key, value) -> None
    def get_many(self, ns, keys) -> dict
    def put_many(self, ns, items: dict) -> None
class EmbedCache:
    def __init__(self, cache_dir: Path, model_id: str)
    def get_many(self, keys: list[str]) -> tuple[np.ndarray, np.ndarray]   # (float32 [n,D]，缺失行填 0；found: bool[n])
    def put_many(self, keys: list[str], vecs: np.ndarray) -> None
    def count(self, prefix: str = "") -> int
# shell/instance.py
def acquire() -> bool                          # 命名互斥量 "Local\\PlantBatchID"（旧名，新旧两版不能同时开）
def notify_existing(paths: Paths) -> bool      # 读 server.json，POST /api/system/focus（带 X-PBI-Token）
# shell/window.py
def webview2_available() -> bool               # 查注册表 HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5} 的 pv（HKCU 也查）
def run_window(url: str, ctx: AppContext, debug=False) -> None
# shell/browser.py
def run_browser(url: str, ctx: AppContext) -> None   # 找得到 msedge 就用 --app=URL，否则 webbrowser.open；阻塞到 quit 或心跳超时
# shell/dialogs.py
def pick_folder_tk(title: str, initial: str | None) -> str | None   # 在专用线程里新建 Tk root，-topmost，加锁
# server/wsgi.py
def serve(app, host="127.0.0.1", port=0) -> tuple[Any, int]          # ThreadingWSGIServer(daemon_threads, allow_reuse_address=False)，在线程里运行
# server/app.py
def create_app(ctx: AppContext, token: str, port: int) -> bottle.Bottle
# server/http.py
def send(obj, status=200)                      # JSON（ensure_ascii=False），带 no-store
def json_body(max_bytes=2_000_000) -> dict
def raw_body(max_bytes: int) -> tuple[bytes, str]    # 返回 (字节, 文件名)；文件名取自 X-Filename 头（经 urldecode）
# 每个 api_*.py 都导出：def register(app: bottle.Bottle, ctx: AppContext) -> None
# selftest.py
def run(json_out: str | None) -> int           # 返回 0 表示通过
# cli.py
def main(argv: list[str]) -> int               # 子命令见 §5.6
```

### 5.2 B：名称、名录、图库
```python
# names/parse.py   （从 index_archive 原样移植）
BINOMIAL; NOT_EPITHETS; CJK
def parse_name(text: str) -> dict | None       # {"genus","species","infra","cn_name"}
def is_family_dir(name: str) -> bool
FAMILY_DIR = re.compile(r"^(?:[IVX]+\s+)?(?P<cn>[一-鿿]+科)\s*(?P<latin>[A-Z][a-z]+)?")
# names/wcvp.py
def build_db(names_csv: Path, out: Path, progress=None) -> None   # 用 csv 模块流式读 '|' 分隔，quoting=QUOTE_NONE，只保留 Species 和种下等级
class Wcvp:
    def __init__(self, db_path: Path)          # 只读打开；文件缺失时 available=False
    available: bool
    def lookup(self, name: str) -> dict | None # {"id","name","family","genus","status_in"}，排序偏好和种下等级上溯与旧 wcvp.lookup 完全相同
    def suggest(self, prefix: str, limit=10) -> list[dict]   # P2
    def search(self, words: list[str], limit=50) -> list[str]   # 各词的开头，含杂交种（“×”可省略），接受名在前
# SQLite 表：taxon(id INTEGER PK, name TEXT, rank INT, status INT, family TEXT, genus TEXT,
#                  accepted_id INT, parent_id INT, homotypic INT)，并建 name 索引
# names/gbif.py
class Gbif:
    def __init__(self, kv: KvCache, session_factory, online: bool)
    def match(self, name) -> dict              # 旧 names._query 的逻辑；出错时不写缓存，返回 {"error":…}
    def match_many(self, names, workers=8) -> dict
# names/inat.py
class INat:
    def __init__(self, kv: KvCache, session_factory, enabled: bool)
    def chinese_name(self, sci: str, rank: str | None = None) -> str    # 限速每秒 1 次，结果缓存
# names/resolver.py
class NameResolver:
    def __init__(self, wcvp: Wcvp, gbif: Gbif, inat: INat, kv: KvCache, family_zh: dict, botai=None)
    def prefetch(self, names) -> None
    def accepted(self, name) -> dict           # {"name","family","genus","source":"WCVP|GBIF|"}
    def same_species_keys(self, name) -> set[str]
    def canonical_key(self, name) -> str
    def genus_keys(self, name) -> set[str]
    def chinese_family(self, family) -> str    # 先查 family_zh.json，再问 iNat
    def remote_cn(self, names: list[str], budget: int) -> dict[str, tuple[str, str]]
        # {sci: (cn, source)}：有 BotAI key 时先批量查 TaxonClean，剩下的问 iNat，最多 budget 个；结果都缓存
# names/latin.py：中文名 → 学名，给只返回中文名的来源（百度）用
class LatinNames:
    def __init__(self, resolver, kv, session_factory)
    def in_text(self, text) -> str             # 百科简介前 200 字里紧跟“学名”的双名（“学名：Nepenthes 'Miranda'”是品种，不取后面亲本的名字）；没有“学名”二字时，要 WCVP / GBIF 认得才算
    def wikidata(self, names) -> tuple[dict, list]    # SPARQL：标签（zh / zh-cn / zh-hans）或别名等于这个中文名的分类单元（P225），一次 80 个；连续失败 2 次后，这次运行不再试（或过 10 分钟再试）。手填名称另算：等得久的失败一次、很快的失败两次，就有 10 分钟不为手填的名称问，不影响正在跑的识别
    def chinese(self, names) -> dict[str, str]        # 反过来，学名 → 中文名（标签 → 俗名 P1843 → 别名，大陆写法优先）；别处都没有中文名时才用
    def fresh(self) -> None                    # 每次运行开始时调用：重新允许问 Wikidata
    def one_name(self, sci_of) -> dict[str, str]      # 同一个种的异名统一成一个，分数才能合计
    def lookup(self, texts: dict[str, str], own: list[dict[str, set]]) -> tuple[dict[str, str], list[str]]
        # 顺序：简介 → 自己的名录和图库 → 以前查到过的中文名 → 这一组上次用的学名 → Wikidata 标签 → Wikidata 别名；对应到几个不同种时不猜；第二项 = 没能问到的名字
# checklists.py
class ChecklistStore:
    def __init__(self, root: Path, resolver: NameResolver, library: "Library", config: Config)
    def import_bytes(self, data: bytes, filename: str, name: str | None = None) -> dict   # 返回报告（§7.6）
    def list(self) -> list[dict]
    def get(self, cid) -> dict
    def load(self, cid) -> tuple[list[str], dict[str, str]]   # (去重排序后的 sci，{sci: cn})，与旧 read_checklist 同一契约
    def update(self, cid, name: str | None = None, default: bool | None = None) -> dict
    def delete(self, cid) -> None
    def taxonclean(self, cid, botai, job) -> dict
def read_rows(data: bytes, filename: str) -> list[list[str]]   # txt/csv/tsv/xlsx；文本先试 utf-8-sig，失败再试 gb18030
# library.py
class Library:
    def __init__(self, root: Path, resolver: NameResolver, config: Config)
    def config(self) -> dict
    def set_config(self, roots: list[str], exclude: list[str], archive_root: str | None) -> dict
    def scan(self, job) -> dict                # 写 index.json；跳过只在云端的占位文件并计数
    def status(self, emb_counts: dict[str, int] | None = None) -> dict
    species: list[str]                         # 已排序、有标签的物种
    photos: list[dict]                         # index.json 里的 photos
    def cn_name(self, sci) -> str
    def cn_to_sci(self) -> dict[str, str]
    def index_of(self, sci) -> int | None      # 异名通过 same_species_keys 解析
    def existing_folders(self, sci) -> list[str]
    def family_folder(self, family) -> str     # 只在设置了 archive_root 时有意义
    def target_folder(self, sci, cn) -> tuple[str, bool, str]   # 没有 archive_root 时返回 ("", False, "")
    def gallery(self, model_id: str, emb: EmbedCache) -> "Gallery | None"   # 一张已嵌入的照片都没有时返回 None
class Gallery:
    species: list[str]; photo_species: np.ndarray; photo_emb: np.ndarray; photo_paths: list[str]; photo_taken: list[str]
    def gallery_sims(self, query_emb: np.ndarray, exclude_days=()) -> tuple[np.ndarray, np.ndarray]
        # (每个物种的最大余弦 float32 [n_species]，没有照片的为 -1；每个物种最像的那张照片的路径)
```
B 还负责 `server/api_checklists.py`、`server/api_library.py`、`tools/make_wcvp_db.py`、`tools/make_family_zh.py`。`family_zh.json` 由 WCVP 的科名列表生成，中文名取自旧的 `zh_names.json` 和 `taxonclean.json` 里的 `family`/`family_zh` 字段；另加保留名别名（Compositae、Leguminosae 等）。

### 5.3 C：识别流程
```python
# imaging.py
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")
def register_heif() -> None
def load_image(path, max_side=448) -> Image.Image        # 原 common.load_image（draft + exif_transpose + RGB + thumbnail）
def jpeg_bytes(path, max_side=1920, quality=90) -> bytes # 重新编码，不带 EXIF/GPS
def taken_time(path) -> datetime                         # 原 taken_date 的逻辑
def exif_gps(path) -> tuple[float, float] | None
def fingerprint(path) -> str
def list_photos(folder, exts) -> list[str]               # 只取根目录，排序
def make_thumb(path, thumbs_dir, fp, size=420) -> str    # 返回 "thumbs/<fp[:16]>.jpg"
def worker_path(path, fp, heic_dir) -> str               # jpg/png 原样返回；heic 转成 heic_dir/<fp>.jpg（长边 1024）
def color_hist(path) -> np.ndarray                       # 64 px 缩略图的 HSV 8×4×4=128 维直方图，L2 归一化
# quota.py
class Quota:
    def __init__(self, path: Path)
    def plantnet_reported(self, remaining: int) -> None
    def plantnet_remaining(self) -> int | None
    def botclip_add(self, n=1) -> None
    def botclip_exhausted(self) -> None
    def botclip_remaining(self, limit=100) -> int
    def baidu(key) -> {"used","refused"} / baidu_add(n, key) / baidu_exhausted(key) / baidu_ok(key)
    def snapshot(self) -> dict
# sources/plantnet.py
class PlantNetClient:
    API = "https://my-api.plantnet.org/v2"
    def __init__(self, secrets, kv: KvCache, quota: Quota, session_factory)
    def configured(self) -> bool
    def test_key(self, key: str | None = None) -> dict   # GET /v2/projects?api-key=… → {"ok":True,"projects":[{"id","title"}]}，不消耗鉴定额度
    def identify(self, paths, fps, project, nb_results=3, lang="zh", related_images=True) -> dict
        # 每次最多 5 张；上传 jpeg_bytes；lang 不支持时回退 en；429 → QuotaExhausted(code=PLANTNET_QUOTA)；
        # 401/403 → Upstream(code=PLANTNET_AUTH)；把 remainingIdentificationRequests 记入 quota
    @staticmethod
    def candidates(res) -> list[tuple[str, float, str, str]]   # (sci, score, family, common)
    @staticmethod
    def related(res) -> dict[str, list[str]]       # 每种前 3 张参考图的 url["s"]
    @staticmethod
    def common_names(res) -> dict[str, list[str]]
# sources/botai.py
class BotAIClient:
    BASE = "https://ai.plantplus.cn/api_tools"
    def __init__(self, secrets, kv: KvCache, quota: Quota, session_factory)
    def configured(self) -> bool
    def test_key(self, key=None) -> dict           # TaxonClean 查 ["Ficus hirta"]
    def clip_photo(self, path, fp) -> list[dict]   # POST bot_clip/predict_file，multipart 字段 'file'（长边 1280 的 JPEG）；"nan" 中文名改成 ""
    def clip_group(self, paths, fps, k=5) -> tuple[list[tuple[str, float]], dict]   # 各张照片的置信度取平均（同旧 clip_group）
    def taxon_match(self, names: list[str], batch=200) -> dict[str, dict]
        # POST match_species_names/match/text {"names":[…]}；按 "拉丁名" 对应；
        # 用到的字段：accepted_name, common_name, family, family_zh, taxonomicStatus
    # _post 规则沿用旧代码：HTTP 200 + success:false 时报错，内容含“上限”→ QuotaExhausted(code=BOTAI_LIMIT)，原样引用服务器的话（服务器没说按天计，也没说何时恢复，不能写“今日”“明天”）；Bot.CLIP 被拒后当天不再重试；请求头 BotAI-API-Key
# sources/baidu.py  文档：https://cloud.baidu.com/doc/IMAGERECOGNITION/s/Mk3bcxe9i ，错误码 …/s/Lk3bcxeoc
class BaiduClient:
    def __init__(self, secrets, kv, quota, session_factory)
    def configured(self) -> bool               # 两个 key 都有
    def test_key(self, api_key=None, secret_key=None) -> dict     # 取 token，再用内置样图真实识别一次（用 1 次）：只有这样才知道应用勾没勾“植物识别”
    def cached(self, fp) -> list[dict] | None
    def photo(self, path, fp) -> list[dict]    # 一次一张：长边 1280 的 JPEG，去掉全部元数据，base64 放表单；baike_num=5；两次调用间隔 0.55 s；同一张正在问时等它，不重复付费；百度拒收的照片记成 []，不再发
    def drain(self, seconds) -> None           # 退出程序时等在途的回答存好（最多等到关闭期限）
    # access_token（30 天）只在内存里。它在 URL 里：requests 的异常只报类型名，日志另有脱敏
    # 请求可能已经到了服务器（读超时、连接中断、回答不是 JSON）：计 1 次，不重发；没连上：不计次，session 自己会重连
    # 错误码：文档写“请再次请求”的（1/2/4/18/216401/216630/216634/282000/336000）再试一次；100/110/111 换一次 token；17/19 → BAIDU_QUOTA，引用服务器原话，不说“今日”“明天”；
    #         6（没勾选接口）/13/14/15 → BAIDU_AUTH；照片本身不行的（216200–216205、282100/282102/282107）→ 记成没有结果，用组里其他照片的；其余 UPSTREAM
def average(per_photo, sci_of) -> tuple[list[tuple[str, float]], dict[str, str]]
    # 各张分数取平均（没列出的种和“非植物”按 0，拒收的照片不算）；没有学名的名字以 "cn:" 开头留在排名里，后面的名次不提前
# fusion.py   （纯 numpy，不依赖网络；名称归并函数由外部注入）
SOURCE_LABELS = {"plantnet":"Pl@ntNet","checklist":"BioCLIP·名录内","bioclip":"BioCLIP·全库",
                 "learned":"图库学习","baidu":"百度","botclip":"Bot.CLIP"}
BIOCLIP_LISTS = ("checklist", "bioclip", "learned")
DEFAULT_WEIGHTS = {"plantnet":1.0,"checklist":1.5,"bioclip":1.0,"learned":3.0,"baidu":1.0,"botclip":1.0}
@dataclass
class GalleryParams:
    open_s0: float = 0.85; open_w: float = 40.0; checklist_s0: float = 0.8; checklist_w: float = 5.0; calibrated: bool = True
    # 每个模型自己的校准（默认值即 BioCLIP 2 的）：checklist_temperature 1.0（名录内 logits 先除以它）；
    # weight_checklist / weight_bioclip None（替换这两份清单的融合权重）；conf_checklist_high 0.9, conf_checklist_mid 0.5,
    # conf_bioclip_mid 0.5, conf_plantnet_mid 0.5（高 / 中规则的门槛）。来源：注册表的 fusion 块（优先），没有时用 model.json。
def boosted_softmax(logits, gallery_sims, s0, w, temperature=1.0) -> np.ndarray
def open_with_gallery(open_top, archive_log_p, archive_species, gallery_sims, s0, w, k=3) -> list[tuple[str, float]]
def top_k(labels, probs, k) -> list[tuple[str, float]]
def fuse(sources: dict[str, list[tuple[str, float]]], key_fn: Callable[[str], str],
         weights: dict | None = None, top_n: int | None = None) -> list[dict]   # [{"names","probs","ranks","score"}]
def confidence(best: dict | None, active: list[str]) -> tuple[str, bool]       # (等级, 该规则是否已校准)
def group_calibrated(rule_ok: bool, model_calibrated: bool, active: list[str]) -> bool
# grouping.py
RULES: dict[str, Rule]      # "bioclip-2.5" / "bioclip-2" / "color" 的系数
LEVELS = {"loose": 0.85, "normal": 0.93, "strict": 0.97}
def group_plants(times, vecs: np.ndarray, rule: Rule, level="normal", gap_s=300, max_n=30, timed=None) -> list[list[int]]
def pick_photos(paths, fps, k) -> tuple[list[str], list[str]]                  # 从头到尾均匀取 k 张
def color_vectors(paths) -> np.ndarray
def group_photos(times: list[datetime], sim: Callable[[int, int], float], gap_s: float, min_sim: float,
                 max_n: int = 6) -> list[list[int]]          # 旧规则，只用于没有系数的 BioCLIP 模型
def cosine(vecs: np.ndarray) -> Callable[[int, int], float]
def estimate_groups(times, gap_s=300, max_n=30, timed=None) -> int   # 预检：停顿超过 25 s 算新的一组；没有拍摄时间的按 3 张一组估
# layers.py
class Layer:
    id: str; name: str; kind: str; model_id: str; dim: int; species: list[str]; cn: list[str]
    W: np.ndarray; b: np.ndarray | None; threshold: float; weight: float; meta: dict
    def predict(self, x: np.ndarray, logit_scale: float) -> list[tuple[str, float]]
class LayerStore:
    def __init__(self, root: Path)
    def list(self, active_model: str | None = None) -> list[dict]
    def load(self, lid) -> Layer
    def import_bytes(self, data: bytes, filename: str) -> dict
    def build_prototype(self, library, engine, name, alpha=1.0, threshold=0.98, weight=3.0, job=None) -> dict
    def export_to(self, lid, dest_dir: str) -> str
    def delete(self, lid) -> None
def validate_npz(f) -> dict                                  # 返回 meta；不合格抛 BadInput
# batches.py
BATCH_ID_RE = r"^[\w\-.()\u4e00-\u9fff]{1,60}$"
class BatchStore:
    def __init__(self, root: Path)
    def find_by_folder(self, folder) -> str | None
    def new_id(self, folder) -> str
    def dir(self, batch_id) -> Path                          # 校验正则，并确认解析后的路径在 root 之内
    def list(self) -> list[dict]                             # 各批次的 batch.json，按 updated 倒序
    def summary(self, batch_id) -> dict
    def load_results(self, batch_id) -> dict
    def save_results(self, batch_id, results: dict) -> None  # 原子写，同时重写 batch.json
    def load_decisions(self, batch_id) -> dict
    def delete(self, batch_id) -> None                       # 只删批次记录，不碰照片
def remap_decisions(batch_dir: Path, groups: list[dict], resolver) -> None   # 原样移植
def moved_group_ids(batch_dir: Path) -> set[str]
# mover.py   （旧 mover 原样移植；run_dir 改名 batch_dir；名称解析器注入）
def safe_folder_name(name: str) -> str                       # 去掉 <>:"/\|?* 和末尾的点、空格
def source_species_folder(source_dir, sci, cn, resolver, pattern="{accepted} {cn}") -> tuple[str, bool]
def plan(group, decision, resolver, pattern) -> list[tuple[str, str]]
def apply_group(batch_dir, gid, decision=None, *, resolver, pattern="{accepted} {cn}") -> dict
def undo_group(batch_dir, gid) -> dict
def merge_page_save(batch_dir, page_decisions: dict) -> dict
def current_path(batch_dir, path) -> str
# 新增：每个 batch_dir 一把锁（不再用全局 LOCK）；源文件必须位于批次文件夹之内；
#       遇到 WinError 32/5 按 0.5/1/2/4 s 退避重试，仍失败抛 PbiError(code=MOVE_FAILED)；路径过长时用 long_path()
# transfer.py：把一个批次的记录带到别的电脑或盘符
export_batch(store, kv, batch_id, dest) -> Path      # 批次记录_时间.zip：results / decisions / moves*.csv / review_pos / 缩略图 /
    # Pl@ntNet、百度和 Bot.CLIP 的回答（在另一台电脑上重新识别不再花额度）；不含照片和 key。路径里的照片文件夹写成 {folder}
import_batch(store, kv, folder, file=None, *, replace=False, backup_dir=None) -> dict
relocate(store, batch_id, folder) -> dict;  find_record(folder) -> dict | None;  moved_folder(store, folder) -> dict | None
    # 文件可能来自别人：只读列出的内容并限制大小；照片路径必须在文件夹内；网址只留 https；抽 8 张照片核对指纹
import_batch(…, quiet) / relocate(…, quiet)          # quiet(批次号)：期间这个批次没有任务在跑、也不会开始新任务
recover(store)            # 程序启动时：导入或换文件夹中途崩溃留下的半成品恢复原样（.import-old-* / relocating.json）
# 本机的 results.json 存在但读不出来（被占用、损坏）时拒绝导入（RECORD_UNREADABLE），不当作“没有批次”。
# 导入和换文件夹保留 results / decisions 的修改时间：它们不算改动，否则会以为本机的记录比文件里的新。
# 已移动的组：原位置有同名的别的照片时不会当成“这里还没移动”。
# 照片写过 GPS 或关键词（指纹变了、拍摄时间没变）仍算同一张。文件里的照片路径必须都在照片文件夹内。
# export.py
def export_groups_csv(results: dict, decisions: dict, dest: Path) -> Path
def export_species_csv(results: dict, decisions: dict, dest: Path) -> Path
# pipeline.py
@dataclass
class BatchOptions:
    checklist_id: str | None = None; project: str = "k-china"; use_bioclip: bool = True
    layer_id: str | None = None; use_baidu: bool = True; botclip_mode: str = "off"
    level: str = "normal"; gap_s: float = 300; max_n: int = 30
    refresh: bool = False; retry: list[str] = field(default_factory=list)
class BatchRunner:
    def __init__(self, ctx: AppContext)
    def preview(self, folder: str) -> dict                   # 返回格式见 §7.5
    def start(self, folder: str, opts: BatchOptions) -> tuple[str, Job]   # 同一批次已有任务在跑时抛 Conflict(code=BATCH_BUSY)
    def run(self, batch_id: str, folder: str, opts: BatchOptions, job: Job) -> dict
class Identifier:
    def __init__(self, ctx, folder, opts, engine | None, checklist: tuple | None, gallery: Gallery | None,
                 layer: Layer | None, thumbs_dir: Path)
    def identify(self, paths, fps, emb: np.ndarray | None) -> dict   # 组字典中除 id、photos 以外的字段
# legacy.py
def import_legacy(plant_id_dir: str, ctx: AppContext, job: Job) -> dict
    # 迁移内容：runs → 批次；plantnet_cache（照片还在时，用 _paths 重新算指纹键）；botclip_cache（按 名字|大小 对应到已知照片）；
    # gbif_names / zh_names / taxonclean → kv；archive_emb.npz 和 photo_emb_cache.npz → emb_bioclip-2；lists/*.txt → 名录。
    # 不读取旧 config.json
```
C 还负责 `server/api_batches.py`、`api_review.py`、`api_layers.py`、`tools/make_fusion_golden.py`、`tools/tune_weights.py`。

### 5.4 D：BioCLIP
```python
# bioclip/hardware.py
def detect() -> dict
    # {"gpus":[{"name","vram_mb","driver","vendor":"nvidia|amd|intel|other"}],"ram_mb","cpus","disk_free_mb"}
    # 用 nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits（超时 5 s）；
    # 内存用 GlobalMemoryStatusEx；非 NVIDIA 显卡读注册表 Class\{4d36e968-…}\00xx 的 DriverDesc
def recommend(hw: dict) -> dict   # {"model_id","runtime_variant":"cu128|cpu","notes":[…]}，规则见 §8.6
# bioclip/download.py
def download(urls: list[str], dest: Path, *, size: int | None, sha256: str | None, job: Job | None = None,
             session=None, min_speed=200_000) -> Path
    # 写 dest+".part"，用 Range 续传，每块 1 MB，边下边算 sha256；30 s 内平均速度低于 min_speed 或出错就换下一个 URL；
    # 最多重试 5 次；大小或 sha 不符 → PbiError(code=CHECKSUM)；先检查磁盘剩余（1.1 倍）→ 不够报 DISK_FULL；
    # 每块之间调用 job.check()
# bioclip/tol.py
def build_plant_subset(npy: Path, names_json: Path, out_dir: Path, job=None) -> dict
    # mmap 读 [D, N_all]；names_json 每项为 [[kingdom,…,genus,epithet], common]；
    # 保留 kingdom=="Plantae"、genus 和 epithet 都不为空的列 → tol_plants_f16.npy + tol_plants.json；返回 {"n_plants","dim"}
class TolIndex:
    def __init__(self, model_dir: Path)
    names: list[str]; families: list[str]
    def positions(self, names: list[str], aliases: dict[str, str] | None = None) -> list[int]   # 找不到为 -1；同名取第一次出现的位置
# bioclip/models.py
class ModelManager:
    def __init__(self, models_dir: Path, registry: Path, config: Config, session_factory)
    def registry(self) -> list[dict]
    def list(self) -> list[dict]          # 注册表条目 + {"state":"installed|partial|not_installed|installing","disk_mb","active"}
    def installed(self) -> list[str]
    def active(self) -> str | None        # config.bioclip.active_model，且必须已安装
    def activate(self, model_id) -> None
    def model_dir(self, model_id) -> Path
    def manifest(self, model_id) -> dict  # model.json
    def gallery_params(self, model_id) -> GalleryParams
    def install(self, model_id, job, keep_raw=False) -> dict
    def remove(self, model_id) -> None
# bioclip/runtime.py
class RuntimeManager:
    def __init__(self, runtime_dir: Path, manifest: Path, config: Config, session_factory, logs_dir: Path)
    def python_exe(self) -> tuple[Path | None, str]   # (路径, 来源 "env|config|managed|")
    def status(self) -> dict                          # 格式见 §7.9
    def probe(self, exe: str) -> dict                 # 运行 exe -s -c "import torch,open_clip,json;…" → {"torch","cuda","device_name","open_clip"}
    def use_python(self, exe: str) -> dict            # 校验通过才写入 config.bioclip.python_exe
    def install(self, variant: str, job) -> dict      # 步骤见 §8.5
    def uninstall(self) -> None
# bioclip/client.py
def encode_array(a: np.ndarray, dtype="float32") -> dict    # {"dtype","shape","b64"}
def decode_array(d: dict) -> np.ndarray
class WorkerError(PbiError): ...                            # code: WORKER_START|WORKER_CRASHED|WORKER_TIMEOUT|CUDA_OOM|FILE|NOT_LOADED|BAD_REQUEST|INTERNAL
class WorkerClient:
    def __init__(self, python_exe: Path, script: Path, log_path: Path, cwd: Path, env: dict | None = None)
    def start(self, timeout=60) -> dict                     # 返回 hello 的结果
    def call(self, op: str, args: dict | None = None, *, timeout: float = 120,
             on_progress: Callable[[int, int], None] | None = None) -> dict
    def alive(self) -> bool
    def stop(self, timeout=5) -> None                       # 发 shutdown，关 stdin，超时就 terminate
# bioclip/engine.py
class BioclipEngine:          # 测试用的 FakeEngine 实现同一组公开成员
    def __init__(self, models: ModelManager, runtime: RuntimeManager, paths: Paths, config: Config)
    def available(self) -> tuple[bool, str]       # (是否可用, 原因：中文提示)
    model_id: str | None; dim: int; logit_scale: float
    def ensure_loaded(self, job=None) -> dict     # 启动 worker 并加载当前模型（模型已切换时重新加载）
    def emb_cache(self) -> EmbedCache
    def has_all(self, fps: list[str]) -> bool   # 这些照片都有当前模型的特征：embed() 不用启动 worker
    def embed(self, paths: list[str], fps: list[str], job=None) -> tuple[np.ndarray, np.ndarray]   # float32 [n,D]，ok 掩码
    def rank_tol(self, q: np.ndarray, k=3) -> tuple[list[list[tuple[str, float]]], np.ndarray]     # 每个查询的候选，log_z [m]
    def label_matrix(self, names: list[str], aliases: dict | None = None) -> tuple[np.ndarray, list[str]]   # [D,n]，被文本编码的名字列表
    def tol_names(self) -> list[str]
    def status(self) -> dict      # {"worker":"stopped|starting|ready|busy|error","model_id","device","device_name","error"}
    def unload(self) -> None
    def shutdown(self) -> None
```
D 还负责 `server/api_models.py`（模型和运行时接口）、`pbi_worker/*`，以及 `tools/update_model_manifest.py`、`update_runtime_manifest.py`、`make_dev_pack.py`。

### 5.5 E：前端
页面清单和调用的接口见 §9。

### 5.6 CLI（A 负责框架，子命令调用各模块；任务同步执行，进度打印到控制台）
```
florasort-cli serve [--home DIR] [--port 0]          # 不开窗口；第一行 stdout 输出 {"url","port","token"}，之后一直服务到 stdin 关闭或 Ctrl+C
florasort-cli selftest [--json PATH]
florasort-cli identify FOLDER [--checklist ID|FILE] [--project k-china|all|none] [--no-bioclip] [--layer ID]
             [--baidu on|off] [--botclip off|fallback|uncertain|all] [--llm off|uncertain|all] [--refresh]
             [--retry plantnet,baidu,botclip,llm]
florasort-cli apply BATCH_ID [--apply|--undo]        # 移植 apply_decisions.py；不带参数时只显示计划
florasort-cli checklist import FILE [--name N]
florasort-cli checklist inat (--lat LAT --lng LNG | --folder DIR) [--radius KM] [--min-count N] [--name N]
florasort-cli library set ROOT... [--exclude NAME...] | scan | embed
florasort-cli layer build NAME | import FILE | export ID DEST
florasort-cli models list | install ID | activate ID | remove ID
florasort-cli runtime status | install [--variant cpu|cu128] | use-python EXE | test
florasort-cli import-legacy DIR
```

---

## 6. 识别流程与算法

### 6.1 `BatchRunner.run`（compute 通道）
1. **scan**：`list_photos(folder, config.photo_exts)` → 计算每张的 fp、`taken_time`、`exif_gps`。路径（normcase 后）或 fp 已在批次里的照片跳过（在审核页删除的不算：它的文件名可以给别的照片用，内容相同的另一份或改名放回来的会作为新照片加入）。和已移走的照片同名的另一张照片不识别，提示改名（`mover.reused_names`，预检也提示）。只在云端的照片跳过并 `job.warn`。确定需要重算的组：`refresh` 时为全部未移动且照片还在的组；`retry` 时为对应来源 status=="pending" 的组。
2. **embed**（仅在 `use_bioclip` 且 `engine.available()` 时）：`engine.ensure_loaded(job)` → `engine.embed(新照片 + 重算组的照片)`。嵌入失败的照片退出分组，并给出警告（同旧逻辑）。
3. **group**（`grouping.group_plants`）：按时间顺序，每张照片和最近的 4 组比，用逻辑回归估计“是同一株”的概率：与组内照片的最高和平均相似度、离该组最后一张的秒数（取对数）、中间隔了几组。概率最高的一组达到档位要求（宽松 0.85 / 标准 0.93 / 严格 0.97）就归进去，否则另起一组；然后用同一公式比较整组，从最像的一对开始合并。上限：间隔 `gap_s` 300 秒、每组 `max_n` 30 张。没有 EXIF 时间的照片至少按隔了 30 秒算。没有嵌入时用 `color_hist`（`RULES["color"]`），settings 里记 `similarity:"color"`。没有系数的模型（bioclip-1）沿用旧规则：和上一张比，60 秒 / 0.6 / 6 张。新组的编号从已有最大 id + 1 开始。
   - 系数在 4,887 张已知物种的照片上拟合；用 4 次没整理过的野外拍摄核对（1,404 张、332 株，看图标注），BioCLIP 2.5：多拆的组 135 → 44，混错的照片 16 → 16；BioCLIP 2：标准档 44 组 / 30 张；颜色：534 → 153 组，12 → 48 张。
   - 早期测试版的批次存的是旧规则的数字（没有 `level`），继续识别时不用它们，改用当前设置。已有的组不重新划分，“重新识别”也只重算候选。
   - **补跑按当初的要求问**（`BatchRunner._as_waited`）：后来追加照片时选了不用 Pl@ntNet 或 BioCLIP，补跑仍用原来的范围（`settings.project_before`）和 BioCLIP；关掉 BioCLIP 的运行不动已有 BioCLIP 结果的组（重新识别除外），等 Pl@ntNet 的标记也保留。
   - **Pl@ntNet 额度不够时**：今日剩余次数已知、又少于要问的组数时，先给 BioCLIP 把握较小的组（`Identifier.unsure`），其余标 pending。盲测 205 组里，只用 BioCLIP 就是“高”的 41 组加不加 Pl@ntNet 都对 39 组，“低”的 43 组多对 3 组。额度每天 00:00 UTC（北京时间 08:00）重置。
   - **发给 Pl@ntNet 的照片**（`Identifier.pn_photos`）：一组超过 5 张时从头到尾均匀取 5 张；这组以前发过（或本次已经在问）的照片都还在组里时仍用那几张，答案在缓存里，不花额度；早期测试版没记发过哪几张，按前 5 张算。文件已经不在的照片不选。111 个 6–30 张的组上盲测：前 5 张、均匀 5 张、差异最大且最清楚的 5 张，首选正确 41 / 42 / 43 组，没有实际差别。
4. **准备 Identifier**：
   - 名录：`checklists.load(id)`，别名 = 各名字的 `resolver.accepted(name)`；`E_cl, missing = engine.label_matrix(names, aliases)`。
   - 图库：`library.gallery(model_id, engine.emb_cache())`；`E_arch = engine.label_matrix(library.species, accepted 别名)`。
   - 学习层：`layers.load(layer_id)`，model_id 不一致时报 MODEL_MISMATCH。
   - 图库加分参数：`models.gallery_params(model_id)`。
5. **identify**：
   - 对所有待识别组，先把 Pl@ntNet 请求提交进 `ThreadPoolExecutor(config.plantnet.concurrency)`（project 为 none 或没有 key 时跳过）。
   - 再按组号顺序处理每组：`job.check()` → `Identifier.identify` → 写组（新组追加，重算的组原位替换）→ `job.progress(inc=1, message="#12 Ficus hirta 粗叶榕（高）")`。
   - 每完成 10 组调用一次 `save_results(…, incomplete=True)`，所以可以边识别边审核。
   - 收到 `PLANTNET_QUOTA`：取消剩余的 Pl@ntNet 请求，这些组的 `status.plantnet="pending"`，`job.warn("Pl@ntNet 今日额度用完，剩余 n 组已标记待补跑")`，其余来源照常出结果。
   - 百度（`use_baidu` 且两个 key 都有）：和 Pl@ntNet 一样先排进后台线程（2 个），每组发 `baidu.photos_per_group` 张：先用问过的照片，再按组里的顺序补；已有结果的组只用问过的那些，不再花次数；某一张问不了或被拒收就用其余的，一张都没有才算没结果；“重新识别”时问不了，保留原来的结果。只补跑别的来源时（`retry` 不含 baidu），不向百度发已有的组的照片。学名在同一个后台任务里查好。`BAIDU_QUOTA` / `BAIDU_AUTH` 或连续 3 次失败（连不上，或服务器报错）就停，剩下的组标 pending，并提示有多少组。取消后不再发下一张。关掉百度或删掉 key 以后，已有的结果保留，“重新识别”且关掉百度时才去掉；关掉百度再运行，点“不再等百度”，或没有 key 时“重新识别”，等百度的标记也去掉（免费次数用完后不会自己恢复，不能一直等）。`retry` 含 baidu 而批次里关着时，只这一次问，批次的开关不变。
   - `botclip_mode=="all"` 时，Bot.CLIP 在每组里随组一起调用。
6. **botclip**（mode 为 uncertain / fallback）：对置信度为“中”或“低”、`status.botclip` 不是 done 的组（fallback 还要求 `status.plantnet` 不是 done，并且百度没有给出带学名的候选：额度用完、出错、没选或没有 key；Pl@ntNet 补到以后，已问过的 Bot.CLIP 结果保留，没问的改为 skipped；Pl@ntNet 现在能用时，（有 key，且今日剩余额度不是 0）以前标 pending、这次没重算的组不问，等“补跑 Pl@ntNet”，并提示有多少组；`retry` 含 botclip 而档位是 off 时只补 pending 的组，档位不变），取前 `clip_photos_per_group` 张调用 `clip_group`，然后重新融合这一组（Pl@ntNet 和 BioCLIP 的结果从缓存重算；这组已有的 Pl@ntNet 结果按它当时的区系 `plantnet_project` 和照片 `plantnet_fps` 取，缓存里没有就从组里的候选还原，与本次选的区系无关）。遇到 `BOTAI_DAILY_LIMIT`，剩下的组标 pending。
6b. **llm**（`llm_mode` 为 uncertain / all，实验性，`sources/llm.py`）：Pl@ntNet、Bot.CLIP 额度用完时照常复核；以后补跑它们、重新融合时沿用 LLM 原来的答案，不重复问（`_keep_llm`；68 组盲测里沿用和重问都对 45 组），“重新识别”或照片变了才重问。没有任何候选的组也问（不给候选列表）。它说照片里不是植物、而且名字不在 WCVP 里时，只提示（`no_plant`），不加候选。对没移动、本次重算过或还没复核过的组（uncertain 只取“中”“低”），把最多 3 张照片（重新编码，去掉 EXIF）和融合后的前 5 个候选交给 LLM（`llm.provider` 是 `llm_vendors.VENDORS` 里的一项，见下），答案按（照片、服务、模型、提示词版本、地区、候选、思考档位、改过的接口地址）缓存在 cache.sqlite 的 `llm`。低置信组：它选的候选排到第一（各来源排名的下标随之更新），置信度不变；中、高置信组不改顺序，选的不是首选时记 `dissent`。盲测依据见 `sources/llm.py` 开头。遇到 `LLM_QUOTA` / `LLM_AUTH` / `LLM_MODEL`（模型名不对）/ `LLM_REGION`（出口地区不支持），或连续 3 次网络失败，就停下，剩下的组标 pending；每分钟限额（429 且给出等待时间）会等待后重试。没有找到 CLI 或没有 key 时整批标 pending。`retry` 含 `llm` 时复核所有 pending / error 的组，不看置信度和当前模式。只做 LLM 复核的一次运行不加载 BioCLIP。取消时先清空排队的组，再结束正在运行的 CLI 进程。
   - 服务清单 `llm_vendors.py`（纯数据：配置、密钥、接口、设置页共用；加一家 OpenAI 兼容的服务只需加一项）。三种 `kind`：`cli`（`agy -p` / `codex exec` / `claude -p`，照片写进临时文件夹，codex 和 claude 的提示词走 stdin）、`gemini`（generateContent）、`openai`（chat/completions，图片是 data URL；OpenAI、Claude 兼容层、DeepSeek、百炼、Kimi、智谱、OpenRouter、自定义）。
   - `llm.model` 为空 = 该服务的默认模型；`gemini-4-helium*` 自动改成 `gemini-helium*`。`llm.effort`（low / medium / high）只发给 `Vendor.effort` 为真的服务（模型名含 deepseek 时同时发 `thinking: enabled`：有的中转站默认关掉它的思考，只发档位不起作用）；模型不认（400）时去掉再问一次并记住。
   - `llm.base_url` 只对 `openai` 类有效，只用于当前选中的服务（别家的 key 不会发到这个地址）；外网必须 https，http 只允许本机和局域网，且不走代理。
7. **names**：收集所有未移动的组里 `cn==""` 的候选（不只是本次重算的组，所以再运行一次会接着补；按候选名次排序，先补首选） → `resolver.remote_cn(names, config.names.remote_cn_budget)` → 回填 `cn`、`cn_source`，并对这些候选重算 `target`、`target_exists`、`archive_target`。
8. 最后 `save_results(incomplete=False)`，并对重算过的组调用 `remap_decisions`。返回 `{"batch_id","groups_added","groups_refreshed","pending":{…}}`。收到 `Cancelled` 时先 `save_results(incomplete=True)` 再重新抛出。之后再跑同一批次（只追加新照片，加上各级缓存），就从断点继续。`refresh` 中途取消时，还没重算的组号记在 results.json 的 `refresh_left`，下次运行接着重算。

“仅分组”（`BatchOptions.group_only`）：只有 scan、embed、group 和“整理照片”（生成缩略图）几步，任何来源都不问，没有 key 也能运行；BioCLIP 能用就只用来分组，不能用时按颜色和拍摄时间分。
  - 各来源的选项照样存在 `settings` 里（不生效），以后改成“分组并识别”时用；从没识别过的批次（`settings.sources` 为空），表单改按设置页的默认值填。
  - 只管新照片：已经识别过的组、它们在等的来源、没做完的重新识别（`refresh_left`）、这个批次原来的来源选项都不动。没识别完的批次另记 `identify_left: true`，列表上仍是“未完成 / 继续识别”，直到一次识别跑完。
  - 补跑、更新候选（`retry` / `changed`）仍然会问来源，但只管已识别过的组：新照片留给下一次分组（给出提示），仅分组的组不重算。只有勾“重新识别”才会识别它们。
  - 审核页里移出的照片在这种批次里是“另成新组”，不识别。

### 6.2 `Identifier.identify(paths, fps, emb)`（旧 Identifier.identify 的 numpy 版本）
```
sources = {}; status = {...}; s = engine.logit_scale
if emb is not None:
    x = normalize(emb.mean(0))
    gal_sims, gal_refs = gallery.gallery_sims(emb) if gallery else (None, None)
    open_top, log_z = engine.rank_tol(x[None], k=PER_SOURCE)          # PER_SOURCE = config.fusion.per_source = 3
    if gallery:
        arch_log_p = s * x @ E_arch - log_z[0]
        sources["bioclip"] = open_with_gallery(open_top[0], arch_log_p, gallery.species, gal_sims, gp.open_s0, gp.open_w, k=PER_SOURCE)
    else:
        sources["bioclip"] = open_top[0]
    if checklist:
        logits = s * x @ E_cl
        sims = [gal_sims[i] if (i := library.index_of(n)) is not None and gallery else -1.0 for n in cl_names]
        sources["checklist"] = top_k(cl_names, boosted_softmax(logits, sims, gp.checklist_s0, gp.checklist_w), PER_SOURCE)
    if layer:
        r = layer.predict(x, s)          # 还要和该种够像，见 6.6
        if r: sources["learned"] = r
if plantnet 启用: res = <future>.result() → sources["plantnet"] = 前 PER_SOURCE 个候选；记下 related 和 common_names
if 百度启用: sources["baidu"] = 前 PER_SOURCE 个（没有学名的占着名次，融合后去掉，记进 no_latin；占比仍按去掉前的总分算）
if botclip 本组适用: sources["botclip"], botinfo = botai.clip_group(paths[:k], fps[:k])
ranked = fuse(sources, resolver.canonical_key, weights)                 # fuse 之前先 resolver.prefetch(所有名字)
level, rule_ok = confidence(ranked[0] if ranked else None, active)
calibrated = group_calibrated(rule_ok, gp.calibrated if "bioclip" in sources else True, active)
候选字段与旧代码相同，另加：cn_source、in_checklist（canonical_key 是否属于名录的 key 集合）、related、target 等；
中文名优先级：名录 > 图库 > Pl@ntNet commonNames（含汉字的；只有台湾用名时让给百度）> 百度 > Bot.CLIP zh_name > ""（剩下的在第 7 步远程补）
target = mover.source_species_folder(folder, sci, cn, resolver, config.filing.folder_pattern)
archive_target, _, note = library.target_folder(sci, cn)
```

### 6.3 融合与置信度
- `fuse`：完全照搬旧版（三份 BioCLIP 列表取 `max(weight·p)`，再加上其他来源的 `weight·p`）。`botclip` 不属于 BIOCLIP_LISTS，按加法计入，权重 1.0，使用 `clip_group` 的平均原始置信度（与 `records.json` 里的格式一致）。权重从 `config.fusion.weights` 读，学习层的权重取 `layer.weight`。
- `confidence(best, active)`，按顺序判断：
  1. `top(plantnet)` 且 (`top(checklist)` 或 `top(bioclip)`) → (高, True)
  2. `top(checklist)` 且 p≥0.9 → (高, True)
  3. 没有 Pl@ntNet 结果时，`top(botclip)` 且 (`top(checklist)` 或 `top(bioclip)`) → (高, False)（`top(baidu)` 代替它时 → (高, True)：每组 2 张，三个测试集里“高”的组 85 / 90 / 89% 正确；盲测 100 组里这样得到的“高”41/48 = 85% 正确，换成 Pl@ntNet 是 36/42 = 86%）
  3b. 没有任何 BioCLIP 列表时，`top(plantnet)` 且 `top(baidu)` → (高, True)（每组 2 张时 158 组里 138 组对，87%。BioCLIP 在场却不同意时没有测过，不给“高”）
  4. `top(plantnet)` 且 p≥0.5，或 `top(checklist)` 且 p≥0.5，或 `top(bioclip)` 且 p≥0.5 → (中, True)
  4b. `top(baidu)` 且 (`top(plantnet)` 或 p≥0.5) → (中, True)
  5. `top(botclip)` 且 (`top(plantnet)` 或 p≥0.5) → (中, False)（两者一致不算“高”：盲测只有 22/30 = 73% 正确，与 BioCLIP 不同时 1/3）
  5b. `top(learned)` → (中, False)（这样的组约 50% 正确，其余“低”组只有 15–25%；算“低”时 LLM 会把自己的选择排到前面）
  6. 其余 → (低, True)
- `group_calibrated = rule_ok and model_calibrated and "botclip" not in active`。bioclip-2 和 bioclip-2.5 的 `fusion.calibrated` 为 true（2.5 单独校准：温度 2.115、图库 0.8/80 与 0.95/2、“高”门槛 0.99、“中”门槛 0.6，权重同 BioCLIP 2；方法见 plant-id `calibrate_model.py`）。界面在 `calibrated:false` 时显示“未校准”。

### 6.4 名录解析（`checklists.import_bytes`）
- txt：一行一条，`#` 开头为注释。支持“学名”“学名 中文名”“中文名”三种写法；只写中文名的行用 `library.cn_to_sci()` 反查学名。
- csv/tsv/xlsx：按表头找学名列（学名/拉丁名/scientific/scientificName/species/name）和中文名列（中文名/中文/cn/chinese/common）；找不到表头时，取第一列能被 parse_name 解析的列。
- 每条用 `resolver.accepted` 得到 accepted 和 family，状态记为 accepted / synonym / not_in_wcvp。返回报告。

### 6.5 图库扫描（移植 index_archive）
- 照片的标签取自最近一层文件名含二名法学名的祖先文件夹。照片自己的文件名含学名时优先用它（“Cymbidium ensifolium 建兰 (2).jpg”；不带中文名的要能在 WCVP 查到，避免“Photo edited”之类误判；WCVP 只认识文件夹的学名，而两个学名几乎一样或中文名相同时，按文件夹算，是文件名拼错了；“横蒴苣苔 Beccarinda tonkinensis-大雾岭-张三 (1)”学名后面用 “-” 隔开的是地点和拍摄者，不算进学名和中文名）；只写中文名的文件夹或照片（“建兰”），用图库里其他“学名 中文名”和已导入名录（`ChecklistStore.cn_pairs`）反查学名，查不到的记入 `unparsed_dirs`。
- 任何一层目录名在 `exclude` 里就跳过（旧逻辑只排除第一层的“0 未鉴定”）。比较时忽略开头的编号：默认 `["未鉴定"]` 也排除“0 未鉴定”“01-未鉴定”。
- `family_folder = top if is_family_dir(top)`。
- 含照片、但所有祖先都读不出学名的目录，记入 `unparsed_dirs`（最多 200 个）。

### 6.6 学习层生成
`W = normalize(E_arch + alpha · normalize(按物种求和的照片嵌入))`，与旧 `--learn` 相同：没有照片的物种保留文本嵌入。保存为 prototype，`logit_scale` 写入 meta。

- 同一个种的几个名字（`canonical_key` 相同，如 Polygonum muricatum / Persicaria muricata）合成一行，用照片多的那个名字；分成两行时两边各占一半概率，都到不了阈值。
- 概率只在学习层自己的物种之间比较，遇到图库里没有的种也会很有把握。所以 `GalleryParams.learned_min_sim`（按模型，写在 `models.json` 的 `fusion`；BioCLIP 2.5 为 0.76，其他模型 0）要求这一组和该种那一行的余弦也够高，或者和图库里该种某张照片的余弦达到 `open_s0`（0.80，图库加分的起点；`Identifier._learned`），旧的学习层同样适用；linear 头不检查。只看那一行时，同一趟考察里拍到的同一株也会被挡掉（例如和某张照片 0.90，和那一行只有 0.75）。默认权重从 3 改为 1.5。
- 依据（BioCLIP 2.5，按天留出）：归档 368 组、全部来源、完整名录，首选正确率：不用学习层 76.4%，改之前 69.8%，改之后 76.4%（拍过的种 80.2 → 85.4，没拍过的 75.0 → 73.2）；云开山 330 组、只用 BioCLIP：43.6%，42.1%，50.0%。

---

## 7. 本地 HTTP API

### 7.1 通用规则（A：`server/security.py`）
- 只绑 `127.0.0.1:<随机端口>`。`Host` 头必须等于 `127.0.0.1:<port>`，否则返回 403。
- `GET /auth?t=<token>`：用 `compare_digest` 校验后，设置 cookie `pbi_s=<token>; HttpOnly; SameSite=Strict; Path=/`，303 跳转到 `/`（如带 `?next=` 就跳过去）。
- 除 `/auth` 外，所有路由都要求 cookie `pbi_s` 有效，或请求头 `X-PBI-Token: <token>`（CLI、测试、第二实例用）。没有时，`/api/*` 返回 401 JSON，页面返回 401 中文 HTML（“请从 FloraSort 程序打开”）。
- POST/PUT/PATCH/DELETE 还要求带 `X-PBI: 1` 或 `X-PBI-Token` 头，并且 `Origin`（如果有）等于 `http://127.0.0.1:<port>`。不发任何 CORS 头。
- 响应头：`Cache-Control: no-store`、`X-Content-Type-Options: nosniff`；页面的 CSP 为 `default-src 'self'; img-src 'self' data: https://*.plantnet.org; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'`。
- 错误统一为 `{"error":{"code":"…","message":"中文","detail":""}}`，HTTP 状态码取 `PbiError.status`。成功时直接返回 JSON 对象。
- 上传：原始请求体（`Content-Type: application/octet-stream`），文件名放在 `X-Filename` 头（encodeURIComponent）。上限：名录 20 MB，学习层 300 MB。`bottle.BaseRequest.MEMFILE_MAX` 相应调大。
- 静态文件：`GET /` 返回 `ui/index.html`；`GET /<page>.html` 和 `GET /static/<file>` 从 ui 目录取。

### 7.2 系统与设置（A）
| 方法与路径 | 请求 | 响应 |
|---|---|---|
| `GET /api/status` | | `{"app":"FloraSort","version":"1.0","pid":1234,"mode":"window","data_dir":"…","wizard_done":true,"plantnet":{"configured":true,"remaining":463,"as_of":"…","reset":"明天 08:00"},"baidu":{"configured":true,"enabled":true,"photos":2,"used":214,"refused":null},"botai":{"configured":true,"clip_used_today":12,"clip_limit":100,"clip_exhausted":false},"bioclip":{"runtime":"none|installing|ready|error","active_model":"bioclip-2","installed":["bioclip-2"],"worker":"stopped|starting|ready|busy|error","device":"cuda","device_name":"…","enabled":true,"available":true},"wcvp":true,"library":{"photos":4560,"species":980},"jobs":{"active":1}}` |
| `GET /api/hardware` | | `hardware.detect()` 加上 `{"recommend":…}` |
| `GET /api/names?q=` | 学名各词的开头（如 `ery aus`）或中文名的一部分 | `{"names":[{"sci","cn"}]}`，最多 8 个。来源：名录、参考图库、查过的中文名、WCVP。输入的是完整属名时，最后一项是 `{"sci":"Ficus sp.","cn":"榕属","genus":true}`。`&checklist=<名录 id>` 时每个种多一项 `listed`（在不在这份名录里），查中文名时同名的先列名录里的；`&online=1` 时，本机没有哪个种正好叫这个中文名，就到 iNaturalist 查（`taxa/autocomplete`，只要种和杂种，换成现行名，查到的存进缓存 `inat_cn_search`）；`&online=all`（填完离开时）时 iNaturalist 也没有同名的，再查 Wikidata；有一处连不上又没查到时多一项 `"failed":true`。WCVP 没有中文名，只用来统一学名 |
| `GET /api/names/cn?sci=` | 一个学名，或属（`Ficus sp.`） | `{"cn":"…"}`：手填学名时补中文名，本机没有时联网查（TaxonClean、iNaturalist，最后 Wikidata）；大小写不限 |
| `POST /api/dialog/folder` | `{"title":"选择照片文件夹","initial":null}` | `{"path":"D:\\…"}` 或 `{"path":null}` |
| `POST /api/llm/test` | `{"trial":false}` | 检查已保存的 LLM 设置，不计费（CLI：是否安装、登录，agy 还列出模型；API：读模型列表）。`"trial":true`：让模型看一张自带的小图，确认能看图、能按格式回答（用掉一次调用）。`{"ok":true,"message","models"?}` 或 `{"ok":false,"code","message","models"?}`。`GET /api/status` 另有 `"llm":{"provider","kind","label","model","available","reason","mode"}` |
| `GET /api/llm/providers` | | `{"providers":[{"id","kind","label","short","models","default_model","key_name","key_url","base_url","effort","note","installed"}]}`（`installed` 只对 CLI 有意义，其余为 null） |
| `POST /api/open` | `{"path":"…"}` | `{}`。只允许数据目录、各批次的照片文件夹（含子文件夹）、图库根目录之内的路径，用 `os.startfile` 打开 |
| `POST /api/system/focus` | | `{}`（把窗口提到前台） |
| `POST /api/heartbeat` | | `{}`（浏览器模式下每 15 s 一次） |
| `POST /api/quit` | | `{}`，0.5 s 后调用 shutdown |
| `POST /api/diagnostics` | `{"anonymize_paths":true}` | `{"path":"…\\diag\\diag-20261118-1530.zip"}`（日志、版本、硬件、去掉密钥的配置；不含照片）。脱敏时批次编号、任务标题里的文件夹名、带空格的路径和网络路径也一起遮住 |
| `GET /api/settings` | | config.json 的完整内容 |
| `PATCH /api/settings` | 局部更新 | 完整配置 |
| `GET /api/secrets` | | `{"plantnet_api_key":{"set":true,"last4":"c024","source":"dpapi"},"botai_api_key":{…}, …}`（LLM 各服务的 key 同样在内，名字见 `llm_vendors.KEY_NAMES`） |
| `PUT /api/secrets/{name}` | `{"value":"…"}` | 该项的状态 |
| `DELETE /api/secrets/{name}` | | 该项的状态 |
| `POST /api/secrets/{name}/test` | `{"value":null}`（null 表示测试已保存的 key） | `{"ok":true,"message":"Key 有效","projects":[{"id":"k-china","title":"…"}]}`。百度的两个 key 一起测：`/api/secrets/baidu_api_key/test`，`{"value":API Key,"secret":Secret Key}`，null 用已保存的 |

### 7.3 任务（A）
- `GET /api/jobs?active=1` → `[Job]`
- `GET /api/jobs/{id}` → Job
- `POST /api/jobs/{id}/cancel` → `{"ok":true}`

### 7.4 Job JSON
```json
{"id":"j7","kind":"batch","title":"识别 2021-8-30","lane":"compute","state":"running","stage":"identify",
 "stages":[{"key":"scan","label":"扫描照片","done":214,"total":214},{"key":"embed","label":"计算图像特征","done":214,"total":214},
           {"key":"group","label":"分组","done":1,"total":1},{"key":"identify","label":"识别","done":23,"total":61},
           {"key":"botclip","label":"Bot.CLIP 补查","done":0,"total":null},{"key":"names","label":"补全中文名","done":0,"total":null}],
 "message":"#23 Ficus hirta 粗叶榕（高）","eta_s":140,"warnings":[],"notice":"","summary":[],"result":null,"error":null,
 "meta":{"batch_id":"2021-8-30-a1b2c3"},"created":"…","started":"…","finished":null}
```

### 7.5 批次（C）
| 方法与路径 | 请求 | 响应 |
|---|---|---|
| `POST /api/batches/preview` | `{"folder":"D:\\…"}` | `{"folder","exists":true,"batch_id":"…","photos":214,"new_photos":37,"raw":0,"heic":3,"no_exif":2,"cloud_only":0,"date_range":["2021-08-30 09:12:03","…"],"est_groups":14,"plantnet":{"calls":14,"remaining":463},"baidu":{"calls":28,"configured":true},"botclip":{"calls":28,"calls_existing":0,"remaining":88},"bioclip":{"available":true,"model_id":"bioclip-2","reason":""},"warnings":[]}`（预计组数只按时间粗分；`botclip.calls` 是新照片每组都问时的估计，`calls_existing` 是已有的中、低置信组最多还要问的次数）；`record`：文件夹里比本机新的批次记录 `{"file","groups","photos","moved","exported","changed"}`；`moved_from`：同名、同一批照片、但原文件夹现在不在的批次 `{"batch_id","folder"}`；没有时都是 null |
| `POST /api/batches` | `{"folder","checklist_id":null,"project":"k-china","use_bioclip":true,"layer_id":null,"use_baidu":true,"botclip_mode":"off","llm_mode":"off","grouping":{"level":"normal","gap_s":300,"max_n":30},"refresh":false,"retry":[],"aside":null,"aside_one":false,"changed":false,"group_only":false}`（`group_only`：仅分组，见 6.1；`retry` 可含 plantnet / baidu / botclip / llm；`aside`：只识别这些移出的照片（路径列表），不看文件夹里的新照片，`aside_one` 时合成一组，否则自动分组；`changed`：顺带重算照片有变动的组） | 202 `{"batch_id","job_id"}`；409 BATCH_BUSY。带 `"start":false` 时只保存文件夹和选项，不识别：200 `{"batch_id","job_id":null}`，列表里 `"draft":true`；再次保存会覆盖选项，已有组的批次返回 409 BATCH_HAS_GROUPS；之后用 `/run` 开始（空 body = 用保存的选项） |
| `GET /api/batches` | | `[batch.json 内容，另加 "job_id"（运行中任务的 id，没有为 null）]` |
| `GET /api/batches/{id}` | | 同上，单个 |
| `DELETE /api/batches/{id}` | | `{}`（有任务在跑时返回 409） |
| `POST /api/batches/{id}/no-baidu` | | 200 批次概况。“不再等百度”：这个批次关掉百度（`settings.use_baidu=false`），等百度的组去掉标记，不重新识别；正在识别时 409 BATCH_BUSY |
| `POST /api/batches/{id}/run` | 与 POST /api/batches 相同（folder 可省略） | `{"job_id"}`。用于继续未完成的、追加新照片、`refresh`、`retry:["plantnet"]` |
| `POST /api/batches/import` | `{"folder","replace":false}` | `{"batch_id","groups","photos","missing","unmoved","skipped"}`（`skipped` 是较新但读不出来的记录文件；只有读不出来或只在云端的文件时 400 `RECORD_UNREADABLE`）：读取照片文件夹里最新的 `批次记录_时间.zip`。文件夹里没有这种文件 404 `NO_RECORD`；照片一张都不在 400 `NO_PHOTOS`，内容对不上 400 `OTHER_PHOTOS`；本机已有这个文件夹的批次 409 `BATCH_EXISTS`，`replace:true` 时先把旧记录导出到数据目录的 exports 再替换。`missing` = 不在记录位置的照片数；`unmoved` = 记录里已移动、但这份照片还在原位置的组数，改回“已选未移动” |
| `POST /api/batches/{id}/folder` | `{"folder"}` | `{"batch_id","folder","missing"}`：照片文件夹换了盘符、名字或位置，记录里的路径跟着改；检查和导入相同 |
| `POST /api/batches/{id}/export` | `{"kind":"groups|species|batch","dest_dir":null}` | `{"path":"…","fallback":false}`（默认写到这批照片所在的文件夹，文件名“鉴定组表_时间.csv / 物种名录_时间.csv”；文件夹不可写时退回 `<data>\exports\`，`fallback:true`）。`batch`导出整份批次记录，见 5.3 transfer.py |

CSV 列（utf-8-sig）。组表：`group_id, confidence, calibrated, decision_status(moved|selected|skip|none), decided_sci, decided_cn, top1_sci, top1_cn, family, family_cn, share, evidence("Pl@ntNet 0.62#1; …"), n_photos, first_time, lat, lng, photos(" | " 分隔), moved_to`。物种名录：`accepted, cn, family, family_cn, n_groups, n_photos, status`（只统计已选定或已移动的组）。

### 7.6 名录（B）
- `POST /api/checklists`（原始字节 + `X-Filename`，可选 `X-Name`）→ 报告：
  `{"id","name","source_file","encoding","lines":1080,"species":1076,"synonyms":[{"input":"Callerya reticulata","accepted":"Wisteriopsis reticulata"}],"unresolved":[{"line":17,"text":"…"}],"cn_only_resolved":5,"duplicates":4,"not_in_wcvp":["…"]}`
- `GET /api/checklists` → `[{"id","name","species","created","is_default"}]`
- `GET /api/checklists/{id}` → checklist.json
- `PATCH /api/checklists/{id}` `{"name"?, "default"?}` → 列表项
- `DELETE /api/checklists/{id}` → `{}`
- `POST /api/checklists/{id}/taxonclean` → `{"job_id"}`
- `POST /api/checklists/{id}/prefetch` → 名录里还没查过 GBIF 的名字有几个：没有（或关了 GBIF 在线查询）时 `{"job_id":null,"missing":0}`，否则 `{"job_id","missing":1077}`（job 结果 `{"id","names","queried","failed"}`）。导入名录后页面自动调用：批次开始时要用每个名录名字的 GBIF 编号对上不同来源的异名，提前查好就不用在识别前等几千次请求；批次开始时还没查的，在“识别”一行显示进度，可取消。
- `POST /api/checklists/inat` `{"lat","lng","radius_km":20,"min_count":1,"name"?}` → `{"job_id"}`（结果是导入报告）。iNaturalist 上该点半径内的研究级维管植物（名录页的卡片和 `florasort-cli checklist inat` 都用它）。
- `POST /api/checklists/inat/center` `{"folder"}` → `{"lat","lng","photos","read","with_gps","cloud_only","spread_km","max_km","radius_km"}`：文件夹里照片 GPS 的中位数中心、九成照片离中心的距离和建议半径（20～200 km）；只读本文件夹（不含子文件夹），跳过只在云端的 OneDrive 文件，照片多于 500 张时均匀抽读；没有 GPS 时 400。

### 7.7 图库（B）
- `GET /api/library` → `{"roots","exclude","archive_root","scanned","photos":4560,"species":980,"n_unlabeled":100,"unparsed_dirs":[…],"embedded":{"bioclip-2":4560}}`
- `PUT /api/library` `{"roots":[…],"exclude":["0 未鉴定"],"archive_root":null}` → 同上
- `POST /api/library/scan` → `{"job_id"}`
- `POST /api/library/embed` `{}`（用当前模型）→ `{"job_id"}`；只算缺的，都算过时不加载模型

### 7.8 学习层（C）
- `GET /api/layers` → `[{"id","name","kind","model_id","dim","n_species","n_photos","threshold","weight","created","compatible":true}]`
- `POST /api/layers/build` `{"name":"云开山 2021","alpha":1.0,"threshold":0.98,"weight":1.5}` → `{"job_id"}`；先补算缺的图库特征，结束后和批次一样立即释放模型（`bioclip.unload_after_batch`）
- `POST /api/layers/import`（原始字节 + `X-Filename`）→ 列表项
- `POST /api/layers/{id}/export` `{"dest_dir":null}` → `{"path"}`
- `DELETE /api/layers/{id}` → `{}`

### 7.9 模型与运行时（D）
- `GET /api/models` → `{"active":"bioclip-2","recommended":"bioclip-2","hardware":{…},"runtime":{…},"models":[{"id","title","year","arch","dim","download_mb","disk_mb","requires":{"ram_gb":12,"vram_gb":6},"speed_note":"…","calibrated":true,"experimental":false,"license","citation","state":"installed|partial|not_installed|installing","installed_at","job_id":null}]}`
  未安装的模型另带 `"local":{"found":3,"total":4,"found_mb":1719,"missing_mb":2541,"pack":false,"sources":["Hugging Face 缓存"]}`：本机已有的文件（见 `bioclip/localfiles.py`）扫描到完整模型包时为 `"pack":true`，另带 `"path"`（包所在文件夹）和 `"same_drive"`（与模型目录同盘，安装时用硬链接）；扫描本身不安装，卡片上提示再点“从本机安装”。
- `POST /api/models/{id}/install` `{"keep_raw":false}` → `{"job_id"}`（download 通道）。本机已有的文件（HF 缓存里按 sha256 命名的 blob、扫描过的文件夹、完整模型包）先硬链接（同盘）或复制过来，再照常校验 sha256，不符的才下载。
- `POST /api/models/scan-local` `{"folder":"D:\\…"}` → `{"job_id"}`（download 通道）：在文件夹里按大小 + sha256 找注册表里的文件和完整模型包，记入 `models\local_sources.json`；结果 `{"folder","found_files","packs":["bioclip-2"],"models":{id: local}}`
- `POST /api/models/{id}/activate` → `{}`（engine 在下次调用时重新加载）
- `DELETE /api/models/{id}` → `{}`
- `GET /api/runtime` → `{"state":"none|installing|ready|error","source":"managed|config|env|null","python":"…","torch":"2.11.0+cu128","cuda":true,"device_name":"…","variant":"cu128","error":""}`
- `GET /api/runtime/candidates[?refresh=1]` → `[{"python","prefix","kind":"venv|conda|python","python_version","torch","cuda","open_clip","usable","note","current"}]`：这台电脑上已经装了 torch / open_clip 的 Python（只看 dist-info，不启动解释器，缓存 10 分钟；见 `bioclip/pyfind.py`）。用哪个仍走 use-python 校验。
- `POST /api/runtime/install` `{"variant":"auto|cu128|cpu"}` → `{"job_id"}`
- `POST /api/runtime/use-python` `{"python_exe":"C:\\…\\python.exe"}` → runtime 状态（校验失败返回 400 并附原因）
- `POST /api/runtime/test` → `{"job_id"}`（hello + 加载当前模型 + 编码内置样图，结果为 `{"device","load_s","img_s","top1":"…"}`）
- `DELETE /api/runtime` → `{}`（只删托管的 venv）

### 7.10 审核页（C：`api_review.py`；路径和请求/响应体与旧 review_server **完全一致**）
- `GET /b/{id}/` → `ui/review.html`（`/b/{id}` 301 跳转到加 `/` 的地址）
- `GET /b/{id}/results.json`；`GET /b/{id}/decisions.json`（文件不存在返回 404）
- `GET /b/{id}/photo?g=<gid>&i=<idx>` → 按 results 查路径 → `mover.current_path` → `load_image(max_side=2400)` 输出 JPEG；`&full=1`（大图放大时）给原尺寸，最长边不超过 12000；参数不对返回 404
- `GET /b/{id}/thumbs/{name}`：name 必须匹配 `^[0-9a-f]{16}\.jpg$`
- `POST /b/{id}/save` body 为全部 decisions → `{"ok":true,"decisions":{…}}`
- `POST /b/{id}/apply` `{"gid":12,"decision":{…}}` → `{"ok":true,"decision":{…}}`
- `POST /b/{id}/undo` `{"gid":12}` → `{"ok":true,"decision":{…}}`
- `POST /b/{id}/delete` `{"gid":12,"path":"<results 里的照片路径>"}` → `{"ok":true,"decision":{…},"where":"bin|cloud|folder|missing"}`：删除还没移动的组里的一张照片。`bin` = 移到 Windows 回收站（`trash.py`，SHFileOperation）；`cloud` = 只在云端的 OneDrive 照片，删除后在 OneDrive 网页版的回收站；`folder` = 这个位置没有可用的回收站（网络盘、U 盘、关掉了回收站、路径过长），移到照片旁边的 `_已删除` 子文件夹；`missing` = 文件本来就不在了，只从列表移除。程序自己不做永久删除（文件大到回收站放不下时，Windows 会先问用户是否永久删除）。照片必须属于这一组、在批次文件夹内；那个位置的文件已经换成另一张照片（fp 和拍摄时间都不同）时拒绝。
- `POST /b/{id}/aside` `{"gid":12,"path":"…"}` → `{"ok":true,"decision":{…},"decisions":{…}}`：把照片移出还没移动的组，文件不动。`POST /b/{id}/assign` `{"gid":3,"paths":["…"]}` → `{"ok":true,"decision":{…},"decisions":{…},"done":1,"error":""}`：把未分组的照片归入一组（原来的或别的）；`"take":true`时也可以是别的未移动组里的照片（整组并入）；那一组已经移动过时，照片和同名 RAW 立即移进它的物种文件夹（多张时中途出错，前面的保留，`error` 说明原因）。`aside`、`assign`、`delete` 都返回全部 decisions，因为可能涉及两组。正在识别、还没存进新组的照片（`mover.claim`）不能归入、删除，也不会被还原到旧组。`photo?g=&i=&v=`：`v` 是照片指纹的开头，编号变了也能取到同一张。
- `POST /b/{id}/target` `{"gid":12,"decision":{…}}` → `{"ok":true,"folder":"Ficus hirta 粗叶榕","stay":false}`：确认移动前告诉用户会移进哪个文件夹（接受名，或这个种已有的文件夹）；`stay` = 照片已经在里面。
- 请求头 `X-PBI-Record`：`GET decisions.json`（404 也带）和 `GET results.json`的响应带上当前记录的编号（导入时生成，存在批次目录的 `record_id`，本机识别的为空）；页面先后读这两个文件，编号不同说明导入刚好在中间换了记录，就重新读；页面的写请求带回它，不一致时拒绝（“这个批次的记录已经换成导入的记录，请重新加载页面”；检查和操作在同一把批次锁里），否则导入前打开的页面会把旧选择写进新记录。
- `GET /b/{id}/position` → 上次审核看到的位置 `{"gid":"12","filter":"todo","time"}`，没有时 `{}`；`POST /b/{id}/position` `{"gid","filter"}` → `{"ok":true}`。存在批次目录的 `review_pos.json`（每次启动端口都变，localStorage 留不住）。页面打开时滚到这一组；它已处理时滚到后面第一个还在列表里的组。
- `GET /b/{id}/decisions.json` 时先核对：删除过、又从回收站还原到原处的照片（同名且 fp 相同）重新回到它的组。组已经移动时不加回去，下次识别把它当新照片。确认移动前也先核对一次。
- 这几个 POST 出错时返回 HTTP 200 + `{"ok":false,"error":"中文"}`（保持旧审核页的行为）。

---

## 8. BioCLIP：worker、运行时、模型

### 8.1 进程启动（`WorkerClient.start`）
```
<python.exe> -s -u -X utf8 <worker_script> --log <logs>\worker.log
cwd = <data>\cache\tmp；stdin/stdout = PIPE（二进制）；stderr 追加写入 worker.log；creationflags = CREATE_NO_WINDOW
env = 当前环境 + {PYTHONUTF8=1, PYTHONNOUSERSITE=1, PYTHONDONTWRITEBYTECODE=1, HF_HUB_OFFLINE=1,
                  TRANSFORMERS_OFFLINE=1, CUDA_MODULE_LOADING=LAZY}；去掉 PYTHONPATH 和 PYTHONHOME
```
- `run_worker.py` 自己把所在目录插入 `sys.path`，然后 `import pbi_worker.protocol`。启动时先保存 `out = sys.stdout.buffer`，再执行 `sys.stdout = sys.stderr`，防止第三方库的 print 污染协议。
- worker 读到 stdin EOF 或收到 `shutdown` 就退出，主进程崩溃也不会留下孤儿进程。worker **不 import florasort，也不 import pybioclip**。
- 主进程：读线程逐行解析 stdout；同一时间只有一个请求（加锁）；超时就 kill worker 并抛 WORKER_TIMEOUT。进程意外退出时自动重启一次并重试，再失败抛 WORKER_CRASHED（附 worker.log 末尾 20 行）。空闲 `idle_unload_min` 分钟后 stop。

### 8.2 消息格式（逐行 UTF-8 JSON，`ensure_ascii=True`，`\n` 结尾）
- 请求 `{"id":7,"op":"embed_images","args":{…}}`
- 进度 `{"id":7,"event":"progress","done":16,"total":64}`
- 成功 `{"id":7,"ok":true,"result":{…}}`
- 失败 `{"id":7,"ok":false,"error":{"code":"CUDA_OOM|FILE|NOT_LOADED|BAD_REQUEST|INTERNAL","message":"…"}}`
- 数组统一编码为 `{"dtype":"float32|float16","shape":[n,d],"b64":"<小端原始字节的 base64>"}`

| op | args | result |
|---|---|---|
| `hello` | `{}` | `{"protocol":1,"worker_version":"1.0","python":"3.12.7","torch":"2.11.0+cu128","open_clip":"3.3.0","cuda":true,"device_name":"NVIDIA GeForce RTX 4060 Laptop GPU","vram_mb":8188}` |
| `load` | `{"model_dir":"…","device":"auto|cuda|cpu","precision":"fp16|fp32","preprocess":"tol_resize|open_clip"}` | `{"model_id":"bioclip-2","dim":768,"logit_scale":100.0,"n_tol":350398,"device":"cuda","device_name":"…","load_s":7.9}` |
| `embed_images` | `{"paths":[…最多 64 个],"batch_size":16}` | `{"emb":<f32 [n,D]，失败行为 0>,"failed":[3],"errors":{"3":"cannot identify image"}}`，处理过程中发 progress |
| `rank_tol` | `{"q":<f32 [m,D]>,"k":3}` | `{"idx":[[i1,i2,i3]],"prob":[[p1,p2,p3]],"log_z":[3.21]}` |
| `tol_rows` | `{"idx":[123,456]}` | `{"rows":<f32 [len,D]>}` |
| `text_embed` | `{"names":[…最多 32 个]}` | `{"emb":<f32 [n,D]>}` |
| `unload` / `ping` / `shutdown` | `{}` | `{}` |

worker 实现要点（`engine.py`）：
- 加载：`model, _, preprocess_val = open_clip.create_model_and_transforms("local-dir:" + model_dir)`，`tokenizer = open_clip.get_tokenizer("local-dir:" + model_dir)`，然后 `model.eval()`，`logit_scale = model.logit_scale.exp().item()`。如果 local-dir 不认 `open_clip_pytorch_model.bin`，退回 `open_clip.create_model(<config 里的 model_cfg>)` + `open_clip.load_checkpoint`。**不调用 torch.compile**。
- 预处理：`tol_resize`（bioclip-1 和 bioclip-2 用；与 pybioclip 和现有盲测完全一致）：`load_image(path, 448)`（draft + exif_transpose + RGB + thumbnail）→ `transforms.Compose([ToTensor(), Resize((224,224), antialias=True), Normalize((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])`。`open_clip`（bioclip-2.5 用）：`load_image(path, 448)` 后套用 `preprocess_val`。
- 编码图片：CUDA 上用 `torch.autocast("cuda")`，输出 `F.normalize(feats.float())`。遇到 `torch.cuda.OutOfMemoryError` 就把 batch 减半重试，减到 1 仍失败报 CUDA_OOM。
- ToL：从 `tol_plants_f16.npy` 读入，CUDA 上以 fp32 放到显存（OOM 时退到 fp16），CPU 上用 fp32。`logits = s · q @ T` → `log_z = logsumexp`，`topk(softmax)`。
- 文本：80 条 OpenAI ImageNet 模板（从 pybioclip 的 `OPENA_AI_IMAGENET_TEMPLATE` 复制到 `templates.py`，注明 MIT 出处）。逐条编码、归一化后取平均再归一化，与旧 `bioclip_engine.text_embed` 相同。

### 8.3 主进程 engine（`engine.py`）要点
- `embed`：先查 EmbedCache，缺的才发给 worker。每 64 张一块，`job.check()` 放在块与块之间；HEIC 先用 `imaging.worker_path` 转成 JPEG；每块的结果立即写入缓存。
- `rank_tol`：把 worker 返回的 idx 用 `TolIndex.names` 映射成名字。
- `label_matrix`：先按名字或别名找 ToL 的位置，用 `tol_rows` 一次取回；ToL 里没有的名字查 `txt:<name>` 缓存，还没有就调用 `text_embed`（每次 32 个）并写入缓存。返回 `[D, n]`。

### 8.4 模型注册表 `resources/models.json`（D 在开工时运行 `tools/update_model_manifest.py`，通过 HF API 填好 revision、size、sha256(lfs.oid) 后提交）
| id | 标题 | 模型仓库 | 权重 | ToL（数据集仓库/文件） | dim | preprocess | 状态 |
|---|---|---|---|---|---|---|---|
| `bioclip-1` | BioCLIP（2024，ViT-B/16） | imageomics/bioclip | open_clip_pytorch_model.bin 598.6 MB | imageomics/TreeOfLife-10M：`embeddings/txt_emb_species.npy` 787 MB + `.json` 66 MB | 512 | tol_resize | 未校准；低配推荐 |
| `bioclip-2` | BioCLIP 2（2025，ViT-L/14） | imageomics/bioclip-2 @2957b322… | open_clip_model.safetensors 1.71 GB | imageomics/TreeOfLife-200M @5f2dc493…：`embeddings/txt_emb_species.npy` 2,664,821,888 B + `.json`（与 pybioclip、本机 data\tol 的文件一致） | 768 | tol_resize | **已校准，默认** |
| `bioclip-2.5` | BioCLIP 2.5（2026，ViT-H/14） | imageomics/bioclip-2.5-vith14 | open_clip_model.safetensors 3.94 GB | TreeOfLife-200M：`embeddings/txt_emb_bioclip-2.5-vith14.npy` 3.26 GB + `.json` 84 MB | 1024 | open_clip | 单独校准；8 GB 显存推荐 |

每个模型都另外下载 `open_clip_config.json`。下载地址：模型为 `{endpoint}/{repo}/resolve/{rev}/{file}`，数据集为 `{endpoint}/datasets/{repo}/resolve/{rev}/{file}`。
安装流程：下载到 `models\.partial\<id>\` → `build_plant_subset` → 默认删除原始 npy 和 json → 写 `model.json` → 整个目录 `os.replace` 成 `models\<id>` → 加载一次并编码样图做自检。
安装后约占：bioclip-1 约 0.8 GB，bioclip-2 约 2.3 GB，bioclip-2.5 约 4.7 GB。下载量：约 1.45 / 4.4 / 7.3 GB。

### 8.5 运行时安装（`RuntimeManager.install`，download 通道，日志写 runtime-install.log，每步可以取消，失败后重试会跳过已完成的步骤）
`resources/runtime_manifest.json`（D 在构建时用 `tools/update_runtime_manifest.py` 生成，并用 HEAD 请求验证各镜像都能访问）：
```json
{"schema":1,"python":"3.12",
 "uv":{"file":"uv-0.12.10-py3-none-win_amd64.whl","path":"packages/…/uv-0.12.10-py3-none-win_amd64.whl","size":0,"sha256":"…"},
 "pypi_file_hosts":["https://mirrors.aliyun.com/pypi/","https://files.pythonhosted.org/"],
 "wheels":{"cu128":[{"file":"torch-2.11.0+cu128-cp312-cp312-win_amd64.whl","size":2753189216,"sha256":"…"},
                    {"file":"torchvision-<配套版本>+cu128-cp312-cp312-win_amd64.whl","size":0,"sha256":"…"}],
           "cpu":[{"file":"torch-2.11.0+cpu-cp312-cp312-win_amd64.whl","size":114469197,"sha256":"…"},{"file":"torchvision-…+cpu-…","size":0,"sha256":"…"}]},
 "wheel_mirrors":{"cu128":["https://mirrors.aliyun.com/pytorch-wheels/cu128/","https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/","https://download.pytorch.org/whl/cu128/"],
                  "cpu":["https://mirrors.aliyun.com/pytorch-wheels/cpu/","https://download.pytorch.org/whl/cpu/"]},
 "worker_requirements":["open_clip_torch==3.3.0","pillow","numpy<3"]}
```
步骤：
1. 预检：可用磁盘空间 cu128 ≥ 8 GB、cpu ≥ 1.5 GB；运行时目录在 OneDrive 下时给出警告。
2. 下载 uv 的 wheel（用 `download()`，经过 sha 校验），用 zipfile 取出 `uv-*.data/scripts/uv.exe`，放到 `runtime\uv\uv.exe`。
3. 执行 `uv python install 3.12 --install-dir runtime\python`，环境变量 `UV_PYTHON_INSTALL_MIRROR=<config.network.python_mirror>`（失败就去掉这个变量重试）、`UV_CACHE_DIR=runtime\uv-cache`；然后用 glob 找到 `runtime\python\cpython-3.12*\python.exe`。
4. `uv venv runtime\venv --python <上一步的 python.exe>`。
5. 用 `download()` 下载 torch 和 torchvision 的 wheel 到 `runtime\downloads\`（多镜像、续传、校验）。
6. `uv pip install --python runtime\venv\Scripts\python.exe <两个本地 wheel> <worker_requirements…> --index-url <config.network.pypi_index>`，失败换 `https://pypi.org/simple` 重试。
7. 冒烟测试：启动 worker 发 `hello`。装的是 cu128 但 `cuda=false` 时，提示“显卡驱动可能过旧；改用 CPU 版？”。
8. `uv cache clean`，删除 downloads，写 `runtime.json`。

“使用已有 Python”：`probe(exe)` 通过（torch 和 open_clip 都能导入）后写入 config。**本机可以直接用 `D:\plant-id\.venv\Scripts\python.exe`**（anaconda 的 torch 2.11 cu128 + open_clip 3.3.0）。

### 8.6 推荐规则（`hardware.recommend`）
- NVIDIA 显卡，驱动 ≥ 570：运行时用 cu128；否则用 cpu（提示可以更新驱动）。
- 显存 ≥ 8 GB 且内存 ≥ 16 GB：推荐 bioclip-2.5（磁盘装不下 2.5 时退回 bioclip-2）。
- 显存 6–8 GB 且内存 ≥ 16 GB：推荐 bioclip-2，注明 2.5 也能跑（显存峰值约 3.5 GB）。
- 显存 4–6 GB：推荐 bioclip-2（fp16）。
- 没有 NVIDIA 显卡：内存 ≥ 8 GB 推荐 bioclip-1，bioclip-2 注明“较慢”；内存 < 8 GB 时不建议安装本地模型。

---

## 9. 前端（E）

- 纯 HTML + 原生 JS（ES2020），不需要构建，不引用任何 CDN。中文文案直接写在页面里（英文界面以后再做）。`app.css` 沿用 review.html 的 CSS 变量和深浅色主题。
- `app.js`：
  - `api(method, path, body)`：自动带 `X-PBI: 1`，非 2xx 时 toast 显示 `error.message`；
  - `upload(path, file)`：原始字节 + `X-Filename`；
  - `pollJob(id, onUpdate)`：每 1 s 轮询，直到任务结束；
  - `pickFolder(title)`：调用 `POST /api/dialog/folder`；
  - 顶栏：每 5 s 调 `/api/status`，显示“Pl@ntNet 剩余 x”（还不知道时为“已设置”）、“Bot.CLIP 剩余 x”（被服务器拒绝后为“已达上限”）、百度说过次数用完且设置里没关时显示“百度次数已用完”、BioCLIP 状态（空闲时只写“BioCLIP 2.5”）、后台任务数（没有任务时不显示）；
  - 模型一律显示名称，不显示编号（`modelName()`：`bioclip-2.5` → “BioCLIP 2.5”，`bioclip-1` → “BioCLIP（2024）”，和 `models.json` 的 `short_title` 相同；审核页有同样的一份）；
  - 导航：批次 / 名录 / 参考图库 / 本地模型 / 设置；
  - 页脚：“Powered by Pl@ntNet”。
- **index.html**（批次）：
  - 批次卡片：显示组数、高/中/低、已移动数、待补跑数、未完成标记；按钮有“审核”（打开 `/b/<id>/`）、“追加照片 / 重新识别”（从未识别过的批次写“追加照片 / 识别”）、“补跑 N 组”（一次补跑现在能用的来源，N 只算这些来源等待的组；不能补跑时按钮变灰，旁边写原因，如“Pl@ntNet 额度 明天 08:00 恢复”；批次里关了百度或没有百度 key 时，不算在等百度；百度说次数用完后，等它的批次多一个“不再等百度”）、“导出”（组表、物种名录、批次记录）、“删除记录”。照片文件夹不在时显示“找不到文件夹”和“重新指定…”。“导入批次”选照片文件夹，读取里面的批次记录。
  - 新建：选文件夹（对话框或粘贴路径，自动去掉引号）→ 预检（照片数、待识别、预计组数、HEIC、同名 RAW，为 0 的不显示；已设置的来源今日剩余多少；只在云端、没有拍摄时间等写成提醒）→ 选项，常用的在前：名录、Pl@ntNet 范围 k-china / all / none、BioCLIP 开关和当前模型、百度开关（没有 key 时变灰并注明去哪里填）、Bot.CLIP 四档、LLM 复核三档、学习层（默认关）、“高级”里的分组参数（已有批次时，“重新识别”在“开始识别”上方；还有别的来源可用却只留了 Bot.CLIP 时，注明每天约多少组、结果只有中、低置信）→ 开始，或“保存，稍后识别”。第一次识别一个文件夹前，先试着在里面建一个会自动删除的文件（`paths.why_read_only`）；建不了就问要不要继续：识别可以做，但照片移不走（409 `FOLDER_READ_ONLY`，确认后带 `read_only_ok` 再发一次；命令行只提醒）。表单开着时去别的页面再回来，内容还在：离开时把文件夹、改过的选项和滚动位置存进 `sessionStorage`，回来重新预检；没改过的选项按现在的设置，所以中途填的 key、改的默认值会生效；从表单里的链接去建了名录，回来就选上它。收起、保存或开始识别后不再恢复；程序关闭后也不留。
  - 进度面板：分阶段的进度条、预计剩余时间、警告列表、取消按钮、“边识别边审核”；LLM 复核的小结不算警告，单独一行（Job 的 `summary`）；额度用完时显示一行说明：现在用哪些来源继续、什么时候可以补跑（Job 的 `notice`）。
  - 首次启动且 `wizard_done=false` 时跳转到 wizard.html。
- **wizard.html**：分 4 步（没有 BotAI，它的 key 和申请方法只在设置页），用不到的直接点“下一步”；填了没保存的 key 或图库文件夹，点“下一步”“完成”时先保存，保存不成就留在这一步：① Pl@ntNet key（附申请步骤，可以当场测试，注明“上传前会去掉照片里的 GPS 等 EXIF 信息”）；② 本地模型（显示硬件和推荐，链接到模型页；安装开始后按钮变灰，失败后可以再试；模型装好了而运行环境没装成时，按钮是“安装运行环境”）；③ 参考图库根目录；④ 导入名录。完成后 `PATCH settings {"wizard_done":true}`。
- **checklists.html**：上传 txt/csv/xlsx；显示解析报告（异名→现行名逐条列出、无法识别的行；为 0 的数字不显示）；名录编号在名称的悬停提示里；改名、设为默认、删除；“用 TaxonClean 校对”按钮。“按地点从 iNaturalist 生成名录”卡片：纬度、经度（可从照片文件夹的 GPS 读取）、半径、最少观察次数。导入或生成之后自动预取 GBIF（进度条，可取消）。
- **library.html**：编辑根目录和排除名单、“保存”和“保存并扫描”（有改动没保存时点“扫描图库”也会先保存）、计算特征（显示当前模型）、统计数字、读不出学名的文件夹列表；BioCLIP 不能用时提示图库只用来补中文名。界面不再显示归档根目录（接口和已存的设置保留）。下半部分是**学习层**：从图库生成（alpha / 阈值 / 权重折叠在“高级”里）、导入 .npz、导出、删除、模型不匹配时显示红字提示。
- **models.html**：硬件卡片 + 推荐；① 运行环境卡片（状态、测试、安装 cu128 或 cpu、使用已有 Python、卸载；就绪后，除状态和测试以外都收进“更换或重新安装”）；② 三张模型卡（简介、大小、“已校准 / 未校准 / 实验性”、下载进度、设为当前、删除；配置要求、速度、许可折叠）。简介来自 `models.json`，由 `tools/update_model_manifest.py` 生成，两处文字必须一致（有测试）。
- **settings.html**：每个区块单独保存，和已存的设置不同时在保存按钮旁显示“有改动未保存”（比较的是值：改回原样就消失；key 输入框不算）。Pl@ntNet、百度（两个 key 一起测试和保存）、BotAI 的 key（只能写入；可测试；显示后 4 位）、默认 Pl@ntNet 范围、Bot.CLIP 默认档、分组参数、网络（代理、HF 端点、PyPI 镜像）、空闲卸载时间（改了立即生效）、打开数据或日志目录、导出诊断包、关于（版本、THIRD_PARTY_NOTICES 内容：Pl@ntNet、BioCLIP 引用、WCVP 和 GBIF 的 CC BY、iNaturalist、BotAI 条款）。
- **review.html**：从旧版复制，只做以下小改：
  1. 唯一的 POST 帮助函数（旧版第 315 行）加 `X-PBI: 1` 头；
  2. 顶部加“← 批次列表”链接（指向 `/`）和“导出”菜单（调用 `POST /api/batches/<id>/export`，batch_id 从 `location.pathname` 取）；
  3. `g.calibrated===false` 时显示“未校准”标签；
  4. `c.in_checklist===false` 时显示黄色“名录外”标签；
  5. `g.status` 里 plantnet / baidu / botclip / llm 有 `"pending"` 时显示“待补跑”；（批次里关了百度或没有百度 key 时不显示 baidu）；`g.baidu.no_latin` 显示成“百度还给出：…（没有查到学名）”；
  6. 证据标签是按通用方式渲染的，“Bot.CLIP”会自动显示，无需改动；
  7. 一组可以有 30 张照片：右侧候选栏随滚动停在顶部（`--head` 是页头高度），超过 12 张时缩略图排得更密。
  8. 照片上的“移出”按钮把照片移到“未分组”；在那里可以放回原组、归入其他组（按拍摄时间由近到远列出）、自动分组重新识别，或合为一组识别；进度在本页显示；
  9. 每组照片最后的“＋”：添加未分组的照片，或把别的整组并进来（可撤销）；
  10. （只有一个框，见第 23 条）“其他”：点进名称框列出本批次已选的种（离得近的组在前），输入时按学名开头或中文名查找，点一下就填好；只填学名时自动补中文名；只填中文名时，只有一个种叫这个名字就自动补上学名，否则提示；可以粘贴“学名 中文名”（先后不限，可带作者和括号）；几个种同名时点名称框选择；自动补的中文名可以换成别的，但不能只删掉（会再补上）；
  11. 候选不再逐条显示目标文件夹（确认时显示）；候选里的文字可以选中复制，拖选不算选种；
  12. 只认到属：学名框填“Ficus sp.”（或 WCVP 里有的属名“Ficus”），移进“Ficus sp. 榕属”；“Ficus sp. 1”和“Ficus sp. 2”是两个文件夹；不会并进同属的种；
  13. 批量移动出错时不逐组弹窗，页面上方按原因列出没有移动的组；保存失败时一直显示原因和“重试保存”，每 10 秒自动重试，存好之前不导出；“未选”里选了“其他”但没填学名的组还留着；
  14. 顶栏在 1280 宽时占一行：只显示照片文件夹名（完整路径、来源、名录、模型在悬停提示里，放不下时先缩短它），数量写在筛选和按钮上，绿色主按钮是“移动已选”（移动时显示“正在移动 i/n”）；没有“保存”按钮，只显示“未保存 / 已保存”，保存失败时才出现“重试保存”；
  15. 候选的序号 1–9 只在带绿框的当前组显示（数字键只对这一组有效；哪组是当前组见第 18 条）；
  16. 不用 `alert()`：移出、归入、删除、单组移动、撤销的失败原因留在页面下方，不会被后面的提示盖掉，点 × 关闭；同一件事后来做成了，它自己消失（没能归入的照片每个目标组一条，归入了任何一组或删除的照片不再算在内）。其余失败用普通提示；
  17. 离开前先保存：点页面里的链接时等存好再走，存不上才问要不要离开；刷新、后退、关浏览器标签时发一个在页面关闭后仍会送达的请求（`keepalive`，上限 64 KB，所以只发还没移动的组的选择，不发归服务器管的字段和 `target`；没提到的组服务器原样保留），已知存不上、或选择太多（约 700 组以上）时浏览器会问“离开此页？”。关程序自己的窗口时这种请求不一定送得到，所以由窗口负责（`shell/window.py` 的 `Closing`）：在审核页先不关，调用页面的 `beforeClose()`，存好了才关；存不上，或 15 秒没有回答，就问“最近的选择没有保存成功：… 仍然退出？”；其他页面直接关。`GET decisions.json` 会等正在进行的移动和更早的保存做完；
  18. 当前组（绿框，显示序号，数字键、Enter、退格作用于它）跟着鼠标：鼠标移到或点到哪组就是哪组，用滚轮滚动后是鼠标下面的那组。用过快捷键后，鼠标要移动 8 像素以上才会接手；页面自己滚动、正在学名框里输入、按着鼠标拖选时都不变；
  19. 取消选择：再点一次已选的候选或“跳过”，点“取消选择”按钮（有选择时才出现；填了名称时写“清除名称”），或按退格；双击的第二下不算，双击或拖选候选里的字（复制学名）也不算，数字键不会取消（采纳高置信后，常用数字键确认并看下一组）。点“其他”的圆点不会取消，免得丢掉已填的名称；用按钮清掉填好的名称时可以撤销。正在移动的组不能取消。在“未选”里选了种，这组会从列表消失，所以给出“撤销”。“跳过”表示不归类（不再算“未选”），暂时定不了的不选就行；
  20. 大图缩放：滚轮以鼠标位置为中心放大（最多 12 倍），拖动或方向键移动，`＋ － 0` 或照片下方的按钮放大、缩小、还原，放大后双击也还原；放大后翻页用两侧按钮、空格或 PageUp / PageDown，翻页就还原。照片比 2400 像素大、放大到不够清楚时，自动换成原尺寸。大图打开时滚轮和方向键不再滚动后面的页面；

  21. 按 `0` 跳到当前组的学名框（在框里只是光标过去，填了字才算选“其他”），`S` 跳过（以前是 `0`）。在框里按回车：填好这组并到下一组，不移动照片；填的是中文名时等查到学名再走，没查到、几个种同名或连不上时光标回到这组的名称框；名称没改时再按一次回车会重新查。等的时候用户已经去了别的组，就不再跳；这时 1–9、S、回车、退格对这组不起作用，免得刚填的名称丢掉。Esc 先收起列表，再按一次离开输入框；
  22. 中文名在本机查不到时到 iNaturalist 查（输入停顿约 0.7 秒后，或离开学名框时；设置里关了 iNaturalist 中文名就不查）。列表里不在本批次名录里的种标“名录外”；几个种同名时仍由用户选，不会自动选名录里的那个；
  23. 名称只有一个框，写“学名 中文名”（和文件夹名一样）：填其中一个，另一个自动补上；两个都写就照写的用。框下说明还缺什么：没查到学名、几个种同名、没有中文名（可以接着写在后面）。改其中一个时，另一个如果是自动补的就跟着重查，自己写的不动：改学名，原来的中文名去掉重查；改中文名，查清楚之前这组没有学名（不会移动），是同一个种就把学名放回去，没查到就空着，原来的学名列在联想列表第一条（“原来的学名”）。候选没有中文名时，选中后也会去查。联网的查询最多同时三个，不占满页面的连接；
  24. 移动前说明哪些组没有中文名（新建的文件夹只有学名）、哪些组还没有学名（这次不移动）；移动前把缺的再查一次（最多等 4 秒），已经知道没有的学名不重查；
  25. 仅分组的组：不显示置信度和候选，只有名称框；回车立刻到下一个还没有学名的组（没填，或填的中文名没查到），光标直接进框，不等查名，没查到的用提示告知；空着按回车就跳过这组。整个批次都是这种组时，不显示“低置信”和“采纳高置信”；
  26. 触摸屏：大图里双指缩放、移动，放大后单指拖动，没放大时左右滑动翻页。大图里拦下默认的滚动手势，否则快速滑动后约半秒内的点按会被浏览器吞掉；
  其余逻辑和快捷键保持不变。需要一直看得见、不能折叠的话（照片发给谁、上传前去掉 GPS 等 EXIF、每天多少次和怎么计费、“未校准”的意思、LLM 只重排低置信组）由 `test_ui_static.test_what_must_not_be_folded_away` 检查。

---

## 10. 打包（A）

`requirements-build.txt`（固定版本，就是 .venv-build 里现有的版本，另加 pytest）：
```
bottle==0.13.4  pywebview==6.2.1  pythonnet==3.2.1  clr_loader==0.3.1  numpy==1.26.4  pillow==13.0.0
pillow-heif==1.8.1  openpyxl==3.1.5  requests==2.34.2  pyinstaller==6.22.3  pyinstaller-hooks-contrib==2026.10  pytest
```
`build\FloraSort.spec`：
```python
import os
from PyInstaller.utils.hooks import collect_submodules
ROOT = os.path.abspath(os.path.join(SPECPATH, '..')); SRC = os.path.join(ROOT, 'src')
datas = [(os.path.join(SRC,'florasort','ui'), 'florasort/ui'),
         (os.path.join(SRC,'florasort','resources'), 'florasort/resources'),
         (os.path.join(SRC,'pbi_worker'), 'pbi_worker'),            # 只作为数据文件，由外部 python 运行
         (os.path.join(ROOT,'data_bundled','wcvp.sqlite'), 'data'),
         (os.path.join(ROOT,'LICENSE'), '.'), (os.path.join(ROOT,'THIRD_PARTY_NOTICES.md'), '.')]
a = Analysis([os.path.join(SRC,'florasort','__main__.py')], pathex=[SRC], datas=datas,
    hiddenimports=collect_submodules('florasort') + ['webview.platforms.edgechromium','webview.platforms.winforms',
                   'clr_loader','pythonnet','pillow_heif','bottle'],
    excludes=['torch','torchvision','open_clip','timm','pandas','scipy','matplotlib','IPython','pytest',
              'PyQt5','PyQt6','PySide6','numba','gensim','sklearn','cv2'])
pyz = PYZ(a.pure)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name='FloraSort', console=False, upx=False,
          icon=os.path.join(SPECPATH,'icon.ico'), version=os.path.join(SPECPATH,'version_info.txt'))
cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name='florasort-cli', console=True, upx=False,
          icon=os.path.join(SPECPATH,'icon.ico'), version=os.path.join(SPECPATH,'version_info.txt'))
coll = COLLECT(gui, cli, a.binaries, a.datas, upx=False, name='FloraSort')
```
`__main__.py` 的分派规则：argv 带子命令时交给 `cli.main`；exe 名为 `florasort-cli.exe` 且没有参数时打印帮助；其余情况进入 `run_gui`（参数 `--browser`、`--home`、`--debug`）。

`build\build.ps1` 的步骤：
1. `uv pip install --python .venv-build -r requirements-build.txt`
2. `data_bundled\wcvp.sqlite` 不存在时：`.venv-build\Scripts\python tools\make_wcvp_db.py --csv D:\plant-id\data\wcvp\wcvp_names.csv --out data_bundled\wcvp.sqlite`
3. `.venv-build\Scripts\python -m pytest -m "not worker and not network" -q`，失败就中止
4. `.venv-build\Scripts\pyinstaller build\FloraSort.spec --noconfirm --clean`
5. `.venv-build\Scripts\python tools\check_dist.py dist\FloraSort`，检查项：
   - 不得有任何 `config.json` 或 `secrets*.json`；
   - 不得含开发者的 key 原文（从环境变量读，或只读打开 plant-id\config.json 取值用于比对，不复制）；
   - 不得有 `torch*.dll`、`c10.dll`；
   - 必须存在 `pbi_worker\run_worker.py`、`data\wcvp.sqlite`、WebView2Loader.dll、Python.Runtime.dll、`_tkinter.pyd`；
   - 总大小 < 300 MB。
6. `dist\FloraSort\florasort-cli.exe selftest --json build\selftest.json`，退出码必须为 0
7. `Compress-Archive dist\FloraSort dist\FloraSort-1.0-win64.zip`，并生成 `SHA256SUMS.txt`

selftest 检查项：导入所有模块；`find_spec('torch') is None`；`wcvp.sqlite` 能打开且 `lookup("Ficus hirta")` 有结果；`models.json` 和 `runtime_manifest.json` 能解析；样图 jpg 和 heic 能解码；DPAPI 往返正确；在临时 PBI_HOME 起服务，带 token 请求 `/api/status` 返回 200，不带返回 401；能 import webview。

体积预估：程序本体约 100–110 MB，wcvp.sqlite 约 100 MB；zip 约 70–80 MB。没有代码签名：README 写明 SmartScreen 提示时点“更多信息 → 仍要运行”。onedir、不开 UPX、版本信息填写完整。

---

## 11. 范围

**范围（P0 = 必须完成；P1 = 尽量完成）**
- P0：
  - 窗口启动、单实例、设置与密钥（DPAPI）、首次向导；
  - 新建批次（选文件夹、预检、额度预估），增量追加，可取消、可继续；
  - Pl@ntNet 单独使用，以及 Pl@ntNet + BioCLIP 融合（名录内、全库、图库加分、学习层）；置信度和“未校准”标记；
  - 审核页（沿用旧版）+ 移动 / 撤销；
  - 名录导入（txt/csv/xlsx）和报告；
  - 图库扫描和特征计算；
  - 学习层的生成、导入、导出、使用；
  - 模型页：硬件检测、3 个模型的下载 / 切植物子集 / 设为当前 / 删除；
  - 运行时：使用已有 Python，以及托管安装（cu128/cpu）；
  - Bot.CLIP 各档、TaxonClean（测试 key、补中文名）；百度植物识别；
  - CSV 导出；
  - 打包 zip + selftest。
- P1：
  - 补跑待补的组；
  - `florasort-cli import-legacy`（迁移旧缓存、图库特征、批次）；
  - 浏览器后备模式；
  - HEIC；
  - 名录 TaxonClean 校对；
  - “名录外”标签；
  - 诊断包；
  - iNat 中文名兜底；
  - EXIF GPS 写入组表。

**以后（v0.2+）**：
- Inno Setup 安装包（按用户安装，不需要管理员）、xlsx 导出；
- HTTP Range 只下载植物列；托管预切好的 fp16 ToL；
- ONNX Runtime + DirectML 引擎（去掉 torch，支持 AMD/Intel 显卡）；
- 审核页拆组、并组；“归档到科文件夹”这一步；
- 单组“问 Bot.CLIP”按钮；专注审核模式；
- 用自己已鉴定的照片做自测并自动校准（移植 eval_folder 和 tune_weights）；
- 按 GPS 或区域从 iNaturalist / WCVP 分布区生成名录；地图视图；
- 名称自动补全（`/api/names/suggest`）；照片质量筛选（最清楚的几张发给 Pl@ntNet / Bot.CLIP）；
- 英文界面、自动更新、代码签名、资源管理器右键菜单、RAW 格式。

---

## 12. 测试计划（全部可以无界面运行）

环境：在 `D:\FloraSort` 下用 `.venv-build\Scripts\python -m pytest`。conftest 为每个测试设置 `PBI_HOME=tmp_path`。pytest 标记：`worker`（需要 `PBI_WORKER_PYTHON` 和 `PBI_TEST_MODEL_DIR`）、`network`（需要真实 key 的环境变量，会消耗少量额度）、`frozen`（需要 dist）。**测试一律先把照片复制到 tmp 再操作，绝不移动用户的真实照片。**

**开发数据准备（D，开工后 1 小时内完成）**：`tools/make_dev_pack.py`
- 从 HF 缓存 `%USERPROFILE%\.cache\huggingface\hub\models--imageomics--bioclip-2\snapshots\2957b322…\` 取 `open_clip_config.json` 和 `open_clip_model.safetensors`（都是符号链接，先 `os.path.realpath`，再用 `os.link` 硬链接，不复制）；
- 把 `D:\plant-id\data\tol_plantae.npz`（names、families、emb [D,N] fp32）转成 `tol_plants_f16.npy` + `tol_plants.json`；
- 写入 `model.json`（bioclip-2，calibrated）；
- 输出到 `.devdata\models\bioclip-2\`。

之后设置：`PBI_TEST_MODEL_DIR=D:\FloraSort\.devdata\models\bioclip-2`，`PBI_WORKER_PYTHON=D:\plant-id\.venv\Scripts\python.exe`。

| 层 | 测试 | 负责 |
|---|---|---|
| 单元 | `test_parse`（二名法、种下等级、中文名、NOT_EPITHETS）；`test_wcvp`（用一份迷你 CSV 建库 → lookup 的排序偏好和种下上溯；另测已构建的 wcvp.sqlite 能查到 `Schefflera heptaphylla` → `Heptapleurum heptaphyllum`） | B |
| 单元 | `test_checklists`：UTF-8 txt、GBK csv、xlsx、只写中文名的行、注释行、重复行、异名合并；`test_library`：用 tmp 里的文件夹树测扫描规则、exclude、unparsed_dirs | B |
| 单元 | `test_fusion_golden`：`tools/make_fusion_golden.py` 用**旧代码**（plant-id 的 fusion 和 names，靠现有缓存）对 `data\eval\{dapeng,archive}\records.json`（每份来源截取前 3 个）算出每条记录的 key_map、旧版 top-1 和置信度，存为 `tests/fixtures/fusion_golden.json`（去掉照片路径）。新 `fuse`/`confidence` 必须**逐条**一致 | C |
| 单元 | `test_fusion`（boosted_softmax / open_with_gallery 的数值；botclip 加法；calibrated 标记）、`test_grouping`、`test_layers`（往返读写、拒绝 pickle、拒绝 model_id 或 dim 不符、非有限值、linear 头预测）、`test_mover`（在 tmp 里 apply/undo、同名不覆盖、源文件必须在批次文件夹内、非法字符、模拟文件被占用时的重试、长路径）、`test_batches`（batch_id 正则、find_by_folder、remap_decisions）、`test_export` | C |
| 单元 | `test_imaging`（指纹在移动后不变、HEIC 转 JPEG、jpeg_bytes 不带 EXIF）、`test_quota` | C |
| 单元 | `test_config`（深度合并、丢弃未知键）、`test_secrets`（DPAPI 往返、环境变量优先、redact）、`test_jobs`（通道串行、取消、错误映射、ETA）、`test_cache` | A |
| 单元 | `test_client_protocol`：用 `tests/fake_worker.py`（只依赖 numpy，实现完整协议）测 hello / embed（含进度）/ rank_tol / 错误码 / 超时 kill / 崩溃后重启一次 / stdin 关闭后退出；`test_download`：在本地 `http.server` 线程上测 Range 续传、换镜像、sha 不符、磁盘不足；`test_tol_subset`（合成小型 npy + json）；`test_hardware_recommend` | D |
| 单元 + 集成 | `test_baidu`：客户端（元数据、token、错误码、脱敏、不重复付费）、中文名转学名、置信度规则、整批识别的各种状态、批次记录、接口 | C |
| 集成 | `test_server_security`：在线程里 `florasort-cli serve`；无 cookie 时 401；Host 头错误时 403；POST 不带 X-PBI 时 403；`/auth` 设置 cookie；路径穿越（`/b/../`、thumbs 名字非法、photo 的 g/i 越界）都返回 404 | A |
| 集成 | `test_pipeline_fake`：`build_context(home=tmp, mode="headless", plantnet=FakePlantNet, botai=FakeBotAI, engine=FakeEngine)`。用 Pillow 生成 12 张带 EXIF DateTimeOriginal 的 JPEG 放进 tmp 文件夹 → `BatchRunner.start` → 校验 results.json 的 schema；再加 3 张，重跑后只追加新组；中途取消后 `incomplete=true`，继续后完成；FakePlantNet 抛 QUOTA 后对应组标 pending，retry 后变为 done；botclip uncertain 档只查中、低置信组 | C |
| 集成 | `test_api_flow`：经 HTTP 走一遍：上传名录 → 设置图库（tmp 里 2 个物种文件夹）→ 扫描 → 新建批次（假 engine）→ 轮询任务 → GET results → POST apply（文件移进物种子文件夹）→ undo（文件移回）→ 导出 CSV | A+C |
| worker | `test_worker_real`：hello 返回 `cuda=true`；load 开发模型包；embed 16 张图库照片（从 `archive_emb.npz` 的 paths 里挑本地存在且不是云端占位的，先复制到 tmp），与 npz 中保存的向量比较，**余弦 ≥ 0.999**；`rank_tol` 的 top-1 与用 numpy 在 `tol_plantae.npz` 上直接计算的结果一致；`text_embed("Ficus hirta")` 与 ToL 中对应行的余弦 > 0.9；OOM 降 batch 用打补丁的方式模拟 | D |
| worker | `test_e2e_bioclip`：`florasort-cli serve` + 真 worker；在 tmp 里放 20 张照片（从 `data\eval\dapeng\records.json` 里的照片复制）建批次，关闭 Pl@ntNet → 有组、有候选；BioCLIP·全库 top-1 准确率与旧 eval 记录大致相当（≥ 旧值 − 10 个百分点） | D+C |
| network | Pl@ntNet `test_key`（不消耗额度）；对 1 张照片 identify 一次（消耗 1 次）；TaxonClean 查 `["Ficus hirta"]`；对 hf-mirror 上 models.json 每个文件发 HEAD，大小一致；`download()` 下载 `open_clip_config.json` 并做 sha 校验；runtime_manifest 的各镜像 HEAD 能通 | C, D |
| frozen | `build.ps1` 全流程；`florasort-cli.exe selftest`；用 `florasort-cli.exe serve --home <tmp>` 重跑 `test_api_flow`（这里用 FakeEngine 不可行，所以关闭 BioCLIP、只开 Pl@ntNet 的 network 测试，或只测不需要识别的接口）；`check_dist` | A |
| 手动（GUI，不在自动化范围内） | 窗口打开和向导；原生文件夹对话框；审核页快捷键；有任务时关窗口会弹确认；`FloraSort.exe --browser` 后备模式；第二次双击只把已有窗口提到前台；中文用户名、OneDrive 中文长路径 | E+A |

验收：P0 的单元和集成测试全部通过；worker 一致性测试通过；`florasort-cli.exe selftest` 退出码为 0；在本机用旧 plant-id 的 venv 当 worker，对 `2021-8-30` 文件夹的**副本**跑完一个批次，在窗口里完成审核和移动。

---

## 13. 实施顺序

1. **开工阶段（约 1 小时，可以并行）**
   - A：仓库骨架；`errors / fsutil / jobs / paths / config` 的可用实现；`AppContext` 的空壳；`server/app.py` 的 `register` 机制和 `security`；`florasort-cli serve`。
   - B：`make_wcvp_db.py` 生成 wcvp.sqlite。
   - D：`update_model_manifest.py` 和 `make_dev_pack.py`；先写出 `fake_worker.py` 协议桩给 C 用。
   - C：`fakes.py` 里的 FakePlantNet、FakeBotAI、FakeEngine。
   - E：先拿真实的旧 `results.json` 改审核页，再用静态假数据搭其余页面。
2. **模块阶段**：各自实现 §5 的接口和对应测试。
3. **集成阶段**：
   - C 把 pipeline 接到真 engine 上；
   - E 把页面接到真 API 上；
   - A 完成 window/browser 外壳、selftest、build；
   - D 完成运行时安装和模型下载的真机测试（cpu 版必测，cu128 视网络情况）。
4. **收尾**：frozen 测试、`legacy import`（P1）、README / THIRD_PARTY_NOTICES。

---

## 14. 风险与对策

1. **新 worker 与旧盲测数值不一致**：预处理严格复刻 pybioclip 的 `tol_resize`；用 worker 一致性测试（余弦 ≥ 0.999）和 fusion golden 测试把关。bioclip-1、Bot.CLIP 参与的组合一律标“未校准”（bioclip-2.5 有自己的校准）。
2. **torch 下载大、镜像不稳**：自写下载器（续传、多镜像、sha 校验）；可以改装 CPU 版（114 MB）；提供“使用已有 Python”；装完清理缓存。今天 `pypi.tuna` 返回 403，所以 PyPI 默认用阿里云。
3. **HF 文件名或 revision 变化、hf-mirror 不可用**：注册表固定 revision 和 sha；端点可以在设置里改，并回退到官方；bioclip-2.5 的文件名和 open_clip 3.3.0 能否加载它，在开工阶段由 D 验证，不行就标“暂不可用”。
4. **移动照片丢数据**：确认鉴定只移动照片；只有用户在审核页点“删除”并确认，照片才离开文件夹，而且是进回收站（没有回收站就进 `_已删除` 子文件夹；回收站放不下时 Windows 会先问）；撤销时原位置已有同名文件的不移回，保留记录；照片文件夹打不开、或物种文件夹里找不到这组照片时不撤销；审核记录写不进去时把照片放回原处；同名不覆盖；全部记入 moves.csv；可以逐组撤销；源文件必须在批次文件夹内；文件被占用时退避重试；测试只在 tmp 里进行。
5. **泄露 key**：spec 只打包明确列出的目录；check_dist 扫描 key 原文；运行时用 DPAPI 保存；日志统一脱敏；正式发布前建议轮换 plant-id 里的两把 key。
6. **缺 WebView2、杀软误报**：自动切到浏览器模式；onedir、不开 UPX、填写版本信息；README 写明处理方法。
7. **第三方条款**：每个用户用自己的 Pl@ntNet key，界面注明“Powered by Pl@ntNet”；BotAI 标为实验性，只在本地缓存，不再分发；内置的 WCVP 按 CC BY 署名（B 依据 README_WCVP.xlsx 写引用）；模型和 ToL 数据不随包分发，从官方源下载。
8. **没有 BioCLIP 时分组变差**：颜色直方图分不清相邻的两种植物，多拆和混错都约为 BioCLIP 的 3 倍；误分的照片移出后重新识别或归入别的组。
9. **范围膨胀**：以 §11 的 P0 为准，超出部分一律放进“以后”。
