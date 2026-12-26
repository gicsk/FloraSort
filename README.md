<p align="center">
  <img src="src/florasort/resources/icon.png" width="76" alt="FloraSort 图标">
</p>

<h1 align="center">FloraSort</h1>

<p align="center">
  <b>面向野外调查与植物摄影整理的 Windows 桌面批量鉴定工具</b><br>
  自动将同株照片归组 · 多源识别给出候选物种 · 人工确认后按「学名 中文名」分文件夹归档
</p>

<p align="center">
  <a href="https://github.com/giczh/FloraSort/releases/latest"><img src="https://img.shields.io/github/v/release/giczh/FloraSort?label=Release&color=2f7d4b" alt="Latest Release"></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011%20(x64)-0078D6" alt="Windows 10/11 x64">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue" alt="License: GPL v3"></a>
</p>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a>
</p>

> 识别结果只是候选，最终请人工确认。所有文件移动均可撤销，删除的照片进入回收站可还原。

![审核界面：同株照片分组、多来源证据融合、参考图对照与一键归档](docs/images/审核页.png)

## 下载与运行

1. 前往 [Releases](https://github.com/giczh/FloraSort/releases/latest) 下载 `FloraSort-1.0-win64.zip`，解压到任意文件夹（不需要管理员权限）。
2. 双击 `FloraSort.exe` 启动。首次运行会进入四步向导：填写 Pl@ntNet API key、选择是否安装本地 BioCLIP、设置参考图库、导入名录——**每一步都可以跳过**（如果只需手动分组归档，选择“仅分组”模式，无需任何 key）。
3. 程序未做商业代码签名，首次运行如遇 Windows SmartScreen 拦截，点击 **“更多信息 → 仍要运行”**。
4. 界面依赖 Microsoft Edge WebView2（Windows 11 默认自带）；若系统未安装会自动改用默认浏览器打开，也可手动执行 `FloraSort.exe --browser`。

<details>
<summary>数据目录、便携模式与升级说明</summary>

- **默认数据目录**：设置、缓存、批次与模型默认保存在 `%LOCALAPPDATA%\FloraSort`（曾用过测试版 PlantBatchID 的电脑会自动沿用 `%LOCALAPPDATA%\PlantBatchID`，无需迁移或重新配置）。
- **便携模式**：在 `FloraSort.exe` 旁边放一个空的 `portable.txt`，数据改为保存在旁边的 `data` 文件夹。升级时把新版 `FloraSort` 目录里的全部文件覆盖进原文件夹即可；不要移动 `data` 或给文件夹改名，否则已装好的 BioCLIP 运行环境需要重装。
- **自定义磁盘与密钥安全**：模型和运行环境可在“设置”页改到其他磁盘。所有 API key 均通过 Windows DPAPI 加密保存在本机，仅当前 Windows 账号可解密。

</details>

## 主要功能

### 1. 自动分组与识别流程

- **同株自动分组**：综合画面相似度、拍摄间隔和中间穿插拍摄株数把同一株照片归成一组（中途插拍其他植物、换角度也能归回；松紧可调，默认每组最多 30 张）。支持先保存批次稍后识别、随时取消与断点续跑、追加新照片成新组，识别过程中也可随时点击 **“边识别边审核”**。
- **仅分组模式（无需 key）**：适合能自行鉴定、只需快速归入物种文件夹的场景——不调用在线服务、不消耗额度。自动分组后在审核页输入中文名或学名回车即切下一组（已装 BioCLIP 时用其分组，否则按颜色与拍摄时间分组），后续也可随时改选“分组并识别”补跑。

![批次识别进度：分阶段实时展示分组、多源识别与中文名补全进度，支持边识别边审核](docs/images/批次识别页.png)

### 2. 审核确认与安全归档

- **为野外审核打磨的交互**：展示各来源证据、Pl@ntNet 与个人图库参考图，支持大图缩放（滚轮、触摸板、触摸屏）、键盘快捷键、只定到属（如 `Ficus sp.` 自动归入 `Ficus sp. 榕属`）、名称自动补全（输入中文名或学名任一个即可，依次查询名录、图库、iNaturalist 与 Wikidata，仅发送植物名）以及本批次已用种快捷选择。
- **文件安全可逆**：确认后立即移入 `学名 中文名` 子文件夹，同名 RAW（同目录或 `RAW` 子文件夹内）同步移动，支持逐组撤销；混入照片可移出改归或重识，同株拆散可合并；废片删除进入 Windows 回收站（U 盘、网络盘等无回收站位置则移入旁边的 `_已删除` 文件夹），还原后自动回组；关闭重启后自动回到上次浏览位置。

![归档效果：左侧为已按「学名 中文名」整理的物种文件夹，右侧为尚未归档的原始照片](docs/images/归档前后对比图.png)

### 3. 提准工具、学名规范与导出

- **区域名录**：导入 `txt / csv / xlsx` 名录（学名，可带中文名），BioCLIP 会在名录范围内重新排序并标出名录外候选；没有现成名录时，支持按坐标或照片 GPS 从 iNaturalist 观察记录自动生成。
- **参考图库**：指定已鉴定好的照片目录（文件名或文件夹名含学名即可，如 `Cymbidium ensifolium 建兰`；异名自动转为现行名，只写中文名也能反查）。与历史照片高度相似的物种自动加分，审核页展示最像的一张对照。
- **学习层（`.pbilayer.npz`）**：基于参考图库生成轻量分类层，可导出分享给同事或导入他人成果，适合重复调查同一地点。
- **学名与导出**：内置 Kew **WCVP**（世界维管植物名录）统一现行名与 APG IV 科；中文名优先取自名录与图库文件夹名，其次按 Pl@ntNet、百度、BotAI TaxonClean、iNaturalist、Wikidata 补全（在线来源繁体名默认转简体，可在设置关闭）。支持导出组表（`鉴定组表_时间.csv`）、物种名录（`物种名录_时间.csv`）及可跨电脑接续审核的批次记录（`批次记录_时间.zip`）。

## 识别来源与 API 注册配置

所有在线识别来源均使用用户自己的账号与 API key，**照片上传前会自动缩小并剥离 GPS 等全部 EXIF 信息**。新建批次时可自由组合来源并预览预计消耗额度：

![新建批次预检与来源配置：预览照片数与预计组数，自由组合在线与本地识别来源](docs/images/添加批次页.png)

| 识别来源 | 是否必需 | 额度 / 费用 | 注册与获取入口 |
|---|---|---|---|
| **Pl@ntNet** | 推荐默认 | 免费 500 次/天（每组 1 次） | [my.plantnet.org](https://my.plantnet.org/) |
| **BioCLIP（本地）** | 可选 | 完全离线免费，不限次数 | 软件内「本地模型」页一键下载 |
| **百度植物识别** | 可选 | 个人一次性送 10,000 次，超出约 0.003 元/次 | [产品介绍](https://ai.baidu.com/tech/imagerecognition/plant) · [控制台](https://console.bce.baidu.com/ai-engine/imagerecognition/overview/index) |
| **BotAI（实验性）** | 可选 | Bot.CLIP 每天 100 次（默认仅作替补） | [ai.plantplus.cn](https://ai.plantplus.cn/) |
| **LLM 复核（实验性）** | 可选（默认关） | 用已有 CLI 订阅配额，或按 API 用量计费 / 本地免费 | 见下方折叠列表 |

### 各平台注册与填写步骤

- **Pl@ntNet（默认在线来源）**：
  1. 打开 [my.plantnet.org](https://my.plantnet.org/) 用邮箱免费注册并登录；
  2. 在账户页面复制 **Your API key**；
  3. 粘贴到首次向导或软件 **「设置 → API key → Pl@ntNet」**，点击 **“测试并保存”**（测试不耗额度）。每天 500 次额度于北京时间 08:00 重置（科研/教育用途可在官网申请更高额度）。新建批次时，野外调查建议选中国范围（`k-china`），园林/外来栽培植物选全球（`all`）。
- **百度植物识别（可选，对中文野外照片提升明显）**：
  1. 查看[百度植物识别介绍页](https://ai.baidu.com/tech/imagerecognition/plant)，注册百度智能云账号并完成**实名认证**；
  2. 进入[百度智能云图像识别控制台](https://console.bce.baidu.com/ai-engine/imagerecognition/overview/index)（免费次数自动发放），创建应用时勾选 **“植物识别”**；
  3. 复制应用详情中的 **API Key** 和 **Secret Key**，粘贴到软件 **「设置 → API key → 百度植物识别」** 并保存。
  4. 个人账号目前一次性赠送 10,000 次（非每日重置，失败请求也计次），用完后可自行开通按量付费（具体资费以百度智能云为准）。默认每组发送 2 张（可在设置调整 1–5 张），既可参与每组融合，也可在 Pl@ntNet 额度用完时自动顶上；百度仅返回中文名，学名由程序自动补全。
- **BotAI（实验性，植物科学数据中心）**：
  1. 访问 [BotAI（植物+ 平台，ai.plantplus.cn）](https://ai.plantplus.cn/) 注册登录并申请 API key；
  2. 填入软件 **「设置 → API key → BotAI」**。
  3. 提供 **Bot.CLIP-100K** 图像识别（每天 100 次）和 **Bot.TaxonClean** 名称校对。填好 key 后 Bot.CLIP 默认作为**替补**（仅查 Pl@ntNet 与百度均无结果的中、低置信组，可在设置改为其他档位或关闭）；其参与的组标“未校准”。

<details>
<summary>展开查看 LLM 复核（实验性）支持的命令行工具、云端 API 与本地模型入口</summary>

在软件 **「设置 → LLM 复核」** 配置后，可点 **“保存并测试”**（不计费）确认连通性，再点 **“试看一张图”** 验证多模态识别能力。LLM 仅对每组最多 3 张去 EXIF 照片与前 5 个候选做二次判断：低置信组调整排序，中、高置信组只提示异议。

- **命令行工具（直接使用已有订阅配额，不另按次计费）**：
  - [Antigravity CLI](https://antigravity.google/)（Google）
  - [Codex CLI](https://github.com/openai/codex)（ChatGPT，先在终端运行 `codex login` 登录）
  - [Claude Code](https://code.claude.com/docs)（Claude，先在终端运行 `claude` 登录）
- **云端 API（按用量计费，需选支持看图的多模态模型）**：
  - [Google AI Studio (Gemini)](https://aistudio.google.com/) · [OpenAI](https://platform.openai.com/api-keys) · [Anthropic Claude](https://platform.claude.com/) · [OpenRouter（聚合多家）](https://openrouter.ai/keys)
  - 国内直连：[阿里云百炼（通义千问）](https://bailian.console.aliyun.com/) · [月之暗面 Kimi](https://platform.kimi.com/) · [智谱 GLM](https://bigmodel.cn/) · [DeepSeek](https://platform.deepseek.com/)（注：DeepSeek 目前仅 `deepseek-flash` 支持看图且认植物偏弱，盲测不推荐）
- **自定义 OpenAI 兼容接口 / 本地大模型**：支持各类兼容中转站，或本机运行的 **Ollama**（`http://127.0.0.1:11434/v1`）、**LM Studio**（`http://127.0.0.1:1234/v1`），本机服务可留空 key。

</details>

## BioCLIP 本地模型怎么选

| 版本 | 下载体积 | 适用配置 |
|---|---|---|
| BioCLIP（2024，ViT-B/16） | 约 1.4 GB | 无独立显卡的普通电脑；准确率明显较低，未校准 |
| BioCLIP 2（2025，ViT-L/14） | 约 4.2 GB | NVIDIA 显卡 4–8 GB 显存推荐（4–6 GB 用 fp16）；CPU 可运行但较慢 |
| **BioCLIP 2.5（2026，ViT-H/14）** | 约 6.8 GB | **8 GB 显存、16 GB 内存以上推荐**；6 GB 显存亦可运行，不建议 CPU |

“本地模型”页会自动检测显卡、内存和磁盘并给出推荐。BioCLIP 运行在独立的 Python 环境（装有 `torch` 和 `open_clip_torch`；GPU 版 torch 自带 CUDA，只需显卡驱动，无需另装 CUDA Toolkit）：

- 程序会自动搜索本机已有的 Python（conda、python.org 安装、用户目录下的虚拟环境），点 **“使用这个”** 即可复用；
- 未找到时可一键自动安装（GPU 版约 3 GB、CPU 版约 0.3 GB，经 `uv` 下载至数据目录）；
- 模型默认经 `hf-mirror.com` 下载，固定版本并校验 SHA-256，支持断点续传；已有的 Hugging Face 缓存自动复用，拷自他机的模型可点 **“在文件夹中查找已有模型”**（同盘用硬链接，不额外占空间、不改动原文件）。

<details>
<summary>展开查看置信度校准说明与盲测对比数据</summary>

- **置信度校准**：“高 / 中 / 低”按盲测校准。在作者测试集上，“高”置信正确率约 87–90%，约半数照片组可达“高”。`Pl@ntNet + BioCLIP 2` 与 `Pl@ntNet + BioCLIP 2.5` 分别独立校准；加入百度后“高”置信正确率仍约 89%。用到 BioCLIP（2024）、Bot.CLIP 或学习层的组会标注“未校准”，置信度仅作参考。
- **加入百度植物识别（455 组盲测）**：首选正确率从 73% 提升至 76%；未装 BioCLIP 时从 45% 提升至 62%。
- **使用学习层（368 组盲测）**：图库已有物种的首选正确率从 80% 提升至 85%，图库未涵盖物种从 75% 略降至 73%（偶有向相近种偏移）；学习层单独选出的首选最高记为“中”并标“未校准”。

**BioCLIP 2 与 BioCLIP 2.5 盲测对比**（软件实际输出，即 Pl@ntNet + BioCLIP 融合后的首选正确率）：

| 测试集 | BioCLIP 2 | BioCLIP 2.5 |
|---|---|---|
| 野外盲测 87 组（名录只覆盖约六成答案） | 65.5% | 73.6% |
| 归档留出 368 组（名录完整） | 69.8% | 73.4% |
| 同上，名录仅保留 65% 的种 | 58.7% | 64.9% |
| “高”置信占比 / 正确率 | 55% / 88.6% | 52% / 87.9% |

单看 BioCLIP 本身差距更大（归档 963 种限定名录：70% → 79%）。代价是下载与磁盘占用约翻倍，推理速度慢约两成（RTX 4060 笔记本含读图约 15 张/秒，BioCLIP 2 约 19 张/秒）。

</details>

## 命令行（CLI）

`florasort-cli.exe` 提供同等能力，适合批处理：

```powershell
florasort-cli.exe identify "D:\照片\2021-8-30" --checklist <名录ID> --project k-china
florasort-cli.exe identify "D:\照片\2021-8-30" --retry plantnet     # 补跑因断网、额度用完而待补的组（沿用原选项）
florasort-cli.exe identify "D:\照片\2021-8-30" --baidu on           # 启用百度植物识别（先在设置页填好两个 key）
florasort-cli.exe apply <批次ID>                                    # 按审核结果移动（默认仅预览计划）
florasort-cli.exe selftest                                         # 运行自检
florasort-cli.exe import-legacy C:\...\plant-id                    # 迁移旧 plant-id 的缓存与批次
```

## 从源码运行与打包

```powershell
uv venv --python 3.12 .venv-build
uv pip install --python .venv-build\Scripts\python.exe -r requirements-build.txt
.venv-build\Scripts\python.exe -m pytest -m "not worker and not network and not frozen"
.venv-build\Scripts\python.exe src\florasort                                  # 启动桌面窗口
powershell -ExecutionPolicy Bypass -File build\build.ps1                       # 打包生成 dist\*.zip
```

学名库 `data_bundled\wcvp.sqlite`（约 140 MB，超过 GitHub 单文件上限）未放入仓库。最快捷的方式是从发布的压缩包里复制 `FloraSort\_internal\data\wcvp.sqlite`；也可下载 Kew 的 [wcvp.zip](https://sftp.kew.org/pub/data-repositories/WCVP/wcvp.zip) 自行构建：

```powershell
.venv-build\Scripts\python.exe tools\make_wcvp_db.py --csv wcvp.zip
```

主程序不依赖 `torch`，BioCLIP 在独立子进程（`src/pbi_worker`）中运行。设计规格见 [docs/SPEC.md](docs/SPEC.md)。测试按三类标记划分：`worker`（需设置 `PBI_WORKER_PYTHON` 与 `PBI_TEST_MODEL_DIR`）、`network`（需真实 key）、`frozen`（需打包产物）。

## 许可与致谢

本项目采用 [GNU GPL v3（GPL-3.0-or-later）](LICENSE) 开源许可。第三方识别服务、模型、名录数据及 Microsoft Edge WebView2 SDK 附加许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；识别结果来自 Pl@ntNet 时界面注明 “Powered by Pl@ntNet”。
