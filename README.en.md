<p align="center">
  <img src="src/florasort/resources/icon.png" width="76" alt="FloraSort icon">
</p>

<h1 align="center">FloraSort</h1>

<p align="center">
  <b>A Windows desktop tool for batch plant identification of field photos</b><br>
  Auto-group same-plant shots · Multi-source candidate species · Confirm &amp; file into <code>&lt;accepted name&gt; &lt;Chinese name&gt;</code> folders
</p>

<p align="center">
  <a href="https://github.com/giczh/FloraSort/releases/latest"><img src="https://img.shields.io/github/v/release/giczh/FloraSort?label=Release&color=2f7d4b" alt="Latest Release"></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011%20(x64)-0078D6" alt="Windows 10/11 x64">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue" alt="License: GPL v3"></a>
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b>
</p>

> Identification results are candidates only—please confirm manually. Every file move can be undone, and deleted photos go to the Recycle Bin. *(Note: the UI is currently in Chinese.)*

![Review workspace: grouped photos, multi-source evidence, reference thumbnails, and one-click archiving](docs/images/审核页.png)

## Quick Start

1. Download `FloraSort-1.0-win64.zip` from [Releases](https://github.com/giczh/FloraSort/releases/latest) and extract it anywhere (no administrator rights required).
2. Run `FloraSort.exe` (WebView2 desktop window; `--browser` falls back to your default browser).
3. If Windows SmartScreen warns about an unsigned executable, click **More info → Run anyway**.
4. CLI usage: `florasort-cli.exe --help`.

## Highlights & Identification Sources

- **Smart grouping & group-only mode:** Groups photos of the same individual plant using visual similarity, timestamps, and shot order. A group-only mode lets you organize photos and type species names manually without any API keys.
- **Multi-source identification** *(photos are resized and stripped of GPS/EXIF metadata before upload; each user provides their own API keys)*:
  - **Pl@ntNet** (default): register a free key (500 calls/day) at [my.plantnet.org](https://my.plantnet.org/); supports China (`k-china`) and global (`all`) floras.
  - **Local BioCLIP** (optional, offline & free): BioCLIP 2024 / 2 / 2.5 running in a separate Python process via managed `uv` install or your own `torch` Python.
  - **Baidu Plant Recognition** (optional): [product overview](https://ai.baidu.com/tech/imagerecognition/plant) and [Baidu AI Cloud console](https://console.bce.baidu.com/ai-engine/imagerecognition/overview/index) (requires real-name verification; create an app with Plant Recognition enabled to get API Key + Secret Key).
  - **BotAI** (experimental, optional): register at [ai.plantplus.cn](https://ai.plantplus.cn/) for `Bot.CLIP-100K` (100/day, fallback by default) and `Bot.TaxonClean`.
  - **Multimodal LLM review** (experimental, off by default): supports local CLI tools ([Antigravity CLI](https://antigravity.google/), [Codex CLI](https://github.com/openai/codex), [Claude Code](https://code.claude.com/docs)) or cloud/local APIs ([Gemini](https://aistudio.google.com/), [OpenAI](https://platform.openai.com/api-keys), [Claude](https://platform.claude.com/), [OpenRouter](https://openrouter.ai/keys), [Alibaba Bailian / Qwen](https://bailian.console.aliyun.com/), [Kimi](https://platform.kimi.com/), [Zhipu GLM](https://bigmodel.cn/), [DeepSeek](https://platform.deepseek.com/), and custom OpenAI-compatible endpoints such as local Ollama / LM Studio).

![Batch setup and source options](docs/images/添加批次页.png)

- **Checklists, reference library & learned layers:** Import `txt/csv/xlsx` regional checklists (or generate one from iNaturalist via GPS/coordinates), boost look-alikes against your own identified reference library, and export/share lightweight learned layers (`.pbilayer.npz`).
- **Taxonomy & reversible filing:** Bundled **WCVP** (Kew) for accepted names and APG IV families, with GBIF / iNaturalist / Wikidata fallback. Confirmed groups move photos (plus matching RAWs) into `<accepted name> <Chinese name>` subfolders, with per-group undo.

![Before and after filing: organized species subfolders alongside unarchived raw photos](docs/images/归档前后对比图.png)

- **Calibrated confidence:** High / medium / low confidence is calibrated on the author's blind tests separately for `Pl@ntNet + BioCLIP 2` and `Pl@ntNet + BioCLIP 2.5` (`high` ≈ 87–90% correct). Groups using BioCLIP 2024, Bot.CLIP, or a learned layer are marked uncalibrated. With its own calibration, BioCLIP 2.5 is 4–8 points more accurate than BioCLIP 2 after fusion and is recommended on GPUs with 8 GB+ VRAM.

## Build from Source

See [README.md](README.md) and `build/build.ps1`. The names database `data_bundled/wcvp.sqlite` (~140 MB) is not tracked in git: copy `_internal/data/wcvp.sqlite` from the release zip, or build it from Kew's `wcvp.zip` with `tools/make_wcvp_db.py`.

## Design & License

- Design specification: [docs/SPEC.md](docs/SPEC.md)
- License: [GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE)
- Third-party terms, citations, and Microsoft Edge WebView2 SDK additional permission: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
