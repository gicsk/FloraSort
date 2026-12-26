# Third-party notices / 第三方说明

FloraSort itself is licensed under the GNU General Public License v3.0 or later
(GPL-3.0-or-later; see LICENSE). It talks to, downloads or bundles the following
third-party services, data and software. Each user supplies their own API keys; no keys, model
weights or third-party images are distributed with FloraSort unless listed as **bundled**.

## Online services (used with the user's own account / key)

| Service | Use | Terms |
|---|---|---|
| **Pl@ntNet API** (my-api.plantnet.org) | Species identification from photos. Results shown with "Powered by Pl@ntNet". | https://my.plantnet.org/terms_of_use — free plan: 500 identifications/day; commercial use needs a paid plan. |
| **Baidu AI Cloud, plant recognition** (aip.baidubce.com) — optional, used only once the user's own API Key and Secret Key are set | Species candidates (Chinese names) from 2 photos per group (1–5, a setting), re-encoded without metadata | https://cloud.baidu.com/doc/IMAGERECOGNITION/s/Mk3bcxe9i and the user's agreement with Baidu AI Cloud. Answers are cached only on the user's computer and are not redistributed. |
| **Wikidata Query Service** (query.wikidata.org) | Scientific names for the Chinese plant names Baidu returns; only plant names are sent, answers are cached | Data: CC0 1.0 (https://www.wikidata.org/wiki/Wikidata:Licensing) |
| **BotAI** (Plant Science Data Center, ai.plantplus.cn) — experimental, used only once a BotAI key is set (then by default as a stand-in when neither Pl@ntNet nor Baidu answered) | Bot.CLIP-100K identification (100 calls/day) and Bot.TaxonClean name matching | Per the BotAI console terms. Answers are cached only on the user's computer and are not redistributed. |
| **GBIF API** (api.gbif.org) | Name matching fallback (species/match) | https://www.gbif.org/terms |
| **iNaturalist API** (api.inaturalist.org) | Chinese common names (zh-CN) and optional nearby checklists; rate-limited to about 1 request/second | https://www.inaturalist.org/pages/api+recommended+practices |
| **Hugging Face** (huggingface.co / hf-mirror.com) | Downloading the optional BioCLIP model files | Model and dataset licenses below |

## Data

- **World Checklist of Vascular Plants (WCVP), version 16 — bundled** (`data/wcvp.sqlite`, a subset of
  the name table converted to SQLite). License: CC BY 3.0 (http://creativecommons.org/licenses/by/3.0).
  Citation: Govaerts R (ed.). 2026. WCVP: World Checklist of Vascular Plants. Facilitated by the Royal
  Botanic Gardens, Kew. https://doi.org/10.34885/egs6-cp24 [accessed 04 Jun 2026].
- **Chinese family names** (`resources/family_zh.json`) — compiled from iNaturalist zh-CN taxon names
  and common Chinese usage.
- **TreeOfLife-10M / TreeOfLife-200M species text embeddings** (imageomics, Hugging Face) — downloaded
  on demand when a BioCLIP model is installed; only the plant rows are kept locally.

## Models (optional, downloaded on demand, never bundled)

| Model | License | Citation |
|---|---|---|
| BioCLIP (imageomics/bioclip, 2024, ViT-B/16) | MIT | Stevens S. et al. BioCLIP: A Vision Foundation Model for the Tree of Life. CVPR 2024. doi:10.57967/hf/1511 |
| BioCLIP 2 (imageomics/bioclip-2, 2025, ViT-L/14) | MIT | Gu J. et al. BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning. NeurIPS 2025. doi:10.57967/hf/5765 |
| BioCLIP 2.5 Huge (imageomics/bioclip-2.5-vith14, 2026, ViT-H/14) | MIT | Gu J. et al. BioCLIP 2.5 Huge. Hugging Face, 2026. doi:10.57967/hf/10131 |

## Software

Bundled in the Windows build:

| Package | License |
|---|---|
| Python 3.12 runtime | PSF License |
| Bottle | MIT |
| pywebview | BSD-3-Clause |
| pythonnet, clr-loader | MIT |
| NumPy (with OpenBLAS) | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| pillow-heif (bundles libheif / libde265) | BSD-3-Clause; libheif and libde265 are LGPL-3.0, dynamically linked |
| openpyxl | MIT |
| requests, urllib3, certifi, idna, charset-normalizer | Apache-2.0 / MIT / MPL-2.0 / BSD / MIT |
| Microsoft Edge WebView2 loader | Microsoft WebView2 SDK license |
| PyInstaller bootloader | GPL-2.0 with the bootloader exception (allows distributing the built program under any license) |

**Additional permission under GNU GPL version 3 section 7:** as a special exception, the copyright
holders of FloraSort give permission to link and distribute FloraSort with the Microsoft Edge
WebView2 SDK / `WebView2Loader.dll` (and its Windows system runtime), provided that all other
conditions of the GNU GPL v3 are met.

Installed on demand into the separate BioCLIP runtime (not bundled): uv (MIT / Apache-2.0),
python-build-standalone (PSF and component licenses), PyTorch and torchvision (BSD-3-Clause),
open_clip (MIT), and their dependencies.
