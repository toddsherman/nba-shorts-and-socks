# 81 Years of NBA Shorts vs. Socks

**3D pose-invariant computer-vision measurements of NBA shorts outseam and sock height across every season from 1946–47 through 2026–27** — built entirely with open local AI models on Apple Silicon, orchestrated by **Gemini Neon**.

- **Interactive Explorer**: [todd.sh/shortsandsocks](https://www.todd.sh/shortsandsocks)
- **Full Technical Writeup**: [`WRITEUP.md`](WRITEUP.md)

---

## Key Findings

| Metric | Result | Details |
| :--- | :--- | :--- |
| **Coverage** | **81 / 81 NBA Seasons** | Census of all **5,480** players & **26,252** player-seasons (`100%` official heights); **3,698** verified shorts (`13.1%` of NBA history, `1,534` unique players) & **2,428** strictly-clean socks (`1,198` unique players) |
| **Shorts Trajectory** | **`10.74"` → `18.52"` → `16.59"`** | All-time low (`1974–75`) → baggy peak (`2004–05`, **`+7.78"`**) → modern pullback (`2026–27`, **`-1.93"`**) |
| **Sock Height Trajectory** | **`10.79"` → `3.89"` → `5.28"`** | Tube-sock peak (`1978–79`, **71.7%** striped in 1970s) → ankle trough (`1998–99`, **`-6.90"`**) → modern rebound (`2026–27`, **`+1.39"`**); full-length compression tights climb to **48.5%** in the 2020s |
| **Inverse Mirror (`1965–2026`)** | **`r = -0.93`** (`R² = 87.3%`) | Smoothed (`-0.934`); raw season means **`r = -0.90`** (`-0.902`); survives 5-yr differencing (`r = -0.51, p < .0001`) and post-2005 modern reversal (`r = -0.70` smoothed / `-0.57` raw) |
| **Conservation of Leg Fabric** | **`21.7"` ± `1.12"`** | `Shorts + Socks` held steady for 60 straight years (`1965–2026`) as a generational silhouette wave (`r = -0.93`), **not** individual players trading off bare skin within a season (`r = -0.03` across `2,424` paired photos) |
| **3D Pose Precision** | **`97.6%` / `100.0%` 3D lock** | Shorts: `1.62"` mean (`1.33"` median) within-player multi-pose SD (`200` groups). Socks: `0.19"` cross-pose spread across all 4 body poses, `0.91"` median SD on rigid tibia-ratio (`1.77"` mean / `1.17"` median blended across `116` groups) |

---

## Local AI Model Stack

Orchestrated end-to-end by **Gemini Neon** (pipeline design, upstream `rtmlib` `SimCC-Z` `144` vs. `192` bug discovery & rigid-body validation, visual QA, web app, and video production) running specialized open models locally on Apple Silicon:

| Role | Lab / Makers | Model | Runtime |
| :--- | :--- | :--- | :--- |
| **Orchestrator** | **Google DeepMind** | **Gemini Neon** | Agentic engineering & orchestration |
| **Stage 0 Zero-Shot Pre-Filter** | **Google** | `SigLIP 2` (`siglip2-so400m-patch14-384`) | PyTorch MPS (~82 img/s) |
| **Lower-Limb Gate & 3D Half** | **Apple** | `Vision 3D` (`VNDetectHumanBodyPose3DRequest`) + `MLX` | Swift `bin/pose3d` (16-worker ANE) + MLX runtime |
| **Uniform & Tights Audit** | **Alibaba (Qwen Team)** | `Qwen 4 (35B)` (`Qwen4-35B-A3B-8bit`) | Batched `mlx_vlm` (`bs=16`) |
| **Pixel Segmentation** | **Meta AI** | `SAM 3.1` (`SAM3.1-Multiplex-BF16-MLX`) | Vision-feature-reusing `SAM3Fast` on MLX |
| **Metric 3D Whole-Body Pose** | **OpenMMLab** | `RTMW3D-X` (`rtmw3d-x_8xb64_cocktail14-384x288`) | ONNX Runtime CPU (with `SimCC-Z` center `144` fix) |
| **High-Precision 2D Consensus** | **U. of Sydney / JD Explore** | `ViTPose+ Huge` | PyTorch MPS (`60% ViTPose+` + `40% RTMW3D-X`) |
| **Local Voice Cloning & ASR QA** | **Alibaba** & **NVIDIA** | `Qwen3-TTS-12Hz-1.7B-Base` + `parakeet-tdt-0.6b-v3` | `mlx_audio` on MLX *(+ `Kokoro-82M-mlx` for long cut)* |

---

## Repository Structure

```text
.
├── README.md                  # Project overview & quickstart
├── WRITEUP.md                 # Full technical writeup (methods, SimCC-Z fix, findings)
├── web/                       # React 19 + TypeScript + Vite + HiDPI <canvas> explorer
│   ├── src/                   # App.tsx, ShortsTrendChart, ShortsSilhouette, EraCompare, etc.
│   └── public/data/           # Split JSON bundle (manifest + 81 season files + ledger)
├── scripts/                   # End-to-end census, CV, 3D pose, export, video & audio scripts
│   ├── build_full_nba_census.py       # 81-season Basketball-Reference + Wikidata census
│   ├── run_cv_pipeline_v3_massive.py  # Multi-stage local CV funnel + SQLite WAL cache
│   ├── sam3_fast.py                   # Vision-feature-reusing SAM 3.1 MLX wrapper
│   ├── pose3d.swift                   # Compiled into bin/pose3d (Apple Vision 3D/2D ANE)
│   ├── cache_rtmw_vitpose_all.py      # RTMW3D-X (SimCC-Z fixed) + ViTPose+ Huge caching
│   ├── pose_ensemble.py               # 2D consensus & sign-aligned 3D pose ensemble
│   ├── measure_shorts_3d.py           # 3D crouch & femur-pitch shorts measurement engine
│   ├── measure_socks_3d.py            # Voronoi + 3D tibia-axis sock measurement engine
│   ├── run_sock_pipeline.py           # Batched Qwen 4 tights audit + SAM 3.1 sock runner
│   ├── run_pose_precision_upgrade.py  # Full-dataset v5 pose ensemble precision upgrade
│   ├── benchmark_pose_ab.py           # Scale-free rigid-body L/R foreshortening benchmark
│   ├── export_web_dataset_v3.py       # Unified Shorts + Socks split JSON bundle exporter
│   ├── generate_todd_short_audio.py   # Local Qwen3-TTS voice cloning + Parakeet ASR QA
│   ├── audio_review_studio.py         # Local per-sentence Audio Review & Take Studio UI
│   └── render_vertical_short.py       # 60 FPS 1080×1920 vertical Short renderer
├── bin/                       # Compiled macOS Swift helper (pose3d)
├── data/                      # Local census JSON & SQLite CV cache (not all images tracked)
└── exports/                   # Rendered MP4 data stories & audio review assets
```

---

## Running Locally

### 1. Interactive Web Explorer

```bash
cd web
npm install
npm run dev
```

Build the production static bundle with `npm run build` (outputs to `web/dist/`).

### 2. Python Pipeline & Local Audio Studio

The local CV, export, and media scripts target macOS on Apple Silicon (Python 3.12+ with `mlx`, `mlx-vlm`, `mlx-cv`, `mlx-audio`, `torch`, `onnxruntime`, `rtmlib`, `scipy`, `opencv-python`, and `ffmpeg`, plus local model weights under `/Users/toddsherman/Local Models/`):

```bash
# Re-export the split web dataset bundle from data/v3_cache.sqlite
.venv/bin/python scripts/export_web_dataset_v3.py

# Run the scale-free rigid-body 3D pose A/B benchmark
.venv/bin/python scripts/benchmark_pose_ab.py

# Launch the local Audio Feedback & Take Studio (http://127.0.0.1:5179/)
.venv/bin/python scripts/audio_review_studio.py
```

---

## Photo Licensing & Open Data

- **Measurements**: All **3,698 shorts** and **2,428 sock** numerical measurements, season aggregates, and statistical summaries are published openly as derived factual data.
- **Photographs**: Editorial and web-archival candidates were used strictly for local automated measurement and visual QA. Only **verified Public Domain and Creative Commons photographs** (with attribution and source links) are displayed on [todd.sh/shortsandsocks](https://www.todd.sh/shortsandsocks), embedded in rendered videos, or linked in this repository.
