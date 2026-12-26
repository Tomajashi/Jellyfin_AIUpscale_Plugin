<div align="center">

![Jellyfin AI Upscale Hero Banner (AI-generated graphic)](docs/assets/banner.svg)

<sub>*AI-generated graphic*</sub>

<br/>

[![Plugin CI (.NET 10)](https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin/actions/workflows/plugin.yml/badge.svg)](https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin/actions/workflows/plugin.yml)
[![Worker CI (Python/Docker)](https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin/actions/workflows/worker.yml/badge.svg)](https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin/actions/workflows/worker.yml)
![Jellyfin 12.4+](https://img.shields.io/badge/Jellyfin-12.4%2B%20(.NET%2010)-00A4DC?style=flat-square)
![NVIDIA TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT%208.6%20%7C%2010.x-76B900?style=flat-square)
![Docker Worker Port](https://img.shields.io/badge/Docker%20Worker-Port%207865%20(1000--7999)-2496ED?style=flat-square)
![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square)

**Server-side NVIDIA GPU AI video upscaling for Jellyfin 12.4+.**<br/>
Upscale low-resolution anime, DVDs, and older movies in **real time** to match your fullscreen display or **pre-upscale** them into selectable Jellyfin versions with crash-safe resumable chunk caching.

[What Is It?](#-what-is-jellyfin-ai-upscale) ·
[Visual Demos](#-visual-demos) ·
[Architecture](#-how-it-works-architecture) ·
[GPU Support](#-nvidia-gpu-compatibility-matrix) ·
[Setup Guide](#-comprehensive-setup-guide) ·
[API & Config Reference](#-reference) ·
[Troubleshooting](#-troubleshooting)

</div>

---

> [!WARNING]
> **Pre-Production Notice — Unfinished & Home Use Only**
>
> This project is **pre-production**, **unfinished**, and **non-commercial**. It is intended **only for personal home use** — **use it at your own risk**. Features may be incomplete, change without notice, or fail unexpectedly. The project is **open for adaptation** (see [License](#-license)).

---

## 🎯 What Is Jellyfin AI Upscale?

Many media libraries contain older 480p DVDs, 720p broadcasts, or classic anime that look soft, blocky, or noisy on modern 1080p and 4K screens. Most client devices (smart TVs, streaming sticks, mobile browsers) cannot run modern neural super-resolution models locally.

**Jellyfin AI Upscale** moves super-resolution to your server's **NVIDIA GPU** (either on the Jellyfin host itself or on a dedicated GPU machine on your LAN). Inspired by the inference pipeline of [REAL-Video-Enhancer](https://github.com/TNTwise/REAL-Video-Enhancer) — using [Spandrel](https://github.com/chaiNNer-org/spandrel) for universal super-resolution architecture loading, **NVIDIA TensorRT** (with PyTorch CUDA fallback), and zero-copy FFmpeg NVDEC/NVENC pipes — it gives Jellyfin users two complementary workflows:

| Capability | ⚡ Real-Time AI Upscaling | 💾 Pre-Upscaling (Batch Versions) |
|---|---|---|
| **How it works** | Upscales live over HLS fMP4 on the fly as you watch | Upscales in the background into a permanent MKV file |
| **How users activate it** | One-click **AI Upscale** button in Web/JMP player OSD, or native **Version** picker (`AI Upscale (Real-time)`) on every client (TV, Android, iOS, Web) | Click **AI Upscale…** on any movie/episode page (or Dashboard queue); once done, choose **Original** or **AI 1080p / AI 2160p** in Jellyfin's Version selector |
| **Target resolution** | Automatically matched to the client's fullscreen resolution & DPR (never downscales) | Follows user-selected resolution (`1080p`, `1440p`, `2160p`), model, codec, and CQ |
| **Best models** | Fast TensorRT 2× SPAN / Compact models benchmarked at `≥ 1.15×` source FPS | Heavy quality 4× models (e.g., `4x NomosUni SPAN`, `4x AnimeSharp`, `Real-ESRGAN x4plus`) or fast 2× models |
| **Crash / restart safety** | Idle reaper + instant seek restart | Keyframe-aligned chunk cache with `fsync` manifests — survives server/container restarts without losing progress |
| **GPU priority** | **Highest priority** — active batch jobs pause cleanly at the next chunk boundary until playback ends | Runs whenever GPU capacity is free (or on dedicated non-realtime GPUs in multi-GPU setups) |

<br/>

<div align="center">

[![Content-Aware AI Upscaling — Animation vs. Live-Action Models (animated conceptual comparison)](docs/assets/upscale-comparison.gif)](docs/compare.html)

<sub>*Animated preview — GitHub READMEs don't support interactive JavaScript sliders. Open [`docs/compare.html`](docs/compare.html) (or enable GitHub Pages for `docs/`) for draggable before/after sliders.*</sub>

</div>

---

## 🎬 Visual Demos

### 1. Real-Time Player Toggle & Smart Model Recommendation

Clicking **AI Upscale** in the Jellyfin Web/JMP player starts a TensorRT HLS session matched to your fullscreen display. On item pages, the **Pre-Upscale** modal explains why the metadata classifier recommended an animation or live-action model and shows the selectable version filename it will create.

<div align="center">

![Jellyfin 12.4 AI Upscale Live Player OSD and Pre-Upscale Modal Demo (AI-generated demo animation)](docs/assets/demo-player-osd.gif)

<sub>*AI-generated demo animation — Simulated Jellyfin 12.4 Web OSD toggle, real-time TensorRT wipe, and item-page pre-upscale recommendation dialog.*</sub>

</div>

### 2. Crash-Safe Chunked Pre-Upscaling & Auto-Resume

Pre-upscaling splits long movies and episodes on exact keyframe boundaries into resumable chunks. If the server loses power or the Docker container restarts mid-job, completed chunks remain verified on disk and work resumes automatically from the exact interrupted chunk.

<div align="center">

![Crash-Safe Chunked Pre-Upscaling and Auto-Resume Demo (AI-generated demo animation)](docs/assets/demo-crash-resume.gif)

<sub>*AI-generated demo animation — Keyframe chunking, mid-job SIGKILL recovery, orphaned `.part` cleanup, and atomic version remux.*</sub>

</div>

---

## 🏗️ How It Works (Architecture)

Jellyfin AI Upscale consists of **two cooperating services** that communicate over HTTP and WebSockets on default port **`7865`** (configurable anywhere in **`1000–7999`** via `AIUPSCALE_PORT`):

1. **`Jellyfin.Plugin.AIUpscale`** *(C#, `.NET 10`, Jellyfin `12.4+`)* — Runs inside Jellyfin Server. Provides the Dashboard settings & model manager, authenticated REST API (`/AIUpscale/*`), SQLite job queue, scheduled reconciliation & cache cleanup tasks, metadata content classifier & model recommender, `IMediaSourceProvider` + `ILiveStream` virtual real-time sources, authenticated HLS stream proxy (so clients never talk directly to the worker), and embedded Web UI assets.
2. **`aiupscale-worker`** *(Python, Docker + NVIDIA Container Toolkit)* — Runs on any Linux or Windows Docker host with one or more NVIDIA GPUs. Handles NVML hardware inspection, SHA256 model downloads, ONNX → TensorRT engine compilation & caching, multi-GPU VRAM/NVENC scheduling, FFmpeg NVDEC → GPU inference → NVENC pipelines (with CPU fallback on NVENC-less cards like H100), real-time HLS streaming, crash-safe chunked batch jobs, and optional visual frame classification.

<div align="center">

![System Architecture — Jellyfin 12.4 Plugin & Docker NVIDIA GPU Worker (AI-generated diagram)](docs/assets/architecture-overview.svg)

<sub>*AI-generated diagram*</sub>

</div>

### Real-Time Playback Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Jellyfin Client (Web / TV / Mobile)
    participant Plugin as Jellyfin 12.4 Plugin (.NET 10)
    participant Worker as Docker aiupscale-worker (:7865)
    participant GPU as NVIDIA GPU (TensorRT + NVDEC/NVENC)

    Client->>Plugin: Click "AI Upscale" or pick "AI Upscale (Real-time)" (viewport WxH, DPR)
    Plugin->>Plugin: Classify content (metadata) & select fastest >=1.15x FPS model
    Plugin->>Worker: POST /sessions (source_path, target_height, model_id, start_sec) [X-API-Key]
    Worker->>Worker: Pause active batch jobs at chunk boundary (GPU priority)
    Worker->>GPU: FFmpeg NVDEC -> TensorRT Engine -> NVENC fMP4 HLS segments
    Worker-->>Plugin: 201 Created (session_id, playlist_url)
    Plugin-->>Client: Authenticated Jellyfin stream URL (/AIUpscale/Stream/{id}/index.m3u8)
    loop Playback
        Client->>Plugin: GET /AIUpscale/Stream/{id}/seg_0001.m4s (MediaBrowser Token)
        Plugin->>Worker: Proxy segment fetch & refresh idle reaper TTL
        Worker-->>Client: Upscaled fMP4 segment
    end
    Client->>Plugin: Stop playback (or idle timeout)
    Plugin->>Worker: DELETE /sessions/{id}
    Worker->>Worker: Release GPU & resume paused batch jobs
```

<sub>*AI-generated diagram (Mermaid)*</sub>

### Crash-Safe Chunk Cache Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Queued: Enqueue Pre-Upscale Job
    Queued --> Planning: Dispatch to Worker (:7865)
    Planning --> Processing: Probe keyframes & write manifest.json (source fingerprint + settings hash)
    Processing --> ChunkVerify: Encode chunk_NNNN.mkv.part
    ChunkVerify --> Processing: ffprobe frame check OK -> atomic rename & fsync manifest
    Processing --> Interrupted: Server power loss / container SIGKILL
    Interrupted --> Recovery: Container restart & Jellyfin Queue Task
    Recovery --> Processing: Delete orphaned .part; skip verified chunks (0 work lost)
    Recovery --> Planning: Source changed or settings_hash mismatch -> invalidate stale cache
    Processing --> Remuxing: All chunks verified
    Remuxing --> Completed: Concat video + copy audio/subs/chapters -> atomic rename & refresh Jellyfin library
    Completed --> [*]
```

<sub>*AI-generated diagram (Mermaid)*</sub>

---

## ✨ Core Features in Detail

### ⚡ Real-Time Fullscreen Upscaling
- **Works on every Jellyfin client:** Exposes a virtual `AI Upscale (Real-time)` entry via Jellyfin's native `IMediaSourceProvider` + `ILiveStream` alongside your original media versions, preserving external subtitles.
- **One-click Web / JMP OSD toggle:** Adds an **AI Upscale** pill directly to the player control bar that captures your actual fullscreen viewport and `window.devicePixelRatio`, starts a TensorRT HLS session at your current playback timestamp, and switches seamlessly.
- **Never downscales:** If a source video already meets or exceeds your display resolution, real-time upscaling is skipped gracefully.
- **Zero-exposure security:** Clients authenticate solely against Jellyfin (`Authorization: MediaBrowser Token="..."`); the plugin proxies HLS manifests and fMP4 segments from the worker over your private Docker or LAN network using `X-API-Key`.

### 💾 Pre-Upscaling to Selectable Versions
- **Two output modes:**
  - `AlongsideAsVersion` *(default)*: Writes `Movie (2020) - AI 1080p.mkv` (customizable via `NamingTemplate = "{name} - AI {height}p"`) next to the original file and triggers a Jellyfin library refresh so Jellyfin groups both into a single **Version** dropdown (*Original* vs. *AI 1080p*).
  - `SeparateFolder`: Writes all upscaled files into a dedicated `OutputFolder` (ideal if you keep your original `/media` mount read-only or want a separate "AI Upscaled" library).
- **Stream fidelity:** Re-muxes all original audio tracks, embedded subtitles, chapters, and container metadata without re-encoding audio.

### 🛡️ Crash-Safe Chunked Caching
- Source files are partitioned on exact keyframe timestamps (default `45s` per chunk).
- Every chunk writes to `chunk_NNNN.mkv.part`, is verified with `ffprobe` for non-zero decoded frames, atomically renamed to `chunk_NNNN.mkv`, and committed via atomic `fsync` to `/aiupscale-cache/<jobId>/manifest.json`.
- Each manifest stores a **source fingerprint** (file size, mtime, and head/tail partial SHA256) plus a **settings hash** (model, target height, codec, CQ, precision). If the source file or settings change, stale chunks are invalidated automatically rather than producing corrupted output.
- On restart, Jellyfin's **Process AI Upscale Queue** scheduled task reconciles state and resumes cleanly from the first unfinished chunk.

### 🧠 Content-Aware Model Recommendation (Animation vs. Live Action)
The plugin scores Jellyfin item metadata (including parent series metadata for episodes) using a deterministic, explainable scoring engine (`ContentClassifier`):

| Signal | Points | Notes |
|---|---:|---|
| Genre `Anime` | `+50` | Strongest animation indicator |
| Genre `Animation` | `+40` | Applies to 2D/3D animation and cartoons |
| Provider ID (`AniDB`, `AniList`, `MyAnimeList`, `MAL`, `Kitsu`, `Shikimori`, `AniSearch`) | `+40` | Automatically detected from Jellyfin metadata providers |
| Library name or folder path segment (`anime`, `cartoon`, `cartoons`, `animation`) | `+25` | Path-segment matched (avoids false substring matches) |
| Tag (`anime`, `animation`, `cartoon`, `hand-drawn`, `cel`, `2d animation`, `stop motion`, `cgi animation`) | `+15` | Case-insensitive match |
| Known animation studio (curated embedded list of 60+ studios) | `+15` | E.g., Ghibli, Kyoto Animation, MAPPA, ufotable, Pixar, DreamWorks |
| Japanese original language (`ja` / `jpn`) + `Animation`/`Anime` genre | `+10` | Boosts confidence for anime |
| Live-action genres (`Documentary`, `Reality`, `Talk Show`, `News`, `Game Show`) with no animation signal | `-30` | Confirms live action |

- **Score `≥ 40` → Animation** · **Score `≤ 0` → Live Action** · **Score `1–39` → Uncertain**
- For **Uncertain** items (for example, unscraped local files), the plugin optionally calls the worker's **`POST /classify/visual`** endpoint, which samples up to 8 frames and evaluates flat-region ratio, Canny edge density, and color saturation histogram to separate animation from live action.
- `ModelRecommender` combines the content class, source compression bits-per-pixel (BPP), and your GPU's measured benchmark FPS (`≥ 1.15×` source FPS required for real-time mode) to suggest the best model and show the exact reasoning in the UI.

### 📦 Curated Model Catalog & Custom Spandrel Models
Models are **never bundled** in the plugin or Docker images. Admins download models on demand from the Dashboard (with SHA256 checksum verification when pinned) and compile TensorRT engines specifically tuned to their GPU.

| Model ID | Name | Architecture | Scale | Content | Tier | License | Upstream Source |
|---|---|---|---:|---|---|---|---|
| `2x_animejanai_v2_span` | 2x ModernSpanimation V1 (SPAN) | SPAN | 2× | Animation | Real-time | MIT | [TNTwise/Models](https://github.com/TNTwise/Models) |
| `2x_hfa2k_span` | 2x HFA2k SPAN (Anime) | SPAN | 2× | Animation | Real-time | CC-BY-4.0 | [Phhofm/models](https://github.com/Phhofm/models) |
| `2x_realesr_animevideo_v3` | RealESR-AnimeVideo v3 (4x Compact) | SRVGGNetCompact | 4× | Animation | Real-time | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| `4x_animesharp` | 4x AnimeSharp (ESRGAN) | ESRGAN (RRDBNet) | 4× | Animation | Quality | CC-BY-4.0 | [Kim2091/AnimeSharp](https://huggingface.co/Kim2091/AnimeSharp) |
| `2x_liveaction_span` | 2x NomosUni SPAN (Live Action) | SPAN | 2× | Live action | Real-time | CC-BY-4.0 | [Phhofm/models](https://github.com/Phhofm/models) |
| `4x_realesr_general_v3` | RealESR-General v3 (4x Compact) | SRVGGNetCompact | 4× | Live action | Real-time | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| `4x_nomos8k_span` | 4x NomosUni SPAN (Live Action) | SPAN | 4× | Live action | Quality | CC-BY-4.0 | [Phhofm/models](https://github.com/Phhofm/models) |
| `4x_realesrgan_x4plus` | Real-ESRGAN x4plus | ESRGAN (RRDBNet) | 4× | Live action | Quality | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| `lanczos_2x` | Lanczos 2x (Built-in Fallback) | Lanczos | 2× | General | Real-time | GPL-3.0 | Built-in |

> **Bring your own weights:** Drop any [Spandrel](https://github.com/chaiNNer-org/spandrel)-compatible `.pth`, `.pt`, or `.safetensors` file into `/data/models/` (or register metadata in `/data/custom_models.json`). See [`docs/models-and-licenses.md`](docs/models-and-licenses.md) for details.

---

## 🖥️ NVIDIA GPU Compatibility Matrix

This project supports NVIDIA GPUs from **Pascal-era Tesla (2016) through Blackwell**, using **two dedicated Docker image tiers** so older datacenter and consumer cards retain full **TensorRT** acceleration even though TensorRT 10.5+ dropped SM 6.x–7.0.

| GPU Generation | Representative Cards | Compute Cap | Docker Image Tag | CUDA / Python | TensorRT | Auto Precision | NVENC / Notes |
|---|---|---|---|---|---|---|---|
| **Pascal (Tesla / GTX 10)** | Tesla P4, P40, P100, GTX 1060–1080 Ti, Quadro P | SM 6.0 / 6.1 | `:legacy` | CUDA 12.6 / Py 3.11 | **TRT 8.6.1** | **FP32** *(SM 6.1)* / FP16 *(P100)* | Auto disables HEVC B-frames (`-bf 0`) on Pascal; P100 auto-falls back to CPU encode |
| **Volta** | Tesla V100, Titan V | SM 7.0 | `:legacy` | CUDA 12.6 / Py 3.11 | **TRT 8.6.1** | FP16 (Tensor Cores) | No NVENC → auto CPU encode fallback (`libx264`/`libx265`/`libsvtav1`) |
| **Turing** | Tesla T4, RTX 2060–2080 Ti, GTX 16xx | SM 7.5 | `:latest` | CUDA 12.8 / Py 3.12 | **TRT 10.x** | FP16 | Full NVDEC + NVENC (H.264 / HEVC) |
| **Ampere** | A10, A16, A40, A100, RTX 3060–3090 | SM 8.0 / 8.6 | `:latest` | CUDA 12.8 / Py 3.12 | **TRT 10.x** | FP16 | A100 has no NVENC → auto CPU encode fallback |
| **Ada Lovelace** | L4, L40, L40S, RTX 4060–4090 | SM 8.9 | `:latest` | CUDA 12.8 / Py 3.12 | **TRT 10.x** | FP16 | Full NVDEC + NVENC incl. **AV1 NVENC** |
| **Hopper** | H100, H200 | SM 9.0 | `:latest` | CUDA 12.8 / Py 3.12 | **TRT 10.x** | FP16 | No NVENC → live FFmpeg probe triggers automatic CPU encode fallback |
| **Blackwell** | RTX 50-series, B100/B200 | SM 10.0 / 12.0 | `:latest` | CUDA 12.8 / Py 3.12 | **TRT 10.x** | FP16 | Full NVDEC + NVENC incl. **AV1 NVENC** |

> **Multi-GPU Servers:** Configure `RealtimeGpuIndex` (plugin Dashboard) or `AIUPSCALE_REALTIME_GPU_INDEX` (worker env) to pin real-time playback to one GPU while batch pre-upscaling runs uninterrupted on your other GPUs.

---

## 🚀 Comprehensive Setup Guide

### Prerequisites

Before you start, verify these requirements on the host that has your NVIDIA GPU:

1. **Jellyfin Server `12.4+`** (`.NET 10`). Works whether Jellyfin runs in Docker, bare-metal Linux, or Windows — on the same host or on a separate machine on your network.
2. **NVIDIA Driver** compatible with your tier (`CUDA 12.8+` driver branch for `:latest`, `CUDA 12.6+` driver branch for `:legacy`).
3. **Docker Engine** + **[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)** (Linux) or **Docker Desktop with WSL2 GPU support** (Windows).

Verify Docker can see your NVIDIA GPU before continuing:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

*(If `nvidia-smi` prints your GPU table, Docker GPU passthrough is ready!)*

---

### Step 1 — Deploy the Dockerized GPU Worker (Port `7865`)

Choose the setup option that matches your environment. Both scripts automatically query `nvidia-smi`, select `:latest` (SM ≥ 7.5) or `:legacy` (SM 6.0–7.0), generate a strong random `AIUPSCALE_API_KEY`, and write a ready-to-use `.env` file on port `7865` (you can override `AIUPSCALE_PORT` to any port in **`1000–7999`**).

#### Option A — Linux (Automatic GPU Tier Detection)

```bash
git clone https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin.git
cd Jellyfin_AIUpscale_Plugin

# Auto-detects GPU compute capability (:latest vs :legacy) and generates .env
chmod +x deploy/detect-gpu-tier.sh
./deploy/detect-gpu-tier.sh

# Edit MEDIA_DIR in .env to point at your Jellyfin media root, then start the stack:
docker compose -f deploy/docker-compose.example.yml --env-file .env up -d
```

#### Option B — Windows (Docker Desktop + WSL2 NVIDIA GPU)

```powershell
git clone https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin.git
cd Jellyfin_AIUpscale_Plugin

# Auto-detects GPU tier, generates .env on port 7865, and starts the worker container
.\deploy\windows\setup-docker-worker.ps1 -Port 7865 -MediaDir "D:\Media" -StartNow
```

#### Option C — Manual Docker Compose (Existing Jellyfin Stack or Separate GPU Host)

Add the `aiupscale-worker` service to your existing `docker-compose.yml` (full template in [`deploy/docker-compose.example.yml`](deploy/docker-compose.example.yml)):

```yaml
services:
  aiupscale-worker:
    image: ghcr.io/tomajashi/aiupscale-worker:latest   # Use :legacy for Pascal/Volta (Tesla P4/P40/P100, V100, GTX 10xx)
    container_name: aiupscale-worker
    restart: unless-stopped
    environment:
      - AIUPSCALE_PORT=7865                            # Any port between 1000 and 7999
      - AIUPSCALE_API_KEY=replace-with-long-random-key # Must match Jellyfin Plugin setting
      - AIUPSCALE_DATA_DIR=/data                       # Stores downloaded models & compiled TRT engines
      - AIUPSCALE_CACHE_DIR=/aiupscale-cache           # Stores crash-safe pre-upscale chunks
      - NVIDIA_VISIBLE_DEVICES=all
      - NVIDIA_DRIVER_CAPABILITIES=compute,video,utility
    ports:
      - "7865:7865"                                    # Required when Jellyfin runs on another host
    volumes:
      # IMPORTANT: Mount your media libraries at the EXACT SAME container path as Jellyfin!
      - /srv/media:/media                              # Must be read-write for OutputMode=AlongsideAsVersion
      - aiupscale_data:/data
      - aiupscale_cache:/aiupscale-cache
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu, video, compute, utility]
    networks:
      - jellyfin_net                                   # Same network as Jellyfin if co-located
```

> **CRITICAL — Identical Media Paths:** Whatever path Jellyfin sees a video at (e.g., `/media/Movies/Film.mkv`), `aiupscale-worker` must see the exact same file at `/media/Movies/Film.mkv`. If Jellyfin runs on a separate machine, mount the same NAS/SMB/NFS share at the same container path in `aiupscale-worker`.

#### Option D — Optional Linux `systemd` Unit

To manage the Docker worker via `systemd` on a dedicated GPU server, copy [`deploy/systemd/aiupscale-worker-docker.service`](deploy/systemd/aiupscale-worker-docker.service) into `/etc/systemd/system/`, adjust `WorkingDirectory`, and enable it:

```bash
sudo cp deploy/systemd/aiupscale-worker-docker.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aiupscale-worker-docker.service
```

#### Verify the Worker Is Healthy

```bash
curl -s http://localhost:7865/health
```

Expected response:

```json
{
  "status": "ok",
  "version": "1.0.0",
  "runtime_tier": "modern",
  "port": 7865,
  "tensorrt_version": "10.x.x",
  "ffmpeg_available": true,
  "ffprobe_available": true
}
```

---

### Step 2 — Install the Plugin in Jellyfin 12.4+

#### Method A — Jellyfin Plugin Repository (Recommended)

1. In Jellyfin, open **Dashboard → Plugins → Repositories** and click **+**.
2. Enter:
   - **Repository Name:** `AI Upscale`
   - **Repository URL:**
     ```text
     https://raw.githubusercontent.com/Tomajashi/Jellyfin_AIUpscale_Plugin/main/manifest.json
     ```
3. Go to **Catalog → General → AI Upscale**, select the latest `12.4.0.0` version, and click **Install**.
4. **Restart Jellyfin Server**.

#### Method B — Manual Release ZIP Installation

1. Download `Jellyfin.Plugin.AIUpscale_<version>.zip` from the GitHub **Releases** page (or build from source — see [Building from Source](#building-from-source)).
2. Extract the DLL and assets into `<JellyfinConfig>/plugins/AIUpscale/` (for example `/config/plugins/AIUpscale/` in Docker).
3. **Restart Jellyfin Server**.

---

### Step 3 — Connect the Worker, Install Models & Compile TensorRT Engines

1. Open **Jellyfin Dashboard → Plugins → AI Upscale**.
2. Under **Worker Connection**, enter:
   - **Worker URL:**
     - Same Docker Compose network: `http://aiupscale-worker:7865`
     - Separate GPU host on LAN: `http://<gpu-host-ip>:7865`
   - **Worker API Key:** The exact `AIUPSCALE_API_KEY` value from your `.env` file.
3. Click **Save**, then click **Test Connection & Refresh Hardware**.
   - Verify your NVIDIA GPU(s) show **Compatible** with detected VRAM, TensorRT version, and NVENC capability.
   - If a Pascal or Volta card is running on `:latest`, a banner warns you to switch `AIUPSCALE_IMAGE_TAG=legacy`.
4. Under **Model Catalog & TensorRT Engines**:
   - Review the license badge for each model (non-commercial models are clearly marked).
   - Click **Install** on at least one Animation model (e.g., `2x_realesr_animevideo_v3` or `2x_animejanai_v2_span`) and one Live-Action model (e.g., `2x_liveaction_span` or `4x_nomos8k_span`).
   - Click **Build TRT** to compile and cache the TensorRT engine for your exact GPU (takes ~30–120 seconds once per model/GPU and is persisted in `/data/engines`).
   - Click **Benchmark** so the recommender measures your real GPU FPS and knows which models safely sustain **`≥ 1.15×` source FPS** for real-time playback.

---

### Step 4 — In-Player Real-Time Options Button (Web & Jellyfin Media Player)

- **Automatic Built-In Injection (No Extra Plugins Required):** The plugin registers an in-memory ASP.NET Core middleware (`WebClientInjectionMiddleware`) that idempotently injects `/AIUpscale/Web/aiupscale.css` and `/AIUpscale/Web/aiupscale.js` into Jellyfin's `index.html`. Both **Jellyfin Web** and **Jellyfin Media Player (JMP)** automatically display the **AI Upscale** button in the video player OSD (right beside Settings) and the **AI Upscale…** modal on item pages.
- **Native Version Selector (Works Everywhere):** On Android, Android TV, iOS, Roku, and older bundled-web JMP builds, real-time upscaling is also exposed natively under every video's **Version** dropdown (`AI Upscale (Real-time)`), and pre-upscaled versions appear automatically as selectable versions.
- **Optional External Injection Plugins:** If you also run [File Transformation](https://github.com/IAmParadox27/jellyfin-plugin-file-transformation) or [JavaScript Injector](https://github.com/n00bcodr/Jellyfin-JavaScript-Injector), injection is idempotent (`data-aiupscale-client="true"`) and never duplicates script tags.

---

### Step 5 — Everyday Usage

- **Activate Real-Time Upscaling While Watching:**
  - *Web / JMP:* Click the **AI Upscale** button in the video player's bottom OSD control bar. Playback switches seamlessly to a TensorRT HLS stream matched to your fullscreen resolution. Click again to revert to the original stream.
  - *TV / Mobile / All Clients:* Open the item page or player **Version** selector and pick **`AI Upscale (Real-time)`**.
- **Pre-Upscale a Video & Choose Between Original / Upscaled:**
  - Open any Movie or Episode page and click **AI Upscale…** (or manage jobs from **Dashboard → Plugins → AI Upscale → Job Queue**).
  - Review the automatic **Animation vs. Live-Action** recommendation, adjust Target Resolution (`1080p` / `1440p` / `2160p`), Model, Codec, or CQ if desired, and click **Queue Pre-Upscale**.
  - Once completed, Jellyfin refreshes the item automatically — users can switch freely between **Original** and **AI 1080p / AI 2160p** in Jellyfin's standard Version selector.
- **User Access Control:** By default `PreUpscaleAdminsOnly = true` so only admins can queue heavy batch jobs; add specific Jellyfin User IDs to `AllowedUserIds` (or disable `PreUpscaleAdminsOnly`) in plugin settings to grant access to other household members.

---

## 📚 Reference

<details>
<summary><b>⚙️ Plugin Configuration Options (<code>PluginConfiguration.cs</code>)</b></summary>

| Setting | Default | Description |
|---|---|---|
| `WorkerUrl` | `http://aiupscale-worker:7865` | Base HTTP URL of the Dockerized GPU worker (`1000–7999`). |
| `WorkerApiKey` | `""` | Shared secret sent as `X-API-Key` to authenticate plugin-to-worker requests. |
| `WorkerTimeoutSeconds` | `30` | HTTP timeout for control requests to the worker. |
| `RealtimeEnabled` | `true` | Enables real-time HLS upscaling and the virtual `AI Upscale (Real-time)` media source. |
| `MaxRealtimeSessions` | `1` | Maximum simultaneous real-time upscaling streams. |
| `RealtimeCodec` | `h264_nvenc` | Preferred real-time HLS encoder (`h264_nvenc`, `hevc_nvenc`, `av1_nvenc`). |
| `DefaultTargetHeight` | `1080` | Default vertical target resolution (`1080`, `1440`, `2160`) for pre-upscaling. |
| `DefaultCodec` | `hevc_nvenc` | Default batch encoder (`hevc_nvenc`, `h264_nvenc`, `av1_nvenc`, `libx265`, `libx264`). |
| `DefaultCq` | `20` | Default constant quality (CQ/CRF) value for pre-upscaling. |
| `AnimationModelId` | `"auto"` | Override animation model ID, or `"auto"` for smart recommendation. |
| `LiveActionModelId` | `"auto"` | Override live-action model ID, or `"auto"` for smart recommendation. |
| `OutputMode` | `AlongsideAsVersion` | `AlongsideAsVersion` (groups with original in Jellyfin) or `SeparateFolder`. |
| `OutputFolder` | `""` | Destination root directory when `OutputMode = SeparateFolder`. |
| `NamingTemplate` | `"{name} - AI {height}p"` | Output filename template for pre-upscaled versions. |
| `CacheFolder` | `""` | Optional custom chunk cache path override (defaults to worker's `AIUPSCALE_CACHE_DIR`). |
| `CacheRetentionDays` | `7` | Days to retain finished/abandoned chunk caches before scheduled cleanup. |
| `ChunkSeconds` | `45` | Target duration in seconds per keyframe-aligned resumable chunk. |
| `MaxConcurrentJobs` | `1` | Maximum concurrent batch pre-upscaling jobs. |
| `Precision` | `"auto"` | Inference precision: `"auto"` (FP16 on Tensor Core GPUs, FP32 on Pascal SM 6.1), `"fp16"`, or `"fp32"`. |
| `GpuIndices` | `[]` | Specific CUDA GPU indices to use (empty = all detected GPUs). |
| `RealtimeGpuIndex` | `-1` | Dedicated GPU index reserved for real-time sessions (`-1` = automatic). |
| `AllowCpuEncodeFallback` | `true` | Permits automatic `libx264`/`libx265`/`libsvtav1` fallback on NVENC-less GPUs (e.g., H100, A100, V100, P100). |
| `PreUpscaleAdminsOnly` | `true` | Restricts queueing/managing pre-upscale jobs to Jellyfin administrators and `AllowedUserIds`. |
| `AllowedUserIds` | `[]` | Additional Jellyfin user GUIDs allowed to enqueue pre-upscale jobs. |

</details>

<details>
<summary><b>🐳 Docker Worker Environment Variables (<code>AIUPSCALE_*</code>)</b></summary>

| Variable | Default | Description |
|---|---|---|
| `AIUPSCALE_HOST` | `0.0.0.0` | Listen interface inside the container. |
| `AIUPSCALE_PORT` | `7865` | HTTP/WebSocket port for Jellyfin plugin communication (validated **`1000–7999`**). |
| `AIUPSCALE_API_KEY` | `""` | Required `X-API-Key` secret for all routes except `/health`. |
| `AIUPSCALE_RUNTIME_TIER` | `modern` | Set automatically by Dockerfile (`modern` in `:latest`, `legacy` in `:legacy`). |
| `AIUPSCALE_DATA_DIR` | `/data` | Persistent mount for downloaded weights, `custom_models.json`, `benchmarks.json`, and TensorRT engines. |
| `AIUPSCALE_CACHE_DIR` | `/cache` *(Compose: `/aiupscale-cache`)* | Persistent mount for crash-safe chunk manifests and temporary HLS segments. |
| `AIUPSCALE_REALTIME_GPU_INDEX` | *(unset)* | Optional CUDA GPU index reserved for real-time sessions. |
| `AIUPSCALE_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `AIUPSCALE_LOG_FORMAT` | `json` | `json` (structured logs) or `text`. |

</details>

<details>
<summary><b>🔌 REST & WebSocket API Endpoints</b></summary>

#### Jellyfin Plugin Endpoints (`/AIUpscale/*`, Jellyfin Auth)

| Method & Route | Auth | Purpose |
|---|---|---|
| `GET /AIUpscale/Status` | User | Plugin version, File Transformation status, live worker health |
| `GET /AIUpscale/Gpu` | User | Detected NVIDIA GPUs, VRAM, TensorRT version, tier warnings |
| `GET /AIUpscale/Models` | User | Model catalog, licenses, install & TensorRT engine status |
| `POST /AIUpscale/Models/{modelId}/Install` | Admin | Download & SHA256-verify model weights on worker |
| `DELETE /AIUpscale/Models/{modelId}` | Admin | Delete model weights & cached TensorRT engines |
| `POST /AIUpscale/Models/{modelId}/Engine` | Admin | Compile & cache TensorRT engine for active GPU |
| `POST /AIUpscale/Models/{modelId}/Benchmark` | Admin | Benchmark FPS on active GPU for real-time gating |
| `GET /AIUpscale/Recommend/{itemId}` | User | Explainable animation vs. live-action classification & model recommendation |
| `GET /AIUpscale/Jobs` / `GET /AIUpscale/Jobs/{jobId}` | User | List or inspect persisted pre-upscaling jobs |
| `POST /AIUpscale/Jobs` | Admin / Allowed | Enqueue a pre-upscaling job |
| `POST /AIUpscale/Jobs/{jobId}/Pause\|Resume\|Retry` | Admin / Allowed | Pause at chunk boundary, resume from cache, or retry failed job |
| `DELETE /AIUpscale/Jobs/{jobId}?deleteCache=false` | Admin / Allowed | Cancel job and optionally remove cached chunks |
| `GET /AIUpscale/Scanner` | User | Scan Jellyfin libraries for present media, resolutions, content class, and queue status |
| `POST /AIUpscale/Scanner/Enqueue` | Admin / Allowed | Bulk enqueue scanned media items into the pre-upscaling queue with per-item auto model resolution |
| `POST /AIUpscale/Sessions` / `GET /AIUpscale/Sessions` | User | Start or list active real-time upscaling sessions |
| `POST /AIUpscale/Sessions/{sessionId}/Seek` | User | Seek real-time HLS session to a new timestamp |
| `DELETE /AIUpscale/Sessions/{sessionId}` | User | Stop real-time session and release GPU |
| `GET /AIUpscale/Playback/Current` | User | Return caller's active Web/JMP playback state, item, position, and AI status |
| `POST /AIUpscale/Playback/Switch` | User | Stage real-time options (resolution/model/codec/precision) and switch Web/JMP playback |
| `POST /AIUpscale/Playback/Restore` | User | Stop real-time session and restore original stream on Web/JMP at current position |
| `GET /AIUpscale/Stream/{sessionId}/{file}` | User / StreamToken | Authenticated proxy for worker HLS `.m3u8` (with segment token rewrite), `init.mp4`, and `.m4s` |
| `GET /AIUpscale/Web/{filename}` | Anonymous | Serves embedded `aiupscale.js` and `aiupscale.css` |

#### Docker Worker Endpoints (Port `7865`, `X-API-Key` Auth except `/health`)

`GET /health`, `GET /gpu`, `GET /models`, `POST /models/{id}/install`, `DELETE /models/{id}`, `POST /models/{id}/engine`, `GET /benchmarks`, `POST /benchmark/{id}`, `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/pause`, `POST /jobs/{id}/resume`, `DELETE /jobs/{id}`, `WS /events`, `POST /classify/visual`, `POST /sessions`, `GET /sessions`, `GET /sessions/{id}`, `POST /sessions/{id}/seek`, `DELETE /sessions/{id}`, `GET /sessions/{id}/{filename}`.

</details>

<details>
<summary><b>💻 Standalone Worker CLI Commands</b></summary>

Inside the worker container (or local Python environment), `aiupscale-worker` also works as a CLI tool for diagnostics and standalone testing:

```bash
# Inspect detected NVIDIA GPUs, compute capability, TensorRT tier, and live NVENC probes
aiupscale-worker gpu

# Run the FastAPI + WebSocket worker server on port 7865
aiupscale-worker serve --port 7865

# Benchmark a model at 720p on GPU 0
aiupscale-worker benchmark --model 2x_realesr_animevideo_v3 --input 720p --gpu 0

# Upscale a single video directly from the command line
aiupscale-worker run -i input_480p.mkv -o output_1080p.mkv --model 2x_realesr_animevideo_v3 --target-height 1080
```

</details>

<a id="building-from-source"></a>
<details>
<summary><b>🛠️ Building from Source & Running Tests</b></summary>

```bash
# 1. Jellyfin 12.4 Plugin (.NET 10 SDK)
dotnet build Jellyfin.Plugin.AIUpscale.sln --configuration Release
dotnet test Jellyfin.Plugin.AIUpscale.sln --configuration Release

# 2. Docker GPU Worker (Python 3.11 / 3.12)
cd worker
pip install -e ".[dev]"
ruff check .
pytest -m "not gpu" -v

# 3. Build Docker Images Locally
docker build -f worker/docker/Dockerfile.modern -t aiupscale-worker:latest worker/
docker build -f worker/docker/Dockerfile.legacy -t aiupscale-worker:legacy worker/
```

</details>

---

## 🩺 Troubleshooting

| Symptom | Most Common Cause & Fix |
|---|---|
| **Worker unreachable** | Confirm both containers share `jellyfin_net` (or port `7865` is published & open in firewall for remote GPU hosts) and `WorkerApiKey` matches `AIUPSCALE_API_KEY`. |
| **"Tier mismatch!" on Tesla P4 / P40 / P100 / V100 / GTX 10xx** | Switch Docker image tag to `:legacy` (`Dockerfile.legacy` with TensorRT 8.6.1 & CUDA 12.6) and keep Precision set to `Auto`. |
| **"Source video file not found"** | Mount media folders at the **exact same container path** inside both `jellyfin` and `aiupscale-worker` (read-write on the worker for `AlongsideAsVersion`). |
| **Real-time playback stutters** | Run **Benchmark** in the Dashboard and use a lightweight 2× SPAN / Compact model with a compiled TensorRT engine instead of heavy 4× RRDBNet models. |
| **No NVENC on H100 / A100 / V100 / P100** | Ensure **Allow CPU encoding fallback** is enabled in plugin settings; NVENC availability is probed automatically. |

For full diagnostic steps, see the **[Troubleshooting Guide](docs/troubleshooting.md)**, **[Installation Guide](docs/installation.md)**, **[Models & Licenses Guide](docs/models-and-licenses.md)**, and **[M0 Feasibility Spike Report](docs/spikes/M0-report.md)**.

---

## 🙏 Credits, External Sources & Graphics Attribution

### Inspiration & Upstream Technologies
- **[REAL-Video-Enhancer](https://github.com/TNTwise/REAL-Video-Enhancer)** — Architectural inspiration for Spandrel model loading, TensorRT acceleration, and FFmpeg pipe-based video upscaling.
- **[Spandrel](https://github.com/chaiNNer-org/spandrel)** — Universal PyTorch super-resolution model architecture loader.
- **[Jellyfin](https://github.com/jellyfin/jellyfin)** — Free Software Media System (`12.4+` / `.NET 10` plugin ecosystem).
- **[Jellyfin File Transformation Plugin](https://github.com/IAmParadox27/jellyfin-plugin-file-transformation)** & **[Jellyfin JavaScript Injector](https://github.com/n00bcodr/Jellyfin-JavaScript-Injector)** — Non-destructive Web UI injection hooks.
- **[NVIDIA TensorRT](https://developer.nvidia.com/tensorrt)** & **[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)** — GPU inference acceleration and Docker passthrough.
- **Model Creators:** [Real-ESRGAN (xinntao)](https://github.com/xinntao/Real-ESRGAN), [ModernSpanimation (TNTwise)](https://github.com/TNTwise/Models), [HFA2k & NomosUni SPAN (Phhofm)](https://github.com/Phhofm/models), and [AnimeSharp (Kim2091)](https://huggingface.co/Kim2091/AnimeSharp).

### Visual Assets Attribution
All custom graphics, illustrations, diagrams, and demo animations in this repository were generated by AI and are labeled accordingly:
- [`docs/assets/banner.svg`](docs/assets/banner.svg) — **AI-generated graphic**
- [`docs/assets/architecture-overview.svg`](docs/assets/architecture-overview.svg) — **AI-generated diagram**
- [`docs/assets/upscale-comparison.gif`](docs/assets/upscale-comparison.gif) — **Animated conceptual comparison** (replaces static [`upscale-comparison.png`](docs/assets/upscale-comparison.png); interactive draggable version in [`docs/compare.html`](docs/compare.html))
- [`docs/assets/demo-player-osd.gif`](docs/assets/demo-player-osd.gif) — **AI-generated demo animation**
- [`docs/assets/demo-crash-resume.gif`](docs/assets/demo-crash-resume.gif) — **AI-generated demo animation**
- Inline Mermaid diagrams in this README — **AI-generated diagrams**
- Top status & metadata badges — generated dynamically via [GitHub Actions](https://github.com/Tomajashi/Jellyfin_AIUpscale_Plugin/actions) and [Shields.io](https://shields.io)

---

## 📄 License

Licensed under the **[GNU General Public License v3.0](LICENSE)**. Downloaded third-party AI model weights remain subject to their respective upstream licenses (shown in the Dashboard and listed in [`docs/models-and-licenses.md`](docs/models-and-licenses.md)).
