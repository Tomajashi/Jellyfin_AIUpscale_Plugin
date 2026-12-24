# Installation Guide — Jellyfin AI Upscale Plugin

## Prerequisites

1. **Jellyfin Server 10.11+** (`.NET 9`).
2. **Docker + NVIDIA Container Toolkit** on the machine hosting your NVIDIA GPU (either the same machine as Jellyfin or a dedicated GPU host on your LAN).
3. **NVIDIA GPU (Pascal-era Tesla and newer):**
   - **Modern image (`:latest`):** Turing (Tesla T4, RTX 20), Ampere (A10/A40/A100, RTX 30), Ada (L4/L40, RTX 40), Hopper (H100\*), Blackwell (RTX 50) — requires CUDA 12.8+ NVIDIA driver branch.
   - **Legacy image (`:legacy`):** Pascal (Tesla P4, P40, P100, GTX 10xx, Quadro P) and Volta (Tesla V100) — requires CUDA 12.6+ NVIDIA driver branch.
   - \* GPUs without NVENC (such as H100) automatically fall back to CPU encoding (`libx264`/`libx265`/`libsvtav1`).

---

## Step 1 — Deploy the Dockerized GPU Worker (Port `7865`)

The plugin communicates with the worker container over HTTP/WebSocket on default port **`7865`** (configurable within `1000–7999` via `AIUPSCALE_PORT`).

### Automatic GPU Tier Detection

- **Linux:**
  ```bash
  chmod +x deploy/detect-gpu-tier.sh
  ./deploy/detect-gpu-tier.sh
  docker compose -f deploy/docker-compose.example.yml --env-file .env up -d
  ```
- **Windows (Docker Desktop with WSL2 GPU backend):**
  ```powershell
  .\deploy\windows\setup-docker-worker.ps1 -Port 7865 -MediaDir "D:\Media" -StartNow
  ```

### Matching Media Volume Mounts

Mount your media directories at the **exact same container paths** inside both `jellyfin` and `aiupscale-worker` (for example `- /srv/media:/media`). If you use `OutputMode = AlongsideAsVersion` (default), mount `/media` read-write on `aiupscale-worker` so pre-upscaled versions (`Movie (2020) - AI 1080p.mkv`) can be saved alongside the original file.

---

## Step 2 — Install the Jellyfin Plugin

1. Open **Jellyfin Dashboard → Plugins → Repositories** and click **+**.
2. Add:
   - **Repository Name:** `AI Upscale`
   - **Repository URL:** `https://raw.githubusercontent.com/Tomajashi/Jellyfin_AIUpscale_Plugin/main/manifest.json`
3. Open **Catalog → General → AI Upscale**, install the latest `10.11.0.0` build, and restart Jellyfin.

---

## Step 3 — Configure Plugin & Install Models

1. Open **Dashboard → Plugins → AI Upscale**.
2. Set:
   - **Worker URL:** `http://aiupscale-worker:7865` (same Docker network) or `http://<gpu-host-ip>:7865`
   - **Worker API Key:** the `AIUPSCALE_API_KEY` from `.env`
3. Click **Save**, then click **Test Connection & Refresh Hardware**.
   - Verify your NVIDIA GPU appears with status **Compatible**. If a Pascal/Volta card runs on `:latest`, the dashboard displays a warning instructing you to switch to `:legacy`.
4. Under **Model Catalog & TensorRT Engines**:
   - Review each model's license (non-commercial models are clearly badged).
   - Click **Install**, then **Build TRT** (compiles and caches the TensorRT engine for your exact GPU), then **Benchmark** so the player knows which models sustain `≥ 1.15×` source FPS in real time.

---

## Step 4 — Optional Web Player Button Injection

- **All clients (Web, Android, Android TV, JMP):** Real-time upscaling works out of the box via the native **Version** selector (`AI Upscale (Real-time 1080p)`).
- **One-click Web Player OSD Toggle & "AI Upscale…" Item Dialog:**
  - Install the community **File Transformation** plugin and restart Jellyfin — AI Upscale registers automatically.
  - Alternatively, paste the snippet shown on the AI Upscale Dashboard page into the **JavaScript Injector** plugin.
