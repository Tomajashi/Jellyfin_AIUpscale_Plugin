# Installation Guide — Jellyfin AI Upscale Plugin

## Prerequisites

1. **Jellyfin Server 12.4+** (`.NET 10`).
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
3. Open **Catalog → General → AI Upscale**, install the latest `12.4.0.0` build, and restart Jellyfin.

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

---

## Step 5 — Multi-Worker Across Multiple Hosts (Optional)

You can connect multiple GPU workers running on **different machines** (for example, a 24/7 media server with a Tesla P4 plus a gaming PC with an RTX 4090 that is only online part of the day):

### 1. Deploy Standalone Worker on Each Remote GPU Host

- **Linux remote GPU host:**
  ```bash
  ./deploy/detect-gpu-tier.sh --remote
  # Set MEDIA_DIR in .env to your NFS/SMB mount of the Jellyfin media library
  docker compose -f deploy/docker-compose.remote-worker.yml --env-file .env up -d
  ```
- **Windows remote GPU host (Docker Desktop + WSL2 GPU):**
  ```powershell
  .\deploy\windows\setup-docker-worker.ps1 -Remote -Port 7865 -MediaDir "Z:\Media" -StartNow
  ```

> **Firewall & Network:** Bind `AIUPSCALE_BIND_IP` to the host's LAN/Tailscale/WireGuard IP (or `0.0.0.0` on a trusted private network) and allow inbound TCP port `7865` from the Jellyfin server IP.

### 2. Register Remote Hosts in Jellyfin

1. Open **Dashboard → Plugins → AI Upscale → Connection → Multi-Worker GPU Pool (Multi-Host)**.
2. Click **Add to Pool** on your primary worker (if you want to keep using it alongside remote hosts), then click **+ Add Worker Host** for each additional machine.
3. Fill in:
   - **Worker Name** (e.g., `Gaming PC (RTX 4090)`)
   - **Worker URL** (e.g., `http://192.168.1.50:7865`)
   - **Worker API Key** (that host's `AIUPSCALE_API_KEY`; leave blank if all hosts share the Primary API Key)
   - **Priority** (`0` = highest preference) and **Max Concurrent Batch Jobs** (typically `1` per GPU on that host)
   - **Roles** (`Allow Real-Time Playback`, `Allow Batch Pre-Upscaling`)
   - **Path Mappings** (optional): Only needed if the remote host mounts media at a different path than Jellyfin — for example `/media` → `/mnt/nas/media` or `/media` → `Z:\Media`. Make sure the mapped root is listed in `AIUPSCALE_ALLOWED_MEDIA_ROOTS` on the remote worker.
4. Click **Test Connection & Auth** to verify reachability, API key authentication, and GPU detection, then click **Save Worker Host**.

### 3. Install Models & TensorRT Engines Per Host

Because TensorRT engines are compiled for each host's exact GPU architecture and runtime tier (`:latest` vs `:legacy`), open the **Models** tab, pick a host from the **Target Worker** dropdown (or click **Install All** to download weights onto every online host), and click **Build TRT** / **Benchmark** for each host.

### How Multi-Host Routing & Queue Splitting Work

- **Real-time playback & Real-Time Only lock:** Routes to the lowest-latency online host with `Allow Real-Time Playback` enabled, automatically failing over to the next online host if one is busy or unreachable. All HLS segments, seeks, and stops stay pinned to the exact host running that session. Click **Lock RT Only** on any host (or choose **Real-Time Only — Block Batch Queue** in the host editor) to permanently prevent batch queue jobs from running on that GPU.
- **Splitting batch queue work across hosts:** Choose a **Queue Work Splitting Strategy** (`Split Evenly`, `Split Round-Robin`, `Split Weighted by Capacity`, `Priority Spillover`, or `Single Batch Host`) in the **Connection** or **Queue** tab, click **Split Queue Across Workers** to visibly divide queued items across all online batch hosts, or assign individual queued items to a specific batch host directly in the **Queue** or **Scanner** tab. Real-time-only hosts are strictly excluded from batch splitting and assignment.

