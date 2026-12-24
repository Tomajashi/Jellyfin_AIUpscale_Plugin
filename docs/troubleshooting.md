# Troubleshooting Guide — Jellyfin AI Upscale

## 1. Plugin reports "Worker unreachable"
- **Same Docker Compose stack:** Verify both `jellyfin` and `aiupscale-worker` share the same Docker network (`jellyfin_net`) and that **Worker URL** is `http://aiupscale-worker:7865` (matching `AIUPSCALE_PORT`).
- **Separate GPU server:** Ensure port **`7865`** (or your custom port in `1000–7999`) is mapped (`-p 7865:7865`) and permitted through your host firewall.
- **API key mismatch:** `WorkerApiKey` in Jellyfin Dashboard must exactly match `AIUPSCALE_API_KEY` on the worker container. `/health` responds `200 OK` without auth; `/gpu`, `/models`, `/jobs`, and `/sessions` return `401 Unauthorized` on mismatch.

## 2. "Tier mismatch!" warning for Pascal / Volta GPUs (Tesla P4, P40, P100, V100, GTX 10xx)
- TensorRT 10.5+ and PyTorch CUDA 12.8+ wheels dropped SM 6.0, 6.1, and 7.0 support.
- Switch your Docker Compose image tag to **`legacy`** (`Dockerfile.legacy`: CUDA 12.6, Python 3.11, TensorRT 8.6.1.post1, PyTorch 2.6 cu126).
- On **Tesla P4 / P40 / GTX 10xx (SM 6.1)**, keep **Precision** on `Auto` (automatically selects **FP32** because GP102/GP104 FP16 throughput is 1/64 rate) and note that HEVC NVENC B-frames are automatically disabled (`-bf 0`).

## 3. Hopper (H100) or Datacenter GPU without NVENC
- GPUs without hardware video encoding blocks (`H100`, `A100`, `P100`, `V100`) are detected automatically via live FFmpeg NVENC probing.
- Ensure **Allow CPU encoding fallback** is checked in plugin settings so encoding falls back cleanly to `libx264` / `libx265` / `libsvtav1`.

## 4. "Source video file not found" when starting a job or real-time session
- The Jellyfin container and `aiupscale-worker` container **must mount your media libraries at identical container paths** (for example, both mount `/mnt/nas/media:/media`).
- For `OutputMode = AlongsideAsVersion`, ensure `/media` is mounted **read-write** on `aiupscale-worker`.

## 5. Pre-upscale job interrupted after container or server restart
- Crash-safe chunk caching saves each verified chunk atomically under `/aiupscale-cache/<jobId>/manifest.json`.
- On restart, the worker marks unfinished jobs as `interrupted` and cleans orphaned `.part` files; Jellyfin's **Process AI Upscale Queue** scheduled task automatically resumes from the first incomplete chunk without re-encoding completed chunks.
- If the source file itself changed (size, mtime, or partial SHA256), or job settings changed, the stale cache is invalidated automatically to prevent mixing mismatched chunks.

## 6. Real-time upscaling stutters or drops frames
- Run **Benchmark** on each installed model in **Dashboard → Plugins → AI Upscale**. Real-time mode only recommends models sustaining **`≥ 1.15×` source FPS** (e.g., ≥ 27.6 FPS for 24 FPS video).
- Heavy 4× RRDBNet models (`Real-ESRGAN x4plus`, `4x AnimeSharp`) are designed for **pre-upscaling**, not real-time playback. Use lightweight 2× SPAN / Compact models with a compiled TensorRT engine for real-time mode.
- On multi-GPU servers, dedicate a GPU to real-time sessions via **Dedicated Real-Time GPU Index** so batch jobs stay isolated on other GPUs.

## 7. Web player OSD toggle button does not appear
- Real-time upscaling is always available on every Jellyfin client (Web, Android, Android TV, JMP) via the native **Version** selector (`AI Upscale (Real-time)`).
- To enable the one-click player OSD button and item-page **"AI Upscale…"** modal in Jellyfin Web:
  - Install the community **File Transformation** plugin and restart Jellyfin, **or**
  - Copy the `<link>` + `<script>` snippet shown on the AI Upscale settings page into the **JavaScript Injector** plugin.
