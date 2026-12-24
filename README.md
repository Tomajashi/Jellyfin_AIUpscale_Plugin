# Jellyfin AI Upscale Plugin (v1.0)

Server-side NVIDIA GPU AI video upscaling for **Jellyfin 12.4+**, inspired by [REAL-Video-Enhancer](https://github.com/TNTwise/REAL-Video-Enhancer) (Spandrel model loading, TensorRT + PyTorch CUDA backends, FFmpeg NVDEC/NVENC pipe pipeline).

## Features

- **Real-time upscaling (all clients + one-click Web OSD toggle):** Upscales low-resolution video on the fly over HLS fMP4 to match the client's fullscreen resolution without downscaling, exposed natively via `AI Upscale (Real-time)` in every Jellyfin client's Version selector and via a one-click **AI Upscale** button in Jellyfin Web/JMP.
- **Pre-upscaling to selectable versions:** Queue pre-upscale jobs with custom target resolution, model, codec, and CQ; outputs save as separate files (`Movie (2020) - AI 1080p.mkv` alongside the original, or into a separate library folder) so users pick *Original* or *AI Upscaled*.
- **Crash-safe resumable chunk cache:** Pre-upscale jobs split on keyframe boundaries with atomic `fsync` manifests, source fingerprinting, and settings-hash validation so server or container restarts resume cleanly from the last verified chunk.
- **Content-aware model recommendation:** Deterministic Jellyfin metadata scoring (genres, AniDB/AniList/MAL/Kitsu IDs, studios, tags, paths) plus an optional visual frame classifier fallback distinguishes animation from live action and selects the best benchmarked model.
- **Broad NVIDIA GPU support (Pascal-era Tesla and newer):** TensorRT is the default backend across both modern GPUs (`:latest`, SM ≥ 7.5, TensorRT 10.x) and legacy datacenter/consumer GPUs (`:legacy`, Pascal Tesla P4/P40/P100, Volta V100, GTX 10-series, TensorRT 8.6.1), with multi-GPU scheduling and automatic CPU encoding fallback on cards without NVENC (such as H100).

## Architecture

Two cooperating services communicating over HTTP/WebSocket on default port **`7865`** (configurable within `1000–7999` via `AIUPSCALE_PORT`):

1. **`Jellyfin.Plugin.AIUpscale`** (C#, `.NET 10`, Jellyfin `12.4+`): Dashboard UI, REST API, SQLite job queue, scheduled reconciliation & cache cleanup tasks, metadata classifier & recommender, `IMediaSourceProvider` + `ILiveStream`, authenticated HLS stream proxy, and embedded Web client UI.
2. **`aiupscale-worker`** (Python, **Docker** with NVIDIA Container Toolkit): GPU inference worker (`Dockerfile.modern` and `Dockerfile.legacy`), multi-GPU VRAM/NVENC scheduler, TensorRT engine cache, resumable chunked batch runner, real-time HLS streamer with GPU priority over batch jobs, and visual frame classifier.

## Documentation

- [Installation Guide (Docker, Plugin Repository, GPU Auto-Detection)](docs/installation.md)
- [Model Catalog, Custom Spandrel Weights & Licensing](docs/models-and-licenses.md)
- [Troubleshooting Guide](docs/troubleshooting.md)
- [Architecture & Feasibility Spike Report (M0)](docs/spikes/M0-report.md)

## Quick Start (Docker)

```bash
# Linux (auto-detects GPU compute capability -> :latest vs :legacy, generates .env on port 7865)
./deploy/detect-gpu-tier.sh
docker compose -f deploy/docker-compose.example.yml --env-file .env up -d
```

```powershell
# Windows (Docker Desktop + NVIDIA GPU)
.\deploy\windows\setup-docker-worker.ps1 -Port 7865 -MediaDir "D:\Media" -StartNow
```

Then install the plugin from `manifest.json` in Jellyfin 12.4 and configure **Worker URL** (`http://aiupscale-worker:7865`) and **Worker API Key** in **Dashboard → Plugins → AI Upscale**.

## Development & Tests

```bash
# Jellyfin Plugin (.NET 10 / Jellyfin 12.4)
dotnet build Jellyfin.Plugin.AIUpscale.sln --configuration Release
dotnet test Jellyfin.Plugin.AIUpscale.sln --configuration Release

# Docker GPU Worker (Python 3.11 / 3.12)
cd worker
pip install -e ".[dev]"
ruff check .
pytest -m "not gpu" -v
```

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
