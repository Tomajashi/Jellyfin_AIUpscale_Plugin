# Jellyfin AI Upscale Plugin

Server-side NVIDIA GPU AI video upscaling for **Jellyfin 10.11+**, inspired by [REAL-Video-Enhancer](https://github.com/TNTwise/REAL-Video-Enhancer) (Spandrel model loading, TensorRT + PyTorch CUDA backends, FFmpeg NVDEC/NVENC pipe pipeline).

## Features

- **Real-time upscaling:** Upscale low-resolution video on the fly to match the client's fullscreen resolution, selectable directly from the Jellyfin media player and version selector.
- **Pre-upscaling to selectable versions:** Queue pre-upscale jobs with custom target resolution, model, codec, and quality; outputs are saved as separate files (`Original` vs. `AI 1080p` / `AI 2160p`).
- **Crash-safe chunk cache:** Pre-upscale work is split into keyframe-aligned chunks with atomic manifests so server or container restarts resume from the last completed chunk.
- **Content-aware model recommendation:** Uses Jellyfin metadata (genres, AniDB/AniList/MAL/Kitsu IDs, studios, tags, library names) — plus an optional visual frame check — to distinguish animation from live action and recommend the optimal model.
- **Broad NVIDIA GPU support (Pascal-era Tesla and newer):** TensorRT is the default backend across both modern GPUs (Turing/Ampere/Ada/Hopper/Blackwell via `latest`) and legacy datacenter/consumer GPUs (Pascal Tesla P4/P40/P100, Volta V100, GTX 10-series via `legacy`).

## Architecture

The solution consists of two cooperating components communicating over HTTP/WebSocket on default port **`7865`** (configurable within `1000–7999` via `AIUPSCALE_PORT`):

1. **`Jellyfin.Plugin.AIUpscale`** (C#, `.NET 9`, Jellyfin `10.11+`): Dashboard configuration UI, REST API, SQLite job queue, metadata classifier & model recommender, `IMediaSourceProvider` real-time integration, and web player UI injection.
2. **`aiupscale-worker`** (Python, **Docker** with NVIDIA Container Toolkit): GPU inference service (`Dockerfile.modern` for SM ≥ 7.5 with TensorRT 10.x; `Dockerfile.legacy` for SM 6.0/6.1/7.0 with TensorRT 8.6).

## GPU Support Matrix

| Runtime Tag | Architectures | Compute Capability | TensorRT | Default Precision |
|---|---|---|---|---|
| `latest` (modern) | Turing (T4, RTX 20), Ampere (A10/A40/A100, RTX 30), Ada (L4/L40, RTX 40), Hopper (H100*), Blackwell (RTX 50) | ≥ 7.5 | 10.x | FP16 (Tensor Cores) |
| `legacy` | Volta (Tesla V100), Pascal GP100 (Tesla P100) | 7.0, 6.0 | 8.6 | FP16 |
| `legacy` | Pascal GP102/104 (Tesla P4/P40, GTX 10xx, Quadro P) | 6.1 | 8.6 | FP32 |

\* GPUs without NVENC (such as H100) automatically fall back to CPU encoding (`libx264`/`libx265`/`libsvtav1`).

## Quick Start (Docker)

See [`deploy/docker-compose.example.yml`](deploy/docker-compose.example.yml):

```bash
cp deploy/docker-compose.example.yml docker-compose.yml
# Adjust media paths, API key, and image tag (latest vs. legacy)
docker compose up -d
```

Then configure the plugin in **Jellyfin Dashboard → Plugins → AI Upscale** with:
- **Worker URL:** `http://aiupscale-worker:7865` (same Docker network) or `http://<gpu-host>:7865`
- **Worker API Key:** matching `AIUPSCALE_API_KEY`

## Development

### Plugin (.NET 9)

```bash
dotnet build Jellyfin.Plugin.AIUpscale.sln
dotnet test Jellyfin.Plugin.AIUpscale.sln
```

### Worker (Python 3.10+)

```bash
cd worker
pip install -e ".[dev]"
ruff check .
pytest
```

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
