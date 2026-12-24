# aiupscale-worker

Dockerized NVIDIA GPU inference service for the **Jellyfin AI Upscale** plugin.

## Communication

The worker runs as a Docker container and exposes an HTTP + WebSocket API on port **`7865`** (configurable within `1000–7999` via `AIUPSCALE_PORT`). All endpoints except `/health` require `X-API-Key` (or `Authorization: Bearer`) when `AIUPSCALE_API_KEY` is set.

## Runtime Tiers

| Image / Dockerfile | Target GPUs | Compute Capability | CUDA | TensorRT | Python |
|---|---|---|---|---|---|
| `docker/Dockerfile.modern` | Turing, Ampere, Ada, Hopper, Blackwell | SM ≥ 7.5 | 12.8 | 10.x | 3.12 |
| `docker/Dockerfile.legacy` | Pascal (Tesla P4/P40/P100, GTX 10), Volta (Tesla V100) | SM 6.0, 6.1, 7.0 | 12.6 | 8.6.1 | 3.11 |

## Local Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
aiupscale-worker serve --port 7865
```
