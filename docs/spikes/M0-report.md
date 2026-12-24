# Milestone 0 — Architecture & Feasibility Spike Report

## Summary

Milestone 0 verified the core integration contracts, runtime pinning, and container networking architecture for **Jellyfin AI Upscale**:

| Spike | Target | Decision |
|---|---|---|
| **A. Real-time playback source** | `IMediaSourceProvider` + `RequiresOpening` on Jellyfin 10.11 | **Proceed with dual path:** implement `IMediaSourceProvider` (`UpscaleMediaSourceProvider`) for universal client compatibility (Version selector on Web/Android/TV), backed by a plugin-proxied HLS endpoint (`/AIUpscale/Stream/{sessionId}/{file}`) that also serves as the direct fallback for the injected Web player button. |
| **B. Web client UI injection** | `Jellyfin.Plugin.FileTransformation` reflection hook | **Confirmed viable:** `FileTransformationRegistration` (`IHostedService`) discovers `Jellyfin.Plugin.FileTransformation.PluginInterface.RegisterTransformation(JObject)` across `AssemblyLoadContext.All`, passing an `index.html` regex callback (`IndexHtmlTransformer.TransformIndexHtml`). Graceful no-op + manual JavaScript Injector fallback when absent. |
| **C. TensorRT two-tier GPU runtimes** | Pascal-era Tesla (P4/P40/P100) through Blackwell | **Two Docker images from one codebase:** `Dockerfile.modern` (CUDA 12.8, Python 3.12, TensorRT 10.x, PyTorch cu128 for SM ≥ 7.5) and `Dockerfile.legacy` (CUDA 12.6, Python 3.11, TensorRT 8.6.1.post1, PyTorch 2.6 cu126 for SM 6.0/6.1/7.0). |
| **D. Dockerized worker communication** | Container-to-container / host HTTP+WS | **Default port `7865`** (enforced within `1000–7999` via `AIUPSCALE_PORT`). Shared `X-API-Key` authentication; media and chunk-cache volumes mounted at identical paths between Jellyfin and worker containers. |

---

## Spike A: `IMediaSourceProvider` & `ILiveStream` on Jellyfin 10.11

- Compiled directly against `Jellyfin.Controller` `10.11.0` and `Jellyfin.Model` `10.11.0` targeting `net9.0`.
- `IMediaSourceProvider` in `MediaBrowser.Controller.Library` exposes:
  - `Task<IEnumerable<MediaSourceInfo>> GetMediaSources(BaseItem item, CancellationToken cancellationToken)`
  - `Task<ILiveStream> OpenMediaSource(string openToken, List<ILiveStream> currentLiveStreams, CancellationToken cancellationToken)`
- **Risk mitigation:** Some Jellyfin clients treat `RequiresOpening = true` media sources differently for VOD vs. Live TV items (particularly around seeking). Therefore, Milestone 5 implements:
  1. `UpscaleMediaSourceProvider` + `UpscaleLiveStream` so native clients (Android, Android TV, Swiftfin, Jellyfin Media Player) can pick **"AI Upscale (Real-time)"** directly from the version picker.
  2. A plugin-hosted authenticated HLS proxy (`/AIUpscale/Stream/{sessionId}/index.m3u8` and segments) plus explicit `/AIUpscale/Sessions/{id}/Seek` so the injected web OSD toggle controls seeking deterministically without relying on client-specific `ILiveStream` seek behavior.

---

## Spike B: Web Client Injection via File Transformation

- Verified compile-time & unit-test behavior of `FileTransformationRegistration` and `IndexHtmlTransformer`:
  - Jellyfin 10.11 no longer ships `Newtonsoft.Json` via `Jellyfin.Controller` (migrated to `System.Text.Json`), while `Jellyfin.Plugin.FileTransformation` uses `JObject` or `PatchRequestPayload` inside its own `AssemblyLoadContext`.
  - `FileTransformationRegistration` avoids both a hard `Newtonsoft.Json` dependency and cross-load-context type identity mismatches by constructing the registration payload via reflection on `RegisterTransformation`'s parameter type (`Parse(string)` / `JsonSerializer.Deserialize`), and `IndexHtmlTransformer.TransformIndexHtml(object? payload)` extracts `contents` from POCOs, `JObject` string indexers, dictionaries, or `JsonElement`.
  - `InjectScriptTag` idempotently inserts `<script defer src="/AIUpscale/Web/aiupscale.js" data-aiupscale-client="true"></script>` before `</body>`.
  - If `Jellyfin.Plugin.FileTransformation` is not installed, registration logs an informational message and leaves `IsRegistered = false` so the admin page can display a copy-paste snippet for the JavaScript Injector plugin.

---

## Spike C & D: TensorRT Two-Tier Matrix & Real-Time Feasibility

### Why Python 3.11 is pinned on `legacy`
NVIDIA's final TensorRT release supporting Pascal GPUs (`sm_60`, `sm_61`) is **`tensorrt==8.6.1.post1`**. Official PyPI wheels exist for `cp310` and `cp311`, **not** `cp312`. Therefore:
- **`worker:legacy` (`Dockerfile.legacy`):** Ubuntu 22.04 + CUDA 12.6 + **Python 3.11** + `torch==2.6.0+cu126` + `tensorrt==8.6.1.post1`.
- **`worker:modern` (`Dockerfile.modern`):** Ubuntu 24.04 + CUDA 12.8 + **Python 3.12** + `torch>=2.7+cu128` + `tensorrt>=10.7,<11`.

### API differences abstracted in Milestone 1 (`tensorrt_backend.py`)
- **TensorRT 8.6 (`legacy`):** Legacy binding index API (`get_binding_name`, `set_binding_shape`, `execute_async_v2`) + `builder_config.max_workspace_size` / `set_memory_pool_limit`.
- **TensorRT 10.x (`modern`):** Named I/O tensor API (`get_tensor_name`, `set_input_shape`, `set_tensor_address`, `execute_async_v3`) + `set_memory_pool_limit`.
- ONNX export uses opset 17 across both tiers for consistent Spandrel architecture compatibility (SPAN, SRVGGNetCompact, RRDBNet/ESRGAN).

### Precision & Encoder Matrix

| GPU Class | Compute Cap | Precision | NVENC | Real-time Model Target |
|---|---|---|---|---|
| Turing / Ampere / Ada / Blackwell (T4, A10, L4, RTX 20–50) | ≥ 7.5 | FP16 (Tensor Cores) | H.264, HEVC (AV1 on Ada+) | 2× SPAN / Compact at 480p–720p → 1080p+ (≥ 1.15× source FPS) |
| Hopper (H100) | 9.0 | FP16 / BF16 | None → CPU fallback (`libx264`/`libx265`) | Pre-upscale + CPU-encoded real-time |
| Volta (Tesla V100) | 7.0 | FP16 (Tensor Cores) | H.264, HEVC | 2× SPAN / Compact at 480p–720p |
| Pascal GP100 (Tesla P100) | 6.0 | FP16 (native 2:1) | H.264, HEVC | 2× Compact / SPAN at 480p–576p |
| Pascal GP102/104 (Tesla P4/P40, GTX 10xx) | 6.1 | **FP32** (FP16 is 1/64 rate) | H.264, HEVC (no HEVC B-frames) | Compact / SUC at SD; primarily pre-upscaling |

Because real-time throughput depends on exact GPU SKU, clocks, and resolution, Milestone 1 implements an on-device `/benchmark/{modelId}` endpoint; real-time playback only exposes models measuring at least **1.15× source FPS** on the active GPU.

---

## Container Networking & Port Allocation

- Default worker port: **`7865`** (explicitly validated within `1000–7999` in `WorkerSettings` and `PluginConfiguration`).
- `deploy/docker-compose.example.yml` joins `jellyfin` and `aiupscale-worker` on a shared bridge network (`http://aiupscale-worker:7865`) and mounts `/media` and `/aiupscale-cache` at matching paths in both containers.
- Jellyfin clients **never** connect directly to the worker port; all playback streams, job controls, and status queries traverse Jellyfin's authenticated REST API.
