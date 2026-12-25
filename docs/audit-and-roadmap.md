# Codebase Audit, Remediation Plan & Feature Roadmap

Comprehensive security audit, bug/performance remediation plan, and feature roadmap for **Jellyfin AI Upscale** (`Jellyfin.Plugin.AIUpscale` + `aiupscale-worker`).

---

## Executive Summary & Phased Execution Plan

| Phase | Focus | Priority | Key Outcomes |
|---|---|---|---|
| **Phase 1** | **Security & Access-Control Hardening** | **P0 (Immediate)** | Enforce Jellyfin item/library ACLs & per-user session isolation, fix ASP.NET middleware auth ordering, pin all model SHA256 hashes, fail closed on missing worker API key, lock down path traversal & non-root Docker execution. |
| **Phase 2** | **Plumbing, Multi-GPU & Pipeline Performance** | **P1 (High)** | Wire `MultiGpuScheduler` into batch/real-time managers, move post-upscale frame resize onto CUDA, enable NVDEC hardware decode with fallback, throttle real-time HLS lookahead, and subscribe C# `JobManager` to `WS /events` with targeted folder refreshes. |
| **Phase 3** | **Media Fidelity, CI/CD Release & Hygiene** | **P2 (Medium)** | Publish GitHub Releases + valid `manifest.json` MD5s + versioned Docker tags, fix daily `CacheCleanupTask` re-delete loop, add per-model install/TRT build locks, preserve BT.709/BT.601 color metadata, VFR sync, 5.1/7.1 multi-audio tracks, and Japanese audio language detection. |
| **Phase 4** | **New Feature Roadmap** | **P3 (Enhancements)** | DVD deinterlacing/IVTC pre-filter, instant before/after frame preview modal, automated library watch rules + off-peak schedules, 10-bit Main10/HDR10 pipeline, disk-space circuit breakers, and multi-worker GPU pools. |

### Baseline Strengths Verified During Audit
- **SQLite Persistence (`JobStore.cs`):** All queries are parameterized (no SQL injection).
- **Subprocess Execution (`decoder.py`, `encoder.py`, `finalize.py`, `hls_session.py`):** All `ffmpeg`/`ffprobe` invocations pass argument lists with `shell=False` (no OS shell command injection).
- **Frontend DOM Rendering (`configPage.js`, `aiupscale.js`):** Dynamic values interpolated into `.innerHTML` are consistently wrapped in `escapeHtml()` (no DOM XSS).
- **Secret Comparisons & Crash Recovery (`RealtimeSessionManager.cs`, `auth.py`, `manifest.py`):** Constant-time token checks (`FixedTimeEquals` / `secrets.compare_digest`) and `fsync` + atomic `os.replace` manifests are already in place.

---

## Phase 1 — Security Remediation Plan (`P0`)

### 1.1 Enforce Jellyfin Item Visibility, Parental Controls & Session Ownership (V1)

**Affected Files:**
- `src/Jellyfin.Plugin.AIUpscale/Api/AIUpscaleController.cs`
- `src/Jellyfin.Plugin.AIUpscale/Library/MediaScanner.cs`
- `src/Jellyfin.Plugin.AIUpscale/Sessions/RealtimeSessionManager.cs`

**Problem:**
1. `POST /AIUpscale/Sessions`, `POST /AIUpscale/Playback/Switch`, and `GET /AIUpscale/Recommend/{itemId}` look up items via `_libraryManager.GetItemById(itemId)` without verifying `item.IsVisible(user)`—allowing restricted or child profiles to stream items from unauthorized libraries.
2. `GET /AIUpscale/Scanner` and `GET /AIUpscale/Jobs` only require `[Authorize]` and return every media item title and host filesystem `Path` across the entire server. `GET /AIUpscale/Status` exposes `WorkerUrl` and raw `WorkerError` to non-admins.
3. `GET /AIUpscale/Sessions` returns all users' `RealtimeSessionRecord` entries including `StreamToken` and `PlaylistUrl`. `Seek`, `DELETE /Sessions/{id}`, `GET /Stream/{sessionId}/{file}`, and `GET /Stream/{sessionId}/Subtitles/...` accept any authenticated user (`User.Identity?.IsAuthenticated == true`) without verifying `record.UserId == callerUserId`.

**Action Plan:**
- [x] Inject `IUserManager` into `AIUpscaleController`; resolve the caller's Jellyfin `User` entity and verify `item.IsVisible(user)` (returning `404 NotFound` or `403 Forbid` when hidden) in `RecommendModel`, `CreateJob`, `BulkEnqueueFromScanner`, `StartRealtimeSession`, and `SwitchRealtimePlayback`.
- [x] Add `[Authorize(Policy = "RequiresElevation")]` to `GET /AIUpscale/Scanner` (or scope `InternalItemsQuery` to `User = callerUser` and strip filesystem `Path` for non-admins).
- [x] Redact `WorkerUrl` and `WorkerError` in `GET /AIUpscale/Status` when `!isAdmin`.
- [x] Filter `GET /AIUpscale/Jobs` and `GET /AIUpscale/Sessions` to only the caller's own records unless `isAdmin`, and redact `SourcePath`/`OutputPath` for non-admins.
- [x] Add `[JsonIgnore]` to `RealtimeSessionRecord.StreamToken` (only return `PlaylistUrl` in the direct start/switch response DTO to the owning user).
- [x] Require `(User.Identity?.IsAuthenticated == true && (record.UserId == callerUserId || isAdmin)) || _sessionManager.ValidateStreamToken(sessionId, st)` on `ProxyRealtimeStream` and `GetRealtimeSubtitles`, and enforce ownership on `SeekRealtimeSession` and `StopRealtimeSession`.
- [x] Add controller authorization unit tests covering non-admin, cross-user, and parental-restricted item scenarios.

---

### 1.2 Fix ASP.NET Middleware Authentication Ordering & Cross-User `PlaybackInfo` Collisions (V2)

**Affected Files:**
- `src/Jellyfin.Plugin.AIUpscale/Injection/WebClientInjectionMiddleware.cs`
- `src/Jellyfin.Plugin.AIUpscale/Sessions/RealtimeSessionManager.cs`
- `src/Jellyfin.Plugin.AIUpscale/MediaSources/UpscaleMediaSourceProvider.cs`

**Problem:**
- `WebClientInjectionStartupFilter` inserts `WebClientInjectionMiddleware` *before* `next(app)`, so `InvokeAsync` runs before Jellyfin's authentication middleware populates `context.User`.
- `ResolveUserId` sees an unauthenticated `context.User`, falls back to an unverified `?userId=` query parameter, or returns `null` when `UserId` is in the POST JSON body.
- `RealtimeSessionManager.GetActiveSessionForItem(itemId, userId)` matches *any* user's active session whenever `!userId.HasValue`, `userId == Guid.Empty`, or `s.UserId == Guid.Empty`, routing User B's `PlaybackInfo` into User A's live HLS stream and leaking User A's `StreamToken`.

**Action Plan:**
- [x] In `WebClientInjectionMiddleware.InvokeAsync`, when `TryExtractPlaybackInfoItemId` matches, capture the response buffer and execute `await _next(context)` **first** so Jellyfin authenticates and authorizes the request.
- [x] After `_next(context)` returns `200 OK`, read the verified caller `Guid` strictly from authenticated `context.User` claims (`Jellyfin-UserId` / `ClaimTypes.NameIdentifier`)—remove the unauthenticated `Request.Query["userId"]` fallback.
- [x] Tighten `RealtimeSessionManager.GetActiveSessionForItem(Guid itemId, Guid userId)` (and `StopSessionsForItemAsync` / `HandlePlaybackStoppedAsync`) to require a non-empty `userId` and strict `s.UserId == userId` matching.
- [x] In `UpscaleMediaSourceProvider.OpenMediaSource`, resolve the authenticated user from `IHttpContextAccessor.HttpContext?.User` when `pending?.UserId` is absent so sessions are never stored with `UserId = Guid.Empty`.

---

### 1.3 Pin All Catalog Model SHA256 Checksums & Enforce Integrity Verification (V3)

**Affected Files:**
- `worker/aiupscale_worker/models/models.json`
- `worker/aiupscale_worker/models/downloader.py`
- `worker/aiupscale_worker/models/registry.py`

**Problem:**
- All 8 downloadable `.pth` models in `models.json` currently have `"sha256": null`, causing `downloader.py` to skip SHA256 verification despite UI and documentation claims.
- `4x_animesharp` references a mutable Hugging Face `main` branch URL (`.../resolve/main/4x-AnimeSharp.pth`), and `downloader.py` has no download byte limit.

**Action Plan:**
- [x] Compute and pin the exact 64-character SHA256 digests for all 8 built-in models in `models.json`.
- [x] Pin `4x_animesharp` (and any future Hugging Face URLs) to an immutable commit revision hash instead of `/resolve/main/`.
- [x] Update `download_model()` in `downloader.py` to require a non-empty `spec.sha256` by default (`allow_unverified: bool = False`, enabled only for explicit admin entries in `custom_models.json` with `allow_unverified: true`).
- [x] Enforce a `max_bytes` ceiling (e.g., `512 MB` default, configurable) during streaming downloads in `downloader.py`.
- [x] Prefer `.safetensors` upstream weights over pickle-based `.pth` archives wherever upstream releases provide them.

---

### 1.4 Fail Closed on Missing/Default Worker API Key & Harden Network Binding (V4)

**Affected Files:**
- `worker/aiupscale_worker/config.py`
- `worker/aiupscale_worker/auth.py`
- `worker/aiupscale_worker/main.py`
- `deploy/docker-compose.example.yml`

**Problem:**
- When `AIUPSCALE_API_KEY` is empty, `verify_api_key` and `WS /events` allow all requests without authentication while listening on `0.0.0.0:7865`.
- `deploy/docker-compose.example.yml` provides a static fallback secret (`change-me-to-a-long-random-secret`) and binds `0.0.0.0:7865` on the host even when co-located on `jellyfin_net`.

**Action Plan:**
- [x] Add `allow_insecure_no_auth: bool = False` (`AIUPSCALE_ALLOW_INSECURE_NO_AUTH`) to `WorkerSettings`.
- [x] Validate at server startup (`serve` command and `verify_api_key`) that `api_key` is non-empty, at least 16 characters, and not equal to `change-me-to-a-long-random-secret` or `replace-with-long-random-key` unless `allow_insecure_no_auth` is `True`.
- [x] Change `deploy/docker-compose.example.yml` to use `${AIUPSCALE_API_KEY:?Set AIUPSCALE_API_KEY in .env (run deploy/detect-gpu-tier.sh)}` and bind `127.0.0.1:${AIUPSCALE_PORT:-7865}:${AIUPSCALE_PORT:-7865}` by default (with a comment showing how to expose to LAN IP when using a remote GPU server).

---

### 1.5 Lock Down `OutputFolder` Overrides, `job_id` Traversal & Allowed Media Roots (V5)

**Affected Files:**
- `src/Jellyfin.Plugin.AIUpscale/Jobs/JobManager.cs`
- `src/Jellyfin.Plugin.AIUpscale/Library/OutputPathResolver.cs`
- `worker/aiupscale_worker/batch/job_runner.py`
- `worker/aiupscale_worker/config.py`
- `worker/aiupscale_worker/pipeline/encoder.py`

**Action Plan:**
- [x] Remove `OutputFolder` and `NamingTemplate` from client-facing `EnqueueJobRequest` (or restrict overrides strictly to administrators); always resolve `OutputFolder` from server-side `PluginConfiguration`.
- [x] Validate `job_id` against `^[A-Za-z0-9_-]{1,64}$` in `CreateJobRequest`, `BatchJobManager.job_dir()`, and `CacheCleanupTask.cs`, and assert `resolved_dir.is_relative_to(cache_dir.resolve())` before any read/write/`rmtree`.
- [x] Add `allowed_media_roots: list[Path]` (`AIUPSCALE_ALLOWED_MEDIA_ROOTS`, defaulting to `["/media"]` in Docker) in `WorkerSettings`, verifying `source_path` and `output_path` resolve inside an allowed root on `POST /jobs`, `POST /sessions`, and `POST /classify/visual`.
- [x] Validate `codec` and `preset` in `JobSettings` and `RealtimeSessionRequest` using strict Pydantic `Literal[...]` allow-lists.

---

### 1.6 Non-Root Worker Container & Safe GitHub Actions Inputs (V6)

**Affected Files:**
- `worker/docker/Dockerfile.modern`
- `worker/docker/Dockerfile.legacy`
- `.github/workflows/release.yml`

**Action Plan:**
- [x] Create a non-root user/group (e.g., `uid=1000` `aiupscale` with optional `PUID`/`PGID` entrypoint support and `video`/`render` supplementary groups) in both `Dockerfile.modern` and `Dockerfile.legacy` so FFmpeg/FastAPI do not run as `root` and pre-upscaled `.mkv` files match host NAS permissions.
- [x] In `.github/workflows/release.yml`, pass `github.event.inputs.version` and step outputs via `env:` blocks instead of direct `${{ ... }}` interpolation inside `bash` and inline `python3`, and validate `$INPUT_VERSION` against `^[0-9]+\.[0-9]+\.[0-9]+$`.

---

## Phase 2 — Core Plumbing, Multi-GPU & Pipeline Performance (`P1`)

### 2.1 Wire Up `MultiGpuScheduler` & Align Plugin/Worker Configuration (B1)

**Affected Files:**
- `worker/aiupscale_worker/main.py`
- `worker/aiupscale_worker/batch/job_runner.py`
- `worker/aiupscale_worker/realtime/session_manager.py`
- `worker/aiupscale_worker/config.py`
- `src/Jellyfin.Plugin.AIUpscale/Configuration/configPage.html`
- `src/Jellyfin.Plugin.AIUpscale/Configuration/configPage.js`

**Action Plan:**
- [x] Pass `gpu_scheduler: MultiGpuScheduler` into `BatchJobManager` and `RealtimeSessionManager`; acquire a `GpuLease` (`kind="batch"` / `kind="realtime"`) before loading models and release it in `finally:` / `stop()`.
- [x] Scope real-time preemption **per GPU**: only pause active batch jobs running on the *same* `gpu_index` selected for the real-time session so batch jobs on secondary GPUs continue uninterrupted.
- [x] Add `AIUPSCALE_MAX_SESSIONS` (default `4` or dynamically passed/synced) to `WorkerSettings` so setting `MaxRealtimeSessions > 2` in the Jellyfin Dashboard is honored by the worker.
- [x] Add UI controls for `GpuIndices` (enabled GPU checkboxes/list) in `configPage.html` / `configPage.js`, and remove unused local `CacheFolder` deletion from `CacheCleanupTask.cs` (or wire it cleanly if shared-mount cleanup is intended).

---

### 2.2 Enable NVDEC, Move Frame Resizing to GPU & Eliminate Buffer Copies (B2)

**Affected Files:**
- `worker/aiupscale_worker/backends/tensorrt_backend.py`
- `worker/aiupscale_worker/backends/pytorch_backend.py`
- `worker/aiupscale_worker/pipeline/decoder.py`
- `worker/aiupscale_worker/pipeline/encoder.py`
- `worker/aiupscale_worker/pipeline/frame_pipeline.py`
- `worker/aiupscale_worker/realtime/hls_session.py`
- `src/Jellyfin.Plugin.AIUpscale/Worker/WorkerClient.cs`
- `src/Jellyfin.Plugin.AIUpscale/Api/AIUpscaleController.cs`

**Action Plan:**
- [x] **GPU-side target resize:** Pass optional `(out_w, out_h)` directly into `upscale_frame` / `upscale_batch` so TensorRT and PyTorch resize the `float16`/`float32` CUDA output tensor on GPU (`torch.nn.functional.interpolate(..., mode="bicubic", antialias=True)`) *before* clamping/casting to `uint8` and copying to CPU. (Cuts PCIe D2H transfer volume by up to 75% when running 4× models toward 1080p and removes CPU OpenCV Lanczos overhead.)
- [x] **Enable NVDEC (`use_hwaccel_cuda=True`):** Default `use_hwaccel_cuda=True` when `gpu.nvdec_supported` is true in both `frame_pipeline.py` and `hls_session.py`, with automatic retry using software decode if FFmpeg exits non-zero on unsupported profiles (such as 10-bit H.264 Hi10P).
- [x] **Eliminate Python/C# buffer copies:**
  - Use pre-allocated pinned host tensors (`torch.empty(..., pin_memory=True)`) and double-buffered CUDA streams to overlap H2D, TensorRT compute, and D2H.
  - Replace `enc_proc.stdin.write(np.ascontiguousarray(resized).tobytes())` with `enc_proc.stdin.write(memoryview(np.ascontiguousarray(resized)))` in `encoder.py` and `hls_session.py`.
  - Stream non-`.m3u8` segment responses in `WorkerClient.GetRealtimeStreamAssetAsync` + `AIUpscaleController.ProxyRealtimeStream` using `HttpCompletionOption.ResponseHeadersRead` and `Stream` passthrough instead of `ReadAsByteArrayAsync` (avoiding .NET Large Object Heap allocations on every 4K `.m4s` segment).

---

### 2.3 Add Sliding Lookahead Throttling to Real-Time HLS Sessions (B3)

**Affected Files:**
- `worker/aiupscale_worker/realtime/hls_session.py`
- `worker/aiupscale_worker/realtime/session_manager.py`

**Action Plan:**
- [x] Record `last_requested_segment_index` whenever `resolve_session_file` serves `seg_NNNNN.m4s`.
- [x] In `HlsSession._stream_loop`, compare `encoded_seconds = frames_processed / fps` against `played_seconds = last_requested_segment_index * segment_seconds`. When `encoded_seconds - played_seconds > max_lookahead_seconds` (e.g., `60s`), sleep in `0.2s` increments (checking `stop_flag`) until the client advances or seeks.
- [x] Optionally prune old `.m4s` segments more than `N` minutes behind `last_requested_segment_index` to bound `/cache/realtime` disk usage on long movies while still supporting short backward scrubs.

---

### 2.4 Connect Plugin to Worker `WS /events` & Use Targeted Folder Refresh (B4)

**Affected Files:**
- `src/Jellyfin.Plugin.AIUpscale/Worker/IWorkerClient.cs` & `WorkerClient.cs`
- `src/Jellyfin.Plugin.AIUpscale/Jobs/JobManager.cs`
- `src/Jellyfin.Plugin.AIUpscale/PluginServiceRegistrator.cs`
- `src/Jellyfin.Plugin.AIUpscale/Web/aiupscale.js`

**Action Plan:**
- [x] Add a `WorkerEventListener` (`BackgroundService`) that maintains a `ClientWebSocket` connection to `ws(s)://<worker>/events` (authenticated via `X-API-Key` header), immediately updating `JobStore`, triggering library refresh on `job_completed`, and dispatching the next queued job without waiting up to 60s for `ProcessQueueTask`. Keep `ProcessQueueTask` as a periodic fallback/reconciler.
- [x] Replace `libraryManager.ValidateMediaLibrary(...)` in `JobManager` with a targeted refresh of the specific item and its parent directory (`BaseItem.GetParent()?.ValidateChildren(...)` + `item.RefreshMetadata(...)`) so completing a 24-episode batch doesn't trigger 24 full-server disk scans.
- [x] In `aiupscale.js`, back off or pause the 8-second `/AIUpscale/Jobs` polling timer when the queue is empty and the tab is not actively queueing jobs (resume on modal enqueue or page visibility).

---

## Phase 3 — Media Fidelity, CI/CD Release & Operational Hygiene (`P2`)

### 3.1 Fix Release Automation, `manifest.json` Checksums & Docker Semantic Tags (B5a)

**Affected Files:**
- `.github/workflows/release.yml`
- `manifest.json`
- `src/Jellyfin.Plugin.AIUpscale/Jellyfin.Plugin.AIUpscale.csproj`

**Action Plan:**
- [x] Verify whether Jellyfin 12.4's host runtime provides compatible `Microsoft.Data.Sqlite` `10.0.0` + `e_sqlite3`; if not guaranteed across all host platforms, bundle runtime dependency DLLs from `dotnet publish` into the release `.zip` (and list them or set `ExcludeAssets="runtime"` appropriately).
- [x] Add a GitHub Release creation step (`gh release create "v$VERSION" "dist/$ZIP_NAME"`) in `release.yml` on tag pushes, and commit/PR or publish the updated `manifest.json` (with the real MD5 checksum prepended to `versions[]` rather than overwriting history) to a dedicated `manifest` branch or `main`.
- [x] Fix Docker tags in `release.yml`:
  - `modern`: `:latest`, `:modern`, `:${VERSION}`, `:${VERSION}-modern`
  - `legacy`: `:legacy`, `:${VERSION}-legacy` (removing the duplicate `:legacy` tag).

---

### 3.2 Fix `CacheCleanupTask` Re-Delete Loop, Settings Caching & Single-Flight Locks (B5b)

**Affected Files:**
- `src/Jellyfin.Plugin.AIUpscale/Jobs/UpscaleJob.cs`
- `src/Jellyfin.Plugin.AIUpscale/Jobs/JobStore.cs`
- `src/Jellyfin.Plugin.AIUpscale/Jobs/CacheCleanupTask.cs`
- `worker/aiupscale_worker/config.py`
- `worker/aiupscale_worker/main.py`

**Action Plan:**
- [x] Add a `cache_cleaned INTEGER NOT NULL DEFAULT 0` column (via `ALTER TABLE` migration if missing) in `JobStore.cs` so `CacheCleanupTask` only calls `DELETE /jobs/{id}?delete_cache=true` once per expired job, and optionally prunes terminal SQLite rows older than `max(30, CacheRetentionDays * 4)` days.
- [x] Cache `get_settings()` in `config.py` (`@functools.lru_cache(maxsize=1)`) or read `request.app.state.settings` directly in `verify_api_key` so `.env` is not re-read from disk on every HTTP request.
- [x] Add a per-model `threading.Lock` registry + GPU build semaphore on the worker around `POST /models/{model_id}/install`, `DELETE /models/{model_id}`, `POST /models/{model_id}/engine`, and `POST /benchmark/{model_id}` to prevent `.part` file corruption and concurrent TensorRT compilation OOMs.

---

### 3.3 Color Metadata, VFR Timestamp Sync, Multi-Audio & Classifier Language Fix (B6)

**Affected Files:**
- `worker/aiupscale_worker/pipeline/decoder.py`
- `worker/aiupscale_worker/pipeline/encoder.py`
- `worker/aiupscale_worker/realtime/hls_session.py`
- `src/Jellyfin.Plugin.AIUpscale/MediaSources/UpscaleMediaSourceProvider.cs`
- `src/Jellyfin.Plugin.AIUpscale/Detection/ContentClassifier.cs`

**Action Plan:**
- [x] **Color space preservation:** Probe `color_space`, `color_primaries`, and `color_transfer` in `probe_video()`, configure accurate `swscale` matrix flags when decoding to RGB, and pass matching `-colorspace`, `-color_primaries`, and `-color_trc` flags to `build_encoder_command()` / `build_hls_encoder_command()` so BT.709 HD and BT.601 SD colors do not shift.
- [x] **VFR sync:** Detect VFR sources (`r_frame_rate != avg_frame_rate` or timestamp variance) in `probe_video()`; either normalize decoder output with `-fps_mode cfr -r <fps_rational>` per chunk so frame count and duration strictly match audio timestamps, or extract and remux original packet `pts` timecodes (`mkvmerge` / FFmpeg timecode v2).
- [x] **Multi-channel & dual-audio real-time support:**
  - Preserve 5.1/7.1 channel count (`min(channels, 6)` or `eac3` / multi-channel `aac`) in `build_hls_encoder_command()` instead of hardcoding `-ac 2`.
  - Expose all original `MediaStreamType.Audio` tracks in `UpscaleMediaSourceProvider.BuildSyntheticMediaSource` so native Jellyfin clients can switch audio languages.
- [x] **Japanese audio detection in `ContentClassifier`:** Populate `OriginalLanguage` from `item.GetMediaStreams()` audio track `Language` tags (`ja` / `jpn`) when `PreferredMetadataLanguage` is the server UI language (e.g., `en`).

---

## Phase 4 — New Feature Roadmap (`P3`)

### 4.1 Automatic Deinterlacing & IVTC Pre-Filter for DVD / Broadcast Media
- **Why:** 480i/576i DVDs and telecined 29.97i anime are prime upscaling candidates, and spatial super-resolution networks (`SPAN`, `ESRGAN`) amplify interlaced combing artifacts if not deinterlaced first.
- **Design:**
  - Extend `probe_video()` to inspect `field_order` (`tt`, `bb`, `tb`, `bt` vs. `progressive`).
  - Add `deinterlace: Literal["auto", "off", "bwdif", "ivtc"] = "auto"` to `JobSettings` and `RealtimeSessionRequest`.
  - Automatically insert `-vf bwdif=mode=send_frame` (or `yadif_cuda` when `use_hwaccel_cuda=True`, or `fieldmatch,bwdif=deint=interlaced,decimate` for `ivtc`) in `build_decoder_command()` and adjust output FPS accordingly.

### 4.2 Interactive Before/After Frame Preview (`POST /AIUpscale/Preview`)
- **Why:** Users currently commit hours of GPU time to pre-upscale a movie without seeing how `2x_hfa2k_span` vs. `4x_animesharp` handles their specific source noise/haloing.
- **Design:**
  - Add `POST /preview` on the worker and `POST /AIUpscale/Preview` on the plugin: seek to a chosen or auto-selected timestamp (`25%` / `50%` duration), decode 1 frame, run the selected model, and return base64/binary WebP or PNG pair (`original` + `upscaled`).
  - Render an interactive split-screen wipe comparator directly inside the Pre-Upscale modal in `aiupscale.js` and the Dashboard Scanner.

### 4.3 Automated Library Watch Rules & Off-Peak Processing Windows
- **Why:** Turns batch pre-upscaling into an automated hands-free pipeline alongside Sonarr/Radarr without competing for GPU power or electricity during prime-time viewing.
- **Design:**
  - Subscribe an `IHostedService` to `ILibraryManager.ItemAdded`.
  - Allow admins to configure per-library rules (e.g., *Library = `Anime`, Max Source Resolution = `720p`, Target = `1080p`, Model = `Auto`*).
  - Add an optional `BatchScheduleWindow` (`StartHour`, `EndHour`, e.g., `01:00–07:00`) in `PluginConfiguration` and `JobManager.ReconcileAndDispatchAsync` that automatically pauses/defers batch jobs outside the maintenance window while leaving manual "Run Now" overrides available.

### 4.4 10-Bit Encoding (`Main10`) & HDR10 Metadata Passthrough
- **Why:** Encoding 8-bit SDR anime in 10-bit HEVC/AV1 (`yuv420p10le`) significantly reduces banding in dark scenes at smaller file sizes, and HDR sources require 10-bit + mastering display metadata preservation.
- **Design:**
  - Support `rgb48le` / `float16` decode-to-tensor paths for >8-bit sources and `-pix_fmt yuv420p10le` (`-profile:v main10`) in `encoder.py`.
  - Extract `side_data_list` (`Mastering display metadata`, `Content light level metadata`) in `probe_video()` and forward `-x265-params` / NVENC HDR SEI flags during encoding and `finalize.py`.

### 4.5 Disk-Space Circuit Breakers & Optional Safe "Replace Original" Workflow
- **Why:** Bulk-upscaling an SD series to 1080p/4K can exhaust `/media` or `/cache` storage mid-batch.
- **Design:**
  - Check `shutil.disk_usage()` on both `cache_dir` and `output_path.parent` before starting each job/chunk (`min_free_gb` setting, default `20 GB`), auto-pausing the queue with a clear Dashboard warning banner if free space drops below threshold.
  - Optional `OutputMode.ReplaceOriginalWithTrash`: verify frame count, duration, and audio stream parity of the finished `.mkv`, move the original into a configurable `.aiupscale-trash/` folder with automatic `N`-day expiry, and place the upscaled file in place.

### 4.6 Multi-Worker GPU Pool Load Balancing
- **Why:** Homelab setups frequently have a low-power 24/7 media server plus a separate high-end desktop GPU that is only online part of the day.
- **Design:**
  - Extend `PluginConfiguration` from a single `WorkerUrl` to a prioritized worker list (`Workers[]` with role flags `AllowRealtime`, `AllowBatch`).
  - Route real-time playback to the lowest-latency online worker with `AllowRealtime` and dispatch queued batch jobs (or even individual chunks on shared NAS storage) across all online `AllowBatch` workers.
