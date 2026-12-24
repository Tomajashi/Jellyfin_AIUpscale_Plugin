using System.Net.Mime;
using System.Security.Claims;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Web;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Entities;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Api;

/// <summary>
/// REST API endpoints exposed by the AI Upscale plugin.
/// All client requests authenticate with Jellyfin; clients never contact the Docker worker directly.
/// </summary>
[ApiController]
[Route("AIUpscale")]
[Produces(MediaTypeNames.Application.Json)]
public class AIUpscaleController : ControllerBase
{
    private readonly IWorkerClient _worker;
    private readonly JobManager _jobManager;
    private readonly RealtimeSessionManager _sessionManager;
    private readonly ContentClassifier _classifier;
    private readonly ModelRecommender _recommender;
    private readonly MediaScanner _mediaScanner;
    private readonly ILibraryManager _libraryManager;
    private readonly ILogger<AIUpscaleController> _logger;

    /// <summary>
    /// Initializes a new instance of the <see cref="AIUpscaleController"/> class.
    /// </summary>
    public AIUpscaleController(
        IWorkerClient worker,
        JobManager jobManager,
        RealtimeSessionManager sessionManager,
        ContentClassifier classifier,
        ModelRecommender recommender,
        MediaScanner mediaScanner,
        ILibraryManager libraryManager,
        ILogger<AIUpscaleController> logger)
    {
        _worker = worker;
        _jobManager = jobManager;
        _sessionManager = sessionManager;
        _classifier = classifier;
        _recommender = recommender;
        _mediaScanner = mediaScanner;
        _libraryManager = libraryManager;
        _logger = logger;
    }

    /// <summary>
    /// Returns plugin version, injection status, and live Docker worker health probe.
    /// </summary>
    [HttpGet("Status")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<PluginStatusDto>> GetStatus(CancellationToken cancellationToken)
    {
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        var status = new PluginStatusDto
        {
            PluginVersion = typeof(Plugin).Assembly.GetName().Version?.ToString() ?? "0.1.0.0",
            WorkerUrl = config.WorkerUrl,
            RealtimeEnabled = config.RealtimeEnabled,
            FileTransformationRegistered = FileTransformationRegistration.IsRegistered
        };

        try
        {
            WorkerHealthResponse health = await _worker.GetHealthAsync(cancellationToken).ConfigureAwait(false);
            status.WorkerReachable = string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase);
            status.WorkerVersion = health.Version;
            status.WorkerTier = health.RuntimeTier;
            status.TensorRtVersion = health.TensorRtVersion;
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker health check failed for {WorkerUrl}", config.WorkerUrl);
            status.WorkerError = ex.Message;
        }

        return Ok(status);
    }

    /// <summary>
    /// Returns NVIDIA GPU capabilities, VRAM, utilization, and runtime tier mismatch warnings from the worker.
    /// </summary>
    [HttpGet("Gpu")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<WorkerGpuStatusResponse>> GetGpuStatus(
        [FromQuery] bool probeEncoders = false,
        CancellationToken cancellationToken = default)
    {
        try
        {
            return Ok(await _worker.GetGpuStatusAsync(probeEncoders, cancellationToken).ConfigureAwait(false));
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Lists catalog models, licenses, install status, and TensorRT engine readiness.
    /// </summary>
    [HttpGet("Models")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<List<WorkerModelStatus>>> GetModels(CancellationToken cancellationToken)
    {
        try
        {
            return Ok(await _worker.GetModelsAsync(cancellationToken).ConfigureAwait(false));
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Downloads and SHA256-verifies a model on the worker (Admin only).
    /// </summary>
    [HttpPost("Models/{modelId}/Install")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> InstallModel([FromRoute] string modelId, CancellationToken cancellationToken)
    {
        try
        {
            await _worker.InstallModelAsync(modelId, cancellationToken).ConfigureAwait(false);
            return Ok(new { modelId, installed = true });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Deletes a downloaded model and its cached TensorRT engines (Admin only).
    /// </summary>
    [HttpDelete("Models/{modelId}")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> DeleteModel([FromRoute] string modelId, CancellationToken cancellationToken)
    {
        try
        {
            await _worker.DeleteModelAsync(modelId, cancellationToken).ConfigureAwait(false);
            return Ok(new { modelId, deleted = true });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Compiles and caches a TensorRT engine for an installed model (Admin only).
    /// </summary>
    [HttpPost("Models/{modelId}/Engine")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> BuildEngine(
        [FromRoute] string modelId,
        [FromQuery] int gpuIndex = 0,
        [FromQuery] string precision = "auto",
        CancellationToken cancellationToken = default)
    {
        try
        {
            await _worker.BuildEngineAsync(modelId, gpuIndex, precision, cancellationToken).ConfigureAwait(false);
            return Ok(new { modelId, engineReady = true });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Benchmarks a model on the active GPU to determine real-time capability (Admin only).
    /// </summary>
    [HttpPost("Models/{modelId}/Benchmark")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<WorkerBenchmarkResult>> BenchmarkModel(
        [FromRoute] string modelId,
        [FromQuery] string inputProfile = "720p",
        [FromQuery] int gpuIndex = 0,
        CancellationToken cancellationToken = default)
    {
        try
        {
            PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
            WorkerBenchmarkResult result = await _worker
                .BenchmarkModelAsync(modelId, inputProfile, gpuIndex, config.Precision, cancellationToken)
                .ConfigureAwait(false);
            return Ok(result);
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Lists all persisted pre-upscaling jobs.
    /// </summary>
    [HttpGet("Jobs")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public ActionResult<List<UpscaleJob>> GetJobs() => Ok(_jobManager.GetJobs());

    /// <summary>
    /// Returns a single pre-upscaling job by ID.
    /// </summary>
    [HttpGet("Jobs/{jobId}")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public ActionResult<UpscaleJob> GetJob([FromRoute] string jobId)
    {
        UpscaleJob? job = _jobManager.GetJob(jobId);
        return job is null ? NotFound() : Ok(job);
    }

    /// <summary>
    /// Enqueues a pre-upscaling job for a Jellyfin video item and immediately triggers dispatch.
    /// </summary>
    [HttpPost("Jobs")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status202Accepted)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<UpscaleJob>> CreateJob(
        [FromBody] EnqueueJobRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        BaseItem? item = _libraryManager.GetItemById(request.ItemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path))
        {
            return NotFound(new { error = $"Library item {request.ItemId} not found or has no media path." });
        }

        if (string.IsNullOrWhiteSpace(request.ModelId) ||
            string.Equals(request.ModelId, "auto", StringComparison.OrdinalIgnoreCase))
        {
            ModelRecommendationResult rec = await RecommendForItemAsync(
                item,
                UpscaleMode.PreUpscale,
                allowVisualCheck: true,
                cancellationToken).ConfigureAwait(false);
            request.ModelId = rec.RecommendedModelId;
        }

        UpscaleJob job = _jobManager.EnqueueJob(item.Id, item.Name ?? item.Id.ToString("N"), item.Path, userId, request);

        try
        {
            await _jobManager.ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
            job = _jobManager.GetJob(job.Id) ?? job;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Immediate dispatch after queueing job {JobId} failed; scheduled task will retry.", job.Id);
        }

        return Accepted(job);
    }

    /// <summary>
    /// Pauses a running or queued pre-upscaling job at a chunk boundary.
    /// </summary>
    [HttpPost("Jobs/{jobId}/Pause")]
    [Authorize]
    public async Task<ActionResult<UpscaleJob>> PauseJob([FromRoute] string jobId, CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        UpscaleJob? job = await _jobManager.PauseJobAsync(jobId, cancellationToken).ConfigureAwait(false);
        return job is null ? NotFound() : Ok(job);
    }

    /// <summary>
    /// Resumes a paused or interrupted pre-upscaling job from its last verified chunk.
    /// </summary>
    [HttpPost("Jobs/{jobId}/Resume")]
    [Authorize]
    public async Task<ActionResult<UpscaleJob>> ResumeJob([FromRoute] string jobId, CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        UpscaleJob? job = await _jobManager.ResumeJobAsync(jobId, cancellationToken).ConfigureAwait(false);
        return job is null ? NotFound() : Ok(job);
    }

    /// <summary>
    /// Retries a failed pre-upscaling job.
    /// </summary>
    [HttpPost("Jobs/{jobId}/Retry")]
    [Authorize]
    public async Task<ActionResult<UpscaleJob>> RetryJob([FromRoute] string jobId, CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        UpscaleJob? job = _jobManager.RetryJob(jobId);
        if (job is null)
        {
            return NotFound();
        }

        await _jobManager.ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        return Ok(_jobManager.GetJob(jobId) ?? job);
    }

    /// <summary>
    /// Cancels a pre-upscaling job and optionally deletes its cached chunks.
    /// </summary>
    [HttpDelete("Jobs/{jobId}")]
    [Authorize]
    public async Task<IActionResult> CancelJob(
        [FromRoute] string jobId,
        [FromQuery] bool deleteCache = false,
        CancellationToken cancellationToken = default)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        bool found = await _jobManager.CancelJobAsync(jobId, deleteCache, cancellationToken).ConfigureAwait(false);
        return found ? Ok(new { jobId, cancelled = true, deleteCache }) : NotFound();
    }

    /// <summary>
    /// Scans Jellyfin video libraries to report present media, resolutions, content classes,
    /// existing upscaled versions, and active queue state.
    /// </summary>
    [HttpGet("Scanner")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<MediaScanResultDto>> ScanMediaLibrary(
        [FromQuery] string? library = null,
        [FromQuery] string? itemType = null,
        [FromQuery] int? maxResolution = null,
        [FromQuery] string? contentClass = null,
        [FromQuery] string? status = null,
        [FromQuery] string? search = null,
        [FromQuery] string sortBy = "resolution_asc",
        [FromQuery] int? targetHeight = null,
        [FromQuery] bool includeAiOutputs = false,
        [FromQuery] int offset = 0,
        [FromQuery] int limit = 100,
        CancellationToken cancellationToken = default)
    {
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();

        List<WorkerModelStatus> models = [];
        List<WorkerBenchmarkResult> benchmarks = [];
        try
        {
            models = await _worker.GetModelsAsync(cancellationToken).ConfigureAwait(false);
            benchmarks = await _worker.GetBenchmarksAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker unavailable during library scan; using local classifier defaults.");
        }

        var query = new MediaScanQuery
        {
            Library = library,
            ItemType = itemType,
            MaxResolution = maxResolution,
            ContentClass = contentClass,
            Status = status,
            Search = search,
            SortBy = sortBy,
            TargetHeight = targetHeight,
            IncludeAiOutputs = includeAiOutputs,
            Offset = offset,
            Limit = limit
        };

        MediaScanResultDto result = _mediaScanner.ScanLibrary(
            query,
            _jobManager.GetJobs(),
            models,
            benchmarks,
            config);
        return Ok(result);
    }

    /// <summary>
    /// Enqueues multiple scanned media items into the pre-upscaling queue with per-item auto model resolution.
    /// </summary>
    [HttpPost("Scanner/Enqueue")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status202Accepted)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<ActionResult<BulkEnqueueResultDto>> BulkEnqueueFromScanner(
        [FromBody] BulkEnqueueRequest request,
        CancellationToken cancellationToken = default)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        int targetHeight = request.TargetHeight is > 0 ? request.TargetHeight.Value : config.DefaultTargetHeight;
        if (targetHeight <= 0)
        {
            targetHeight = 1080;
        }

        List<WorkerModelStatus> models = [];
        List<WorkerBenchmarkResult> benchmarks = [];
        bool useAutoModel = string.IsNullOrWhiteSpace(request.ModelId) ||
            string.Equals(request.ModelId, "auto", StringComparison.OrdinalIgnoreCase);

        if (useAutoModel)
        {
            try
            {
                models = await _worker.GetModelsAsync(cancellationToken).ConfigureAwait(false);
                benchmarks = await _worker.GetBenchmarksAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Worker unavailable while resolving batch scanner models.");
            }
        }

        HashSet<Guid> activeItemIds = _jobManager.GetJobs()
            .Where(j => !j.IsTerminal)
            .Select(j => j.ItemId)
            .ToHashSet();

        var response = new BulkEnqueueResultDto();
        var seen = new HashSet<Guid>();

        foreach (Guid itemId in request.ItemIds ?? [])
        {
            if (itemId == Guid.Empty || !seen.Add(itemId))
            {
                continue;
            }

            BaseItem? item = _libraryManager.GetItemById(itemId);
            if (item is null || string.IsNullOrWhiteSpace(item.Path))
            {
                response.Skipped.Add(new SkippedScanItemDto
                {
                    ItemId = itemId,
                    ItemName = itemId.ToString("N"),
                    Reason = "Item not found or has no media path."
                });
                continue;
            }

            string displayName = item.Name ?? itemId.ToString("N");
            if (activeItemIds.Contains(itemId))
            {
                response.Skipped.Add(new SkippedScanItemDto
                {
                    ItemId = itemId,
                    ItemName = displayName,
                    Reason = "Already queued or processing."
                });
                continue;
            }

            SourceVideoMetrics metrics = ExtractSourceMetrics(item);
            int effectiveHeight = MediaScanner.ComputeEffectiveHeight(metrics.Width, metrics.Height);
            if (effectiveHeight >= targetHeight)
            {
                response.Skipped.Add(new SkippedScanItemDto
                {
                    ItemId = itemId,
                    ItemName = displayName,
                    Reason = $"Already at or above {targetHeight}p ({metrics.Width}x{metrics.Height})."
                });
                continue;
            }

            string resolvedModelId = request.ModelId ?? "auto";
            if (useAutoModel)
            {
                ContentClassificationResult cls = _classifier.Classify(ContentMetadataSnapshot.FromBaseItem(item));
                ModelRecommendationResult rec = _recommender.Recommend(
                    cls,
                    metrics,
                    UpscaleMode.PreUpscale,
                    models,
                    benchmarks,
                    config);
                resolvedModelId = rec.RecommendedModelId;
            }

            var jobReq = new EnqueueJobRequest
            {
                ItemId = itemId,
                ModelId = resolvedModelId,
                TargetHeight = targetHeight,
                Codec = request.Codec,
                Cq = request.Cq,
                OutputMode = request.OutputMode
            };

            UpscaleJob job = _jobManager.EnqueueJob(item.Id, displayName, item.Path, userId, jobReq);
            activeItemIds.Add(itemId);
            response.Queued.Add(job);
        }

        if (response.Queued.Count > 0)
        {
            try
            {
                await _jobManager.ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Immediate dispatch after bulk scanner enqueue failed; scheduled task will retry.");
            }
        }

        return Accepted(response);
    }

    /// <summary>
    /// Analyzes item metadata (plus optional worker visual check for uncertain items)
    /// and recommends the best upscaling model for either pre-upscaling or real-time playback.
    /// </summary>
    [HttpGet("Recommend/{itemId:guid}")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<ModelRecommendationResult>> RecommendModel(
        [FromRoute] Guid itemId,
        [FromQuery] string mode = "preupscale",
        [FromQuery] bool allowVisualCheck = true,
        CancellationToken cancellationToken = default)
    {
        BaseItem? item = _libraryManager.GetItemById(itemId);
        if (item is null)
        {
            return NotFound(new { error = $"Library item {itemId} not found." });
        }

        UpscaleMode parsedMode = string.Equals(mode, "realtime", StringComparison.OrdinalIgnoreCase)
            ? UpscaleMode.Realtime
            : UpscaleMode.PreUpscale;

        ModelRecommendationResult result = await RecommendForItemAsync(
            item,
            parsedMode,
            allowVisualCheck,
            cancellationToken).ConfigureAwait(false);
        return Ok(result);
    }

    /// <summary>
    /// Starts a real-time AI upscaling HLS session tailored to the client's screen resolution.
    /// </summary>
    [HttpPost("Sessions")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status201Created)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public async Task<ActionResult<RealtimeSessionRecord>> StartRealtimeSession(
        [FromBody] StartRealtimeUpscaleRequest request,
        CancellationToken cancellationToken)
    {
        BaseItem? item = _libraryManager.GetItemById(request.ItemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path))
        {
            return NotFound(new { error = $"Library item {request.ItemId} not found or has no media path." });
        }

        (Guid userId, _) = GetCallerIdentity();
        try
        {
            RealtimeSessionRecord session = await _sessionManager.StartSessionAsync(
                item.Id,
                item.Path,
                userId,
                ContentMetadataSnapshot.FromBaseItem(item),
                ExtractSourceMetrics(item),
                request,
                cancellationToken).ConfigureAwait(false);
            return Created(session.PlaylistUrl, session);
        }
        catch (InvalidOperationException ex)
        {
            return StatusCode(StatusCodes.Status429TooManyRequests, new { error = ex.Message });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Lists active real-time AI upscaling sessions.
    /// </summary>
    [HttpGet("Sessions")]
    [Authorize]
    public ActionResult<IReadOnlyList<RealtimeSessionRecord>> GetRealtimeSessions()
        => Ok(_sessionManager.GetActiveSessions());

    /// <summary>
    /// Seeks an active real-time AI upscaling session to a new timestamp.
    /// </summary>
    [HttpPost("Sessions/{sessionId}/Seek")]
    [Authorize]
    public async Task<ActionResult<RealtimeSessionRecord>> SeekRealtimeSession(
        [FromRoute] string sessionId,
        [FromBody] SeekRealtimeRequest request,
        CancellationToken cancellationToken)
    {
        double posSeconds = request.PositionSeconds
            ?? (request.PositionTicks.HasValue ? request.PositionTicks.Value / (double)TimeSpan.TicksPerSecond : 0.0);

        RealtimeSessionRecord? updated = await _sessionManager
            .SeekSessionAsync(sessionId, posSeconds, cancellationToken)
            .ConfigureAwait(false);
        return updated is null ? NotFound() : Ok(updated);
    }

    /// <summary>
    /// Stops an active real-time AI upscaling session and frees worker GPU resources.
    /// </summary>
    [HttpDelete("Sessions/{sessionId}")]
    [Authorize]
    public async Task<IActionResult> StopRealtimeSession(
        [FromRoute] string sessionId,
        CancellationToken cancellationToken)
    {
        bool stopped = await _sessionManager.StopSessionAsync(sessionId, cancellationToken).ConfigureAwait(false);
        return stopped ? Ok(new { sessionId, stopped = true }) : NotFound();
    }

    /// <summary>
    /// Proxies HLS playlists (.m3u8) and fMP4 media segments (init.mp4 / .m4s) from the Docker worker
    /// so Jellyfin clients stay authenticated through Jellyfin and never connect directly to port 7865.
    /// </summary>
    [HttpGet("Stream/{sessionId}/{file}")]
    [Authorize]
    public async Task<IActionResult> ProxyRealtimeStream(
        [FromRoute] string sessionId,
        [FromRoute] string file,
        CancellationToken cancellationToken)
    {
        WorkerStreamAsset? asset = await _sessionManager
            .GetStreamAssetAsync(sessionId, file, cancellationToken)
            .ConfigureAwait(false);

        if (asset is null)
        {
            return NotFound();
        }

        Response.Headers.CacheControl = file.EndsWith(".m3u8", StringComparison.OrdinalIgnoreCase)
            ? "no-store"
            : "private, max-age=60";
        return File(asset.Content, asset.ContentType);
    }

    /// <summary>
    /// Serves embedded Web UI scripts and stylesheets (<c>aiupscale.js</c>, <c>aiupscale.css</c>)
    /// injected via File Transformation or the JavaScript Injector plugin.
    /// </summary>
    [HttpGet("Web/{filename}")]
    [AllowAnonymous]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public IActionResult GetWebAsset([FromRoute] string filename)
    {
        (byte[] Content, string ContentType)? asset = WebAssetProvider.ReadEmbeddedAsset(filename);
        if (asset is null)
        {
            return NotFound();
        }

        Response.Headers.CacheControl = "public, max-age=3600";
        return File(asset.Value.Content, asset.Value.ContentType);
    }

    private async Task<ModelRecommendationResult> RecommendForItemAsync(
        BaseItem item,
        UpscaleMode mode,
        bool allowVisualCheck,
        CancellationToken cancellationToken)
    {
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        ContentMetadataSnapshot snapshot = ContentMetadataSnapshot.FromBaseItem(item);
        ContentClassificationResult classification = _classifier.Classify(snapshot);

        if (classification.ContentClass == ContentClass.Uncertain &&
            allowVisualCheck &&
            !string.IsNullOrWhiteSpace(item.Path))
        {
            try
            {
                WorkerVisualClassificationResult visual = await _worker
                    .ClassifyVisualAsync(item.Path, numSamples: 8, cancellationToken)
                    .ConfigureAwait(false);
                classification.UsedVisualCheck = true;
                classification.VisualAnimationProbability = visual.AnimationProbability;
                classification.Reasons.Add(visual.Reason);

                if (string.Equals(visual.Classification, "animation", StringComparison.OrdinalIgnoreCase))
                {
                    classification.ContentClass = ContentClass.Animation;
                }
                else if (string.Equals(visual.Classification, "live_action", StringComparison.OrdinalIgnoreCase))
                {
                    classification.ContentClass = ContentClass.LiveAction;
                }
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Visual classification fallback skipped for item {ItemId}.", item.Id);
            }
        }

        SourceVideoMetrics sourceMetrics = ExtractSourceMetrics(item);

        List<WorkerModelStatus> models = [];
        List<WorkerBenchmarkResult> benchmarks = [];
        try
        {
            models = await _worker.GetModelsAsync(cancellationToken).ConfigureAwait(false);
            benchmarks = await _worker.GetBenchmarksAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker unavailable while fetching models/benchmarks for recommendation.");
        }

        return _recommender.Recommend(classification, sourceMetrics, mode, models, benchmarks, config);
    }

    private static SourceVideoMetrics ExtractSourceMetrics(BaseItem item)
    {
        MediaStream? videoStream = item.GetMediaStreams()
            .FirstOrDefault(s => s.Type == MediaStreamType.Video);
        return new SourceVideoMetrics
        {
            Width = videoStream?.Width ?? item.Width,
            Height = videoStream?.Height ?? item.Height,
            Fps = videoStream?.RealFrameRate ?? videoStream?.AverageFrameRate ?? 24.0,
            BitrateBps = videoStream?.BitRate ?? item.TotalBitrate ?? 0
        };
    }

    private (Guid UserId, bool IsAdmin) GetCallerIdentity()
    {
        string? rawId = User.FindFirstValue("Jellyfin-UserId")
            ?? User.FindFirstValue(ClaimTypes.NameIdentifier);
        _ = Guid.TryParse(rawId, out Guid userId);
        bool isAdmin = User.IsInRole("Administrator")
            || string.Equals(User.FindFirstValue("Jellyfin-IsAdministrator"), "true", StringComparison.OrdinalIgnoreCase);
        return (userId, isAdmin);
    }
}

/// <summary>
/// Summary status payload returned by <c>GET /AIUpscale/Status</c>.
/// </summary>
public sealed class PluginStatusDto
{
    public string PluginVersion { get; set; } = string.Empty;

    public string WorkerUrl { get; set; } = string.Empty;

    public bool RealtimeEnabled { get; set; }

    public bool FileTransformationRegistered { get; set; }

    public bool WorkerReachable { get; set; }

    public string? WorkerVersion { get; set; }

    public string? WorkerTier { get; set; }

    public string? TensorRtVersion { get; set; }

    public string? WorkerError { get; set; }
}

/// <summary>
/// Seek payload accepted by <c>POST /AIUpscale/Sessions/{sessionId}/Seek</c>.
/// </summary>
public sealed class SeekRealtimeRequest
{
    public double? PositionSeconds { get; set; }

    public long? PositionTicks { get; set; }
}
