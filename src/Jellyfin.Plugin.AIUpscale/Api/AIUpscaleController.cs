using System.Net.Mime;
using Jellyfin.Database.Implementations.Entities;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.MediaSources;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Web;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.MediaEncoding;
using MediaBrowser.Controller.Session;
using MediaBrowser.Model.Entities;
using MediaBrowser.Model.Session;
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
    private readonly IUserManager _userManager;
    private readonly ISessionManager _jellyfinSessions;
    private readonly ISubtitleEncoder _subtitleEncoder;
    private readonly ILogger<AIUpscaleController> _logger;
    private readonly WorkerPoolRouter? _poolRouter;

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
        IUserManager userManager,
        ISessionManager jellyfinSessions,
        ISubtitleEncoder subtitleEncoder,
        IServerApplicationHost appHost,
        ILogger<AIUpscaleController> logger,
        WorkerPoolRouter? poolRouter = null)
    {
        _ = appHost;
        _worker = worker;
        _jobManager = jobManager;
        _sessionManager = sessionManager;
        _classifier = classifier;
        _recommender = recommender;
        _mediaScanner = mediaScanner;
        _libraryManager = libraryManager;
        _userManager = userManager;
        _jellyfinSessions = jellyfinSessions;
        _subtitleEncoder = subtitleEncoder;
        _logger = logger;
        _poolRouter = poolRouter;
    }

    /// <summary>
    /// Returns plugin version, injection status, and live Docker worker health probe.
    /// </summary>
    [HttpGet("Status")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<PluginStatusDto>> GetStatus(CancellationToken cancellationToken)
    {
        (_, bool isAdmin) = GetCallerIdentity();
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        Version? asmVersion = typeof(Plugin).Assembly.GetName().Version;
        string pluginVersion = asmVersion is not null
            ? (asmVersion.Revision > 0 ? asmVersion.ToString(4) : asmVersion.ToString(3))
            : "0.2.2";
        var status = new PluginStatusDto
        {
            PluginVersion = pluginVersion,
            WorkerUrl = isAdmin ? config.WorkerUrl : string.Empty,
            RealtimeEnabled = config.RealtimeEnabled,
            FileTransformationRegistered = FileTransformationRegistration.IsRegistered,
            MiddlewareInjectionActive = WebClientInjectionStartupFilter.IsActive
        };

        try
        {
            if (_poolRouter is not null && _poolRouter.HasExplicitWorkerPool())
            {
                List<WorkerPoolNodeStatus> statuses = await _poolRouter
                    .GetPoolStatusAsync(forceRefresh: false, cancellationToken)
                    .ConfigureAwait(false);
                List<WorkerPoolNodeStatus> online = statuses.Where(s => s.Online).ToList();
                status.TotalWorkerCount = statuses.Count;
                status.OnlineWorkerCount = online.Count;
                status.WorkerReachable = online.Count > 0;

                WorkerPoolNodeStatus? primaryOnline = online.FirstOrDefault();
                if (primaryOnline is not null)
                {
                    status.WorkerVersion = primaryOnline.Version;
                    status.WorkerTier = primaryOnline.RuntimeTier;
                    status.TensorRtVersion = primaryOnline.TensorRtVersion;
                    status.MinFreeGb = primaryOnline.MinFreeGb ?? 0.0;
                    status.CacheFreeGb = online
                        .Where(s => s.CacheFreeGb.HasValue)
                        .Select(s => s.CacheFreeGb!.Value)
                        .DefaultIfEmpty()
                        .Min();
                    if (!online.Any(s => s.CacheFreeGb.HasValue))
                    {
                        status.CacheFreeGb = null;
                    }

                    status.DiskSpaceLow = online.Any(s =>
                        (s.MinFreeGb ?? 0.0) > 0 &&
                        s.CacheFreeGb.HasValue &&
                        s.CacheFreeGb.Value < s.MinFreeGb!.Value);
                }
                else
                {
                    status.WorkerError = isAdmin
                        ? statuses.FirstOrDefault(s => !string.IsNullOrWhiteSpace(s.Error))?.Error ?? "All configured workers are unreachable."
                        : null;
                }
            }
            else
            {
                status.TotalWorkerCount = 1;
                WorkerHealthResponse health = await _worker.GetHealthAsync(cancellationToken).ConfigureAwait(false);
                status.WorkerReachable = string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase);
                status.OnlineWorkerCount = status.WorkerReachable ? 1 : 0;
                status.WorkerVersion = health.Version;
                status.WorkerTier = health.RuntimeTier;
                status.TensorRtVersion = health.TensorRtVersion;
                status.MinFreeGb = health.MinFreeGb ?? 0.0;
                status.CacheFreeGb = health.CacheFreeGb;
                status.DiskSpaceLow = status.MinFreeGb > 0 && health.CacheFreeGb.HasValue && health.CacheFreeGb.Value < status.MinFreeGb;
            }
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker health check failed for {WorkerUrl}", config.WorkerUrl);
            status.WorkerError = isAdmin ? ex.Message : null;
        }

        return Ok(status);
    }

    /// <summary>
    /// Returns live health, authentication, GPU, and latency status for all configured GPU worker nodes in the pool (Admin only).
    /// </summary>
    [HttpGet("Workers")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<List<WorkerPoolNodeStatus>>> GetWorkerPoolStatus(
        [FromQuery] bool refresh = false,
        CancellationToken cancellationToken = default)
    {
        Dictionary<string, int> activeJobsByUrl = _jobManager.GetJobs()
            .Where(j => j.IsActiveOnWorker && !string.IsNullOrWhiteSpace(j.WorkerUrl))
            .GroupBy(j => j.WorkerUrl!.TrimEnd('/'), StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        Dictionary<string, int> activeSessionsByUrl = _sessionManager.GetActiveSessions()
            .Where(s => !string.IsNullOrWhiteSpace(s.WorkerUrl))
            .GroupBy(s => s.WorkerUrl!.TrimEnd('/'), StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        if (_poolRouter is not null)
        {
            List<WorkerPoolNodeStatus> raw = await _poolRouter
                .GetPoolStatusAsync(forceRefresh: refresh, includeDetails: true, cancellationToken)
                .ConfigureAwait(false);
            List<WorkerPoolNodeStatus> enriched = raw.Select(s => new WorkerPoolNodeStatus
            {
                WorkerId = s.WorkerId,
                Name = s.Name,
                Url = s.Url,
                Priority = s.Priority,
                MaxConcurrentJobs = s.MaxConcurrentJobs,
                MaxRealtimeSessions = s.MaxRealtimeSessions,
                MaxTargetHeight = s.MaxTargetHeight,
                GpuIndex = s.GpuIndex,
                Precision = s.Precision,
                PreferredCodec = s.PreferredCodec,
                PreferredPreset = s.PreferredPreset,
                ChunkSeconds = s.ChunkSeconds,
                AllowCpuEncodeFallback = s.AllowCpuEncodeFallback,
                Notes = s.Notes,
                AllowRealtime = s.AllowRealtime,
                AllowBatch = s.AllowBatch,
                Enabled = s.Enabled,
                Online = s.Online,
                AuthValid = s.AuthValid,
                LatencyMs = s.LatencyMs,
                Version = s.Version,
                RuntimeTier = s.RuntimeTier,
                TensorRtVersion = s.TensorRtVersion,
                CacheFreeGb = s.CacheFreeGb,
                MinFreeGb = s.MinFreeGb,
                GpuCount = s.GpuCount,
                GpuNames = s.GpuNames,
                ActiveBatchJobs = activeJobsByUrl.GetValueOrDefault(s.Url.TrimEnd('/'), 0),
                ActiveRealtimeSessions = activeSessionsByUrl.GetValueOrDefault(s.Url.TrimEnd('/'), 0),
                PathMappingCount = s.PathMappingCount,
                Error = s.Error
            }).ToList();
            return Ok(enriched);
        }

        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        WorkerNodeConfig primary = WorkerNodeConfig.CreateLegacyPrimary(config);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            WorkerHealthResponse health = await _worker.GetHealthAsync(cancellationToken).ConfigureAwait(false);
            sw.Stop();
            return Ok(new List<WorkerPoolNodeStatus>
            {
                new()
                {
                    WorkerId = primary.GetWorkerId(),
                    Name = primary.Name,
                    Url = primary.GetEffectiveUrl(),
                    Online = string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase),
                    LatencyMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                    AllowRealtime = primary.AllowRealtime,
                    AllowBatch = primary.AllowBatch,
                    Enabled = primary.Enabled,
                    Priority = primary.Priority,
                    MaxConcurrentJobs = primary.MaxConcurrentJobs,
                    MaxRealtimeSessions = primary.MaxRealtimeSessions,
                    ActiveBatchJobs = activeJobsByUrl.GetValueOrDefault(primary.GetEffectiveUrl(), 0),
                    ActiveRealtimeSessions = activeSessionsByUrl.GetValueOrDefault(primary.GetEffectiveUrl(), 0),
                    Version = health.Version,
                    RuntimeTier = health.RuntimeTier,
                    TensorRtVersion = health.TensorRtVersion,
                    CacheFreeGb = health.CacheFreeGb,
                    MinFreeGb = health.MinFreeGb
                }
            });
        }
        catch (Exception ex)
        {
            sw.Stop();
            return Ok(new List<WorkerPoolNodeStatus>
            {
                new()
                {
                    WorkerId = primary.GetWorkerId(),
                    Name = primary.Name,
                    Url = primary.GetEffectiveUrl(),
                    Online = false,
                    LatencyMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                    AllowRealtime = primary.AllowRealtime,
                    AllowBatch = primary.AllowBatch,
                    Enabled = primary.Enabled,
                    Priority = primary.Priority,
                    MaxConcurrentJobs = primary.MaxConcurrentJobs,
                    MaxRealtimeSessions = primary.MaxRealtimeSessions,
                    Error = ex.Message
                }
            });
        }
    }

    /// <summary>
    /// Lists enabled real-time-capable AI upscale workers with availability, GPU names, latency,
    /// and active session load for media player worker selection (internal URLs are redacted for non-admins).
    /// </summary>
    [HttpGet("Realtime/Workers")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<List<RealtimeWorkerOptionDto>>> GetRealtimeWorkers(
        [FromQuery] Guid? itemId = null,
        [FromQuery] string? deviceId = null,
        [FromQuery] bool refresh = false,
        CancellationToken cancellationToken = default)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        string preferredUrl = _poolRouter is not null
            ? _poolRouter.GetPreferredRealtimeWorkerUrl()
            : (config.PreferredRealtimeWorkerUrl ?? string.Empty).Trim().TrimEnd('/');

        IReadOnlyList<RealtimeSessionRecord> activeSessions = _sessionManager.GetActiveSessions();
        Dictionary<string, int> activeSessionsByUrl = activeSessions
            .Where(s => !string.IsNullOrWhiteSpace(s.WorkerUrl))
            .GroupBy(s => s.WorkerUrl!.TrimEnd('/'), StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        Guid resolvedItemId = itemId ?? Guid.Empty;
        if (resolvedItemId == Guid.Empty && userId != Guid.Empty)
        {
            SessionInfo? playing = FindCallerPlaybackSession(userId, deviceId);
            resolvedItemId = playing?.NowPlayingItem?.Id ?? Guid.Empty;
        }

        RealtimeSessionRecord? activeForItem = resolvedItemId != Guid.Empty && userId != Guid.Empty
            ? _sessionManager.GetActiveSessionForItem(resolvedItemId, userId, deviceId)
            : null;
        string? activeWorkerUrl = activeForItem?.WorkerUrl?.Trim().TrimEnd('/');

        List<WorkerPoolNodeStatus> statuses;
        if (_poolRouter is not null)
        {
            statuses = await _poolRouter
                .GetPoolStatusAsync(forceRefresh: refresh, includeDetails: true, cancellationToken)
                .ConfigureAwait(false);
        }
        else
        {
            WorkerNodeConfig primary = WorkerNodeConfig.CreateLegacyPrimary(config);
            bool online = false;
            List<string> gpuNames = [];
            try
            {
                WorkerHealthResponse health = await _worker.GetHealthAsync(cancellationToken).ConfigureAwait(false);
                online = string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase);
                if (online)
                {
                    try
                    {
                        WorkerGpuStatusResponse gpuRes = await _worker
                            .GetGpuStatusAsync(probeEncoders: false, cancellationToken)
                            .ConfigureAwait(false);
                        gpuNames = gpuRes.Gpus.Select(g => g.Name).Where(n => !string.IsNullOrWhiteSpace(n)).ToList();
                    }
                    catch
                    {
                        // GPU detail lookup is optional for worker availability.
                    }
                }
            }
            catch
            {
                online = false;
            }

            statuses =
            [
                new WorkerPoolNodeStatus
                {
                    WorkerId = primary.GetWorkerId(),
                    Name = primary.Name,
                    Url = primary.GetEffectiveUrl(),
                    Priority = primary.Priority,
                    MaxConcurrentJobs = primary.MaxConcurrentJobs,
                    MaxRealtimeSessions = primary.MaxRealtimeSessions,
                    AllowRealtime = primary.AllowRealtime,
                    AllowBatch = primary.AllowBatch,
                    Enabled = primary.Enabled,
                    Online = online,
                    GpuCount = gpuNames.Count,
                    GpuNames = gpuNames
                }
            ];
        }

        int globalMaxRt = _poolRouter is not null
            ? _poolRouter.GetGlobalMaxRealtimeSessions()
            : Math.Max(1, config.MaxRealtimeSessions);
        List<RealtimeWorkerOptionDto> options = statuses
            .Where(s => s.Enabled && s.AllowRealtime)
            .Select(s =>
            {
                string normUrl = (s.Url ?? string.Empty).Trim().TrimEnd('/');
                string workerId = string.IsNullOrWhiteSpace(s.WorkerId)
                    ? WorkerNodeConfig.ComputeWorkerId(normUrl)
                    : s.WorkerId;
                int activeCount = activeSessionsByUrl.GetValueOrDefault(normUrl, 0);
                int maxRt = s.MaxRealtimeSessions > 0 ? s.MaxRealtimeSessions : globalMaxRt;
                bool isActiveHere = !string.IsNullOrWhiteSpace(activeWorkerUrl) &&
                    string.Equals(normUrl, activeWorkerUrl, StringComparison.OrdinalIgnoreCase);
                bool isDefault = !string.IsNullOrEmpty(preferredUrl) &&
                    (string.Equals(normUrl, preferredUrl, StringComparison.OrdinalIgnoreCase) ||
                     string.Equals(workerId, preferredUrl, StringComparison.OrdinalIgnoreCase));
                bool hasCapacity = isActiveHere || maxRt <= 0 || activeCount < maxRt;

                return new RealtimeWorkerOptionDto
                {
                    WorkerId = workerId,
                    Name = s.Name,
                    Url = isAdmin ? normUrl : string.Empty,
                    Online = s.Online,
                    AllowRealtime = s.AllowRealtime,
                    Available = s.Online && s.AllowRealtime && hasCapacity,
                    GpuNames = s.GpuNames,
                    LatencyMs = s.LatencyMs,
                    ActiveRealtimeSessions = activeCount,
                    MaxRealtimeSessions = maxRt,
                    IsDefault = isDefault,
                    IsActiveForCurrentItem = isActiveHere
                };
            })
            .OrderByDescending(w => w.IsActiveForCurrentItem)
            .ThenByDescending(w => w.IsDefault)
            .ThenByDescending(w => w.Available)
            .ThenByDescending(w => w.Online)
            .ThenBy(w => w.LatencyMs ?? double.MaxValue)
            .ThenBy(w => w.Name, StringComparer.OrdinalIgnoreCase)
            .ToList();

        return Ok(options);
    }

    /// <summary>
    /// Tests connectivity, API key authentication, and GPU detection for a candidate remote worker host before saving (Admin only).
    /// </summary>
    [HttpPost("Workers/Test")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    public async Task<ActionResult<WorkerPoolNodeStatus>> TestWorkerNode(
        [FromBody] TestWorkerNodeRequest request,
        CancellationToken cancellationToken)
    {
        if (request is null || string.IsNullOrWhiteSpace(request.Url))
        {
            return BadRequest(new { error = "Worker URL is required." });
        }

        string trimmedUrl = request.Url.Trim().TrimEnd('/');
        if (!Uri.TryCreate(trimmedUrl, UriKind.Absolute, out Uri? parsedUri) ||
            (!string.Equals(parsedUri.Scheme, Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) &&
             !string.Equals(parsedUri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)))
        {
            return BadRequest(new { error = "Worker URL must be a valid http:// or https:// URL." });
        }

        var candidate = new WorkerNodeConfig
        {
            Name = string.IsNullOrWhiteSpace(request.Name) ? parsedUri.Host : request.Name.Trim(),
            Url = trimmedUrl,
            ApiKey = request.ApiKey ?? string.Empty,
            Priority = request.Priority,
            MaxConcurrentJobs = Math.Max(1, request.MaxConcurrentJobs),
            MaxRealtimeSessions = Math.Max(0, request.MaxRealtimeSessions),
            AllowRealtime = request.AllowRealtime,
            AllowBatch = request.AllowBatch,
            Enabled = true,
            PathMappings = request.PathMappings ?? []
        };

        if (_poolRouter is not null)
        {
            WorkerPoolNodeStatus probed = await _poolRouter
                .ProbeNodeAsync(candidate, includeDetails: true, cancellationToken)
                .ConfigureAwait(false);
            return Ok(probed);
        }

        try
        {
            WorkerHealthResponse health = await _worker.GetHealthAsync(trimmedUrl, cancellationToken).ConfigureAwait(false);
            return Ok(new WorkerPoolNodeStatus
            {
                Name = candidate.Name,
                Url = trimmedUrl,
                Online = string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase),
                Version = health.Version,
                RuntimeTier = health.RuntimeTier,
                TensorRtVersion = health.TensorRtVersion,
                CacheFreeGb = health.CacheFreeGb,
                MinFreeGb = health.MinFreeGb,
                AllowRealtime = candidate.AllowRealtime,
                AllowBatch = candidate.AllowBatch,
                MaxConcurrentJobs = candidate.MaxConcurrentJobs,
                Enabled = true
            });
        }
        catch (Exception ex)
        {
            return Ok(new WorkerPoolNodeStatus
            {
                Name = candidate.Name,
                Url = trimmedUrl,
                Online = false,
                AllowRealtime = candidate.AllowRealtime,
                AllowBatch = candidate.AllowBatch,
                MaxConcurrentJobs = candidate.MaxConcurrentJobs,
                Enabled = true,
                Error = ex.Message
            });
        }
    }

    /// <summary>
    /// Generates an interactive Before/After frame preview pair (original vs upscaled) for a library item.
    /// </summary>
    [HttpPost("Preview")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status502BadGateway)]
    public async Task<ActionResult<WorkerPreviewResult>> PreviewFrame(
        [FromBody] PreviewFrameRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        BaseItem? item = _libraryManager.GetItemById(request.ItemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path) || !IsItemVisibleToCaller(item, userId, isAdmin))
        {
            return NotFound(new { error = $"Library item {request.ItemId} not found or has no media path." });
        }

        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        string modelId = request.ModelId ?? string.Empty;
        if (string.IsNullOrWhiteSpace(modelId) ||
            string.Equals(modelId, "auto", StringComparison.OrdinalIgnoreCase))
        {
            ModelRecommendationResult rec = await RecommendForItemAsync(
                item,
                UpscaleMode.PreUpscale,
                allowVisualCheck: false,
                cancellationToken).ConfigureAwait(false);
            modelId = rec.RecommendedModelId;
        }

        int targetHeight = request.TargetHeight is > 0 ? request.TargetHeight.Value : config.DefaultTargetHeight;
        int gpuIndex = config.GpuIndices.Length > 0 ? config.GpuIndices[0] : 0;

        try
        {
            WorkerPreviewResult result = await _worker.PreviewFrameAsync(
                new WorkerPreviewRequest
                {
                    SourcePath = item.Path,
                    ModelId = modelId,
                    TimestampSeconds = Math.Max(0.0, request.TimestampSeconds ?? 30.0),
                    TargetHeight = targetHeight,
                    TargetWidth = request.TargetWidth,
                    Precision = string.IsNullOrWhiteSpace(request.Precision) ? config.Precision : request.Precision.Trim(),
                    Deinterlace = string.IsNullOrWhiteSpace(request.Deinterlace) ? config.DeinterlaceMode : request.Deinterlace.Trim(),
                    GpuIndex = gpuIndex,
                    ImageFormat = string.IsNullOrWhiteSpace(request.Format) ? "png" : request.Format.Trim().ToLowerInvariant()
                },
                cancellationToken).ConfigureAwait(false);
            return Ok(result);
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Returns NVIDIA GPU capabilities, VRAM, utilization, and runtime tier mismatch warnings across
    /// all online worker hosts (or a specific host when <paramref name="workerUrl"/> is provided).
    /// </summary>
    [HttpGet("Gpu")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<WorkerGpuStatusResponse>> GetGpuStatus(
        [FromQuery] bool probeEncoders = false,
        [FromQuery] string? workerUrl = null,
        CancellationToken cancellationToken = default)
    {
        try
        {
            if (!string.IsNullOrWhiteSpace(workerUrl))
            {
                return Ok(await _worker.GetGpuStatusAsync(probeEncoders, workerUrl, cancellationToken).ConfigureAwait(false));
            }

            List<WorkerNodeGpuStatus> perWorker = await _worker
                .GetAllGpuStatusesAsync(probeEncoders, cancellationToken)
                .ConfigureAwait(false);
            List<WorkerNodeGpuStatus> onlineWorkers = perWorker.Where(w => w.Online).ToList();
            if (onlineWorkers.Count == 0)
            {
                string err = perWorker.FirstOrDefault(w => !string.IsNullOrWhiteSpace(w.Error))?.Error
                    ?? "No worker nodes are reachable.";
                return StatusCode(StatusCodes.Status502BadGateway, new { error = err });
            }

            (_, bool isAdmin) = GetCallerIdentity();
            WorkerNodeGpuStatus primary = onlineWorkers[0];
            var combined = new WorkerGpuStatusResponse
            {
                RuntimeTier = primary.RuntimeTier,
                TensorRtVersion = primary.TensorRtVersion,
                Gpus = onlineWorkers.SelectMany(w => w.Gpus).Select(g => isAdmin
                    ? g
                    : new WorkerGpuCapabilities
                    {
                        Index = g.Index,
                        Name = g.Name,
                        Uuid = g.Uuid,
                        ComputeMajor = g.ComputeMajor,
                        ComputeMinor = g.ComputeMinor,
                        Architecture = g.Architecture,
                        RequiredRuntimeTier = g.RequiredRuntimeTier,
                        TierCompatible = g.TierCompatible,
                        TierWarning = g.TierWarning,
                        TotalVramMb = g.TotalVramMb,
                        FreeVramMb = g.FreeVramMb,
                        RecommendedPrecision = g.RecommendedPrecision,
                        NvencCodecs = g.NvencCodecs,
                        NvencSessionLimit = g.NvencSessionLimit,
                        UtilizationGpu = g.UtilizationGpu,
                        TemperatureC = g.TemperatureC,
                        WorkerName = g.WorkerName
                    }).ToList(),
                Warnings = onlineWorkers
                    .SelectMany(w => w.Warnings.Select(warn => onlineWorkers.Count > 1 ? $"[{w.Name}] {warn}" : warn))
                    .ToList(),
                Workers = isAdmin ? perWorker : []
            };
            return Ok(combined);
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Lists catalog models, licenses, install status, and TensorRT engine readiness
    /// (for the primary/online worker or a specific host when <paramref name="workerUrl"/> or <paramref name="workerId"/> is provided).
    /// </summary>
    [HttpGet("Models")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<List<WorkerModelStatus>>> GetModels(
        [FromQuery] string? workerUrl = null,
        [FromQuery] string? workerId = null,
        CancellationToken cancellationToken = default)
    {
        try
        {
            (_, bool isAdmin) = GetCallerIdentity();
            string? resolvedWorker = null;
            if (!string.IsNullOrWhiteSpace(workerId))
            {
                resolvedWorker = _poolRouter?.FindNodeById(workerId)?.GetEffectiveUrl();
            }
            else if (!string.IsNullOrWhiteSpace(workerUrl))
            {
                resolvedWorker = isAdmin
                    ? workerUrl
                    : _poolRouter?.ResolveNode(workerUrl)?.GetEffectiveUrl();
            }

            return Ok(await _worker.GetModelsAsync(resolvedWorker, cancellationToken).ConfigureAwait(false));
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Downloads and SHA256-verifies a model on the target worker (or all online workers when <c>workerUrl=all</c>) (Admin only).
    /// </summary>
    [HttpPost("Models/{modelId}/Install")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> InstallModel(
        [FromRoute] string modelId,
        [FromQuery] string? workerUrl = null,
        CancellationToken cancellationToken = default)
    {
        if (string.Equals(workerUrl, "all", StringComparison.OrdinalIgnoreCase) && _poolRouter is not null)
        {
            return await ExecuteModelActionAcrossOnlineWorkersAsync(
                modelId,
                (nodeUrl, ct) => _worker.InstallModelAsync(modelId, nodeUrl, ct),
                cancellationToken).ConfigureAwait(false);
        }

        try
        {
            await _worker.InstallModelAsync(modelId, workerUrl, cancellationToken).ConfigureAwait(false);
            return Ok(new { modelId, installed = true, workerUrl });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Deletes a downloaded model and its cached TensorRT engines on the target worker (or all online workers) (Admin only).
    /// </summary>
    [HttpDelete("Models/{modelId}")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> DeleteModel(
        [FromRoute] string modelId,
        [FromQuery] string? workerUrl = null,
        CancellationToken cancellationToken = default)
    {
        if (string.Equals(workerUrl, "all", StringComparison.OrdinalIgnoreCase) && _poolRouter is not null)
        {
            return await ExecuteModelActionAcrossOnlineWorkersAsync(
                modelId,
                (nodeUrl, ct) => _worker.DeleteModelAsync(modelId, nodeUrl, ct),
                cancellationToken).ConfigureAwait(false);
        }

        try
        {
            await _worker.DeleteModelAsync(modelId, workerUrl, cancellationToken).ConfigureAwait(false);
            return Ok(new { modelId, deleted = true, workerUrl });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Compiles and caches a TensorRT engine for an installed model on the target worker (or all online workers) (Admin only).
    /// </summary>
    [HttpPost("Models/{modelId}/Engine")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> BuildEngine(
        [FromRoute] string modelId,
        [FromQuery] int gpuIndex = 0,
        [FromQuery] string precision = "auto",
        [FromQuery] string? workerUrl = null,
        CancellationToken cancellationToken = default)
    {
        if (string.Equals(workerUrl, "all", StringComparison.OrdinalIgnoreCase) && _poolRouter is not null)
        {
            return await ExecuteModelActionAcrossOnlineWorkersAsync(
                modelId,
                (nodeUrl, ct) => _worker.BuildEngineAsync(modelId, gpuIndex, precision, nodeUrl, ct),
                cancellationToken).ConfigureAwait(false);
        }

        try
        {
            await _worker.BuildEngineAsync(modelId, gpuIndex, precision, workerUrl, cancellationToken).ConfigureAwait(false);
            return Ok(new { modelId, engineReady = true, workerUrl });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Benchmarks a model on the active GPU of the target worker to determine real-time capability (Admin only).
    /// </summary>
    [HttpPost("Models/{modelId}/Benchmark")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<WorkerBenchmarkResult>> BenchmarkModel(
        [FromRoute] string modelId,
        [FromQuery] string inputProfile = "720p",
        [FromQuery] int gpuIndex = 0,
        [FromQuery] string? workerUrl = null,
        CancellationToken cancellationToken = default)
    {
        try
        {
            PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
            WorkerBenchmarkResult result = await _worker
                .BenchmarkModelAsync(modelId, inputProfile, gpuIndex, config.Precision, workerUrl, cancellationToken)
                .ConfigureAwait(false);
            return Ok(result);
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
    }

    private async Task<IActionResult> ExecuteModelActionAcrossOnlineWorkersAsync(
        string modelId,
        Func<string, CancellationToken, Task> action,
        CancellationToken cancellationToken)
    {
        List<WorkerNodeConfig> onlineNodes = await _poolRouter!
            .GetOnlineWorkersAsync(cancellationToken)
            .ConfigureAwait(false);
        if (onlineNodes.Count == 0)
        {
            return StatusCode(StatusCodes.Status502BadGateway, new { error = "No online worker nodes available." });
        }

        Task<(string Name, string Url, bool Ok, string? Error)>[] tasks = onlineNodes.Select(async node =>
        {
            string url = node.GetEffectiveUrl();
            try
            {
                await action(url, cancellationToken).ConfigureAwait(false);
                return (node.Name, url, true, (string?)null);
            }
            catch (Exception ex)
            {
                return (node.Name, url, false, (string?)ex.Message);
            }
        }).ToArray();

        (string Name, string Url, bool Ok, string? Error)[] results = await Task.WhenAll(tasks).ConfigureAwait(false);
        int succeeded = results.Count(r => r.Ok);
        var payload = new
        {
            modelId,
            succeeded,
            total = results.Length,
            results = results.Select(r => new { name = r.Name, url = r.Url, ok = r.Ok, error = r.Error })
        };

        return succeeded > 0
            ? Ok(payload)
            : StatusCode(StatusCodes.Status502BadGateway, new
            {
                error = results.FirstOrDefault(r => r.Error is not null).Error ?? "Action failed on all online workers.",
                results = payload.results
            });
    }

    /// <summary>
    /// Lists persisted pre-upscaling jobs (all jobs for admins; caller's own jobs with redacted paths for non-admins).
    /// </summary>
    [HttpGet("Jobs")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public ActionResult<List<UpscaleJob>> GetJobs()
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        List<UpscaleJob> jobs = _jobManager.GetJobs();
        if (isAdmin)
        {
            return Ok(jobs);
        }

        List<UpscaleJob> own = jobs
            .Where(j => userId != Guid.Empty && j.RequestedByUserId == userId)
            .Select(RedactJobForNonAdmin)
            .ToList();
        return Ok(own);
    }

    /// <summary>
    /// Returns a single pre-upscaling job by ID.
    /// </summary>
    [HttpGet("Jobs/{jobId}")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public ActionResult<UpscaleJob> GetJob([FromRoute] string jobId)
    {
        if (!JobManager.IsValidJobId(jobId))
        {
            return BadRequest(new { error = "Invalid job ID format." });
        }

        (Guid userId, bool isAdmin) = GetCallerIdentity();
        UpscaleJob? job = _jobManager.GetJob(jobId);
        if (job is null)
        {
            return NotFound();
        }

        if (!isAdmin && (userId == Guid.Empty || job.RequestedByUserId != userId))
        {
            return Forbid();
        }

        return Ok(isAdmin ? job : RedactJobForNonAdmin(job));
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
        if (item is null || string.IsNullOrWhiteSpace(item.Path) || !IsItemVisibleToCaller(item, userId, isAdmin))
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

        if (!isAdmin)
        {
            request.PreferredWorkerUrl = null;
        }

        UpscaleJob job;
        try
        {
            job = _jobManager.EnqueueJob(item.Id, item.Name ?? item.Id.ToString("N"), item.Path, userId, request);
        }
        catch (InvalidOperationException ex)
        {
            return BadRequest(new { error = ex.Message });
        }

        try
        {
            await _jobManager.ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
            job = _jobManager.GetJob(job.Id) ?? job;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Immediate dispatch after queueing job {JobId} failed; scheduled task will retry.", job.Id);
        }

        return Accepted(isAdmin ? job : RedactJobForNonAdmin(job));
    }

    /// <summary>
    /// Pauses a running or queued pre-upscaling job at a chunk boundary.
    /// </summary>
    [HttpPost("Jobs/{jobId}/Pause")]
    [Authorize]
    public async Task<ActionResult<UpscaleJob>> PauseJob([FromRoute] string jobId, CancellationToken cancellationToken)
    {
        ActionResult? authFailure = TryAuthorizeJobMutation(jobId, out bool isAdmin, out _);
        if (authFailure is not null)
        {
            return authFailure;
        }

        UpscaleJob? job = await _jobManager.PauseJobAsync(jobId, cancellationToken).ConfigureAwait(false);
        return job is null ? NotFound() : Ok(isAdmin ? job : RedactJobForNonAdmin(job));
    }

    /// <summary>
    /// Resumes a paused, interrupted, cancelled, or failed pre-upscaling job,
    /// preserving its saved settings and chunk cache by default (<c>applyCurrentOptions = false</c>).
    /// </summary>
    [HttpPost("Jobs/{jobId}/Resume")]
    [Authorize]
    public Task<ActionResult<UpscaleJob>> ResumeJob(
        [FromRoute] string jobId,
        [FromQuery] bool applyCurrentOptions = false,
        CancellationToken cancellationToken = default)
        => ResumeOrRetryJobCoreAsync(jobId, applyCurrentOptions, cancellationToken);

    /// <summary>
    /// Retries a failed or cancelled pre-upscaling job, preserving its saved settings and chunk cache by default.
    /// </summary>
    [HttpPost("Jobs/{jobId}/Retry")]
    [Authorize]
    public Task<ActionResult<UpscaleJob>> RetryJob(
        [FromRoute] string jobId,
        [FromQuery] bool applyCurrentOptions = false,
        CancellationToken cancellationToken = default)
        => ResumeOrRetryJobCoreAsync(jobId, applyCurrentOptions, cancellationToken);

    private async Task<ActionResult<UpscaleJob>> ResumeOrRetryJobCoreAsync(
        string jobId,
        bool applyCurrentOptions,
        CancellationToken cancellationToken)
    {
        ActionResult? authFailure = TryAuthorizeJobMutation(jobId, out bool isAdmin, out UpscaleJob? existing);
        if (authFailure is not null)
        {
            return authFailure;
        }

        string? resolvedModelId = null;
        if (applyCurrentOptions && existing is not null)
        {
            BaseItem? item = _libraryManager.GetItemById(existing.ItemId);
            if (item is not null)
            {
                ModelRecommendationResult rec = await RecommendForItemAsync(
                    item,
                    UpscaleMode.PreUpscale,
                    allowVisualCheck: false,
                    cancellationToken).ConfigureAwait(false);
                resolvedModelId = rec.RecommendedModelId;
            }
        }

        UpscaleJob? job = await _jobManager
            .ResumeJobAsync(jobId, applyCurrentOptions, resolvedModelId, cancellationToken)
            .ConfigureAwait(false);
        return job is null ? NotFound() : Ok(isAdmin ? job : RedactJobForNonAdmin(job));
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
        ActionResult? authFailure = TryAuthorizeJobMutation(jobId, out _, out _);
        if (authFailure is not null)
        {
            return authFailure;
        }

        bool found = await _jobManager.CancelJobAsync(jobId, deleteCache, cancellationToken).ConfigureAwait(false);
        return found ? Ok(new { jobId, cancelled = true, deleteCache }) : NotFound();
    }

    private ActionResult? TryAuthorizeJobMutation(string jobId, out bool isAdmin, out UpscaleJob? existing)
    {
        existing = null;
        isAdmin = false;
        if (!JobManager.IsValidJobId(jobId))
        {
            return BadRequest(new { error = "Invalid job ID format." });
        }

        (Guid userId, isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin))
        {
            return Forbid();
        }

        existing = _jobManager.GetJob(jobId);
        if (existing is null)
        {
            return NotFound();
        }

        if (!isAdmin && (userId == Guid.Empty || existing.RequestedByUserId != userId))
        {
            return Forbid();
        }

        return null;
    }

    private ActionResult? TryAuthorizeBulkJobAction(out Guid? scopedUserId)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!_jobManager.CanUserPreUpscale(userId, isAdmin) || (!isAdmin && userId == Guid.Empty))
        {
            scopedUserId = null;
            return Forbid();
        }

        scopedUserId = isAdmin ? null : userId;
        return null;
    }

    /// <summary>
    /// Removes all failed and cancelled pre-upscaling jobs from the queue (and cleans their worker caches).
    /// Administrators clear all failed/cancelled jobs; non-admin permitted users clear only their own.
    /// </summary>
    [HttpDelete("Jobs/Clear")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<IActionResult> ClearFailedAndCancelledJobs(CancellationToken cancellationToken = default)
    {
        ActionResult? authFailure = TryAuthorizeBulkJobAction(out Guid? scopedUserId);
        if (authFailure is not null)
        {
            return authFailure;
        }

        int removed = await _jobManager
            .ClearFailedAndCancelledJobsAsync(scopedUserId, cancellationToken)
            .ConfigureAwait(false);
        return Ok(new { removed });
    }

    /// <summary>
    /// Removes all completed pre-upscaling jobs from history (cleaning temp worker caches while preserving upscaled video files).
    /// Administrators clear all completed entries; non-admin permitted users clear only their own.
    /// </summary>
    [HttpDelete("Jobs/Completed")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<IActionResult> ClearCompletedJobs(CancellationToken cancellationToken = default)
    {
        ActionResult? authFailure = TryAuthorizeBulkJobAction(out Guid? scopedUserId);
        if (authFailure is not null)
        {
            return authFailure;
        }

        int removed = await _jobManager
            .ClearCompletedJobsAsync(scopedUserId, cancellationToken)
            .ConfigureAwait(false);
        return Ok(new { removed });
    }

    /// <summary>
    /// Removes a single completed pre-upscaling job entry from history (preserving upscaled video files).
    /// </summary>
    [HttpDelete("Jobs/Completed/{jobId}")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<IActionResult> RemoveCompletedJob(
        [FromRoute] string jobId,
        CancellationToken cancellationToken = default)
    {
        ActionResult? authFailure = TryAuthorizeJobMutation(jobId, out _, out _);
        if (authFailure is not null)
        {
            return authFailure;
        }

        try
        {
            bool removed = await _jobManager.RemoveCompletedJobAsync(jobId, cancellationToken).ConfigureAwait(false);
            return removed ? Ok(new { jobId, removed = true }) : NotFound();
        }
        catch (InvalidOperationException ex)
        {
            return BadRequest(new { error = ex.Message });
        }
    }

    /// <summary>
    /// Stops and cancels all active, paused, and queued pre-upscaling jobs.
    /// Administrators stop all jobs; non-admin permitted users stop only their own.
    /// </summary>
    [HttpPost("Jobs/StopAll")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<IActionResult> StopAllJobs(
        [FromQuery] bool deleteCache = false,
        CancellationToken cancellationToken = default)
    {
        ActionResult? authFailure = TryAuthorizeBulkJobAction(out Guid? scopedUserId);
        if (authFailure is not null)
        {
            return authFailure;
        }

        int stopped = await _jobManager
            .CancelAllActiveJobsAsync(deleteCache, scopedUserId, cancellationToken)
            .ConfigureAwait(false);
        return Ok(new { stopped, deleteCache });
    }

    /// <summary>
    /// Resumes all paused, interrupted, cancelled, and failed pre-upscaling jobs,
    /// preserving each job's saved settings and chunk cache by default (<c>applyCurrentOptions = false</c>).
    /// </summary>
    [HttpPost("Jobs/ResumeAll")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<IActionResult> ResumeAllJobs(
        [FromQuery] bool applyCurrentOptions = false,
        CancellationToken cancellationToken = default)
    {
        ActionResult? authFailure = TryAuthorizeBulkJobAction(out Guid? scopedUserId);
        if (authFailure is not null)
        {
            return authFailure;
        }

        Func<UpscaleJob, CancellationToken, Task<string?>>? modelResolver = null;
        if (applyCurrentOptions)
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
                _logger.LogDebug(ex, "Worker model/benchmark fetch skipped during ResumeAll.");
            }

            modelResolver = (job, _ct) =>
            {
                BaseItem? item = _libraryManager.GetItemById(job.ItemId);
                if (item is null)
                {
                    return Task.FromResult<string?>(null);
                }

                ContentClassificationResult cls = _classifier.Classify(ContentMetadataSnapshot.FromBaseItem(item));
                ModelRecommendationResult rec = _recommender.Recommend(
                    cls,
                    SourceVideoMetrics.FromBaseItem(item),
                    UpscaleMode.PreUpscale,
                    models,
                    benchmarks,
                    config);
                return Task.FromResult<string?>(rec.RecommendedModelId);
            };
        }

        int resumed = await _jobManager
            .ResumeAllJobsAsync(applyCurrentOptions, modelResolver, scopedUserId, cancellationToken)
            .ConfigureAwait(false);
        return Ok(new { resumed, applyCurrentOptions });
    }

    /// <summary>
    /// Splits all currently queued/interrupted batch jobs across eligible batch-capable worker hosts
    /// (strictly excluding workers locked to Real-Time Only) and triggers immediate dispatch (Admin only).
    /// </summary>
    [HttpPost("Jobs/Distribute")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<QueueDistributionResult>> DistributeQueuedJobs(
        [FromQuery] string? mode = null,
        CancellationToken cancellationToken = default)
    {
        QueueDistributionResult result = await _jobManager
            .DistributeQueuedJobsAsync(mode, cancellationToken)
            .ConfigureAwait(false);
        return Ok(result);
    }

    /// <summary>
    /// Assigns (or clears) a target batch worker host for any non-completed job, including actively
    /// running jobs which are stopped cleanly on the previous host and migrated to the target host (Admin only).
    /// Strictly rejects hosts locked to Real-Time Only.
    /// </summary>
    [HttpPost("Jobs/{jobId}/AssignWorker")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<UpscaleJob>> AssignJobWorker(
        [FromRoute] string jobId,
        [FromBody] AssignJobWorkerRequest request,
        CancellationToken cancellationToken = default)
    {
        if (!JobManager.IsValidJobId(jobId))
        {
            return BadRequest(new { error = "Invalid job ID format." });
        }

        try
        {
            UpscaleJob? updated = await _jobManager
                .AssignJobWorkerAsync(jobId, request?.WorkerUrl, cancellationToken)
                .ConfigureAwait(false);
            return updated is null ? NotFound() : Ok(updated);
        }
        catch (InvalidOperationException ex)
        {
            return BadRequest(new { error = ex.Message });
        }
    }

    /// <summary>
    /// Bulk-reassigns queued (and optionally active/running) jobs to another batch-capable worker host
    /// or back to Auto dispatch (Admin only). Strictly rejects hosts locked to Real-Time Only.
    /// </summary>
    [HttpPost("Jobs/ReassignWorker")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    public async Task<ActionResult<BulkReassignWorkerResult>> ReassignJobsWorker(
        [FromBody] BulkReassignJobsWorkerRequest request,
        CancellationToken cancellationToken = default)
    {
        try
        {
            BulkReassignWorkerResult result = await _jobManager
                .ReassignJobsWorkerAsync(
                    request?.TargetWorkerUrl,
                    request?.JobIds,
                    request?.SourceWorkerUrl,
                    request?.IncludeActive ?? false,
                    cancellationToken)
                .ConfigureAwait(false);
            return Ok(result);
        }
        catch (InvalidOperationException ex)
        {
            return BadRequest(new { error = ex.Message });
        }
    }

    /// <summary>
    /// Scans the chunk cache across all configured worker hosts so administrators can inspect
    /// saved job settings, completed chunks, and manually resume any cached run (Admin only).
    /// </summary>
    [HttpGet("Cache")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<WorkerPoolCacheResponseDto>> ListWorkerCaches(
        CancellationToken cancellationToken = default)
    {
        WorkerPoolCacheSnapshot snapshot = await _worker
            .GetAllWorkerCachesAsync(cancellationToken)
            .ConfigureAwait(false);
        Dictionary<string, UpscaleJob> trackedById = _jobManager
            .GetJobs()
            .ToDictionary(j => j.Id, StringComparer.Ordinal);

        var items = new List<WorkerCacheItemDto>(snapshot.Entries.Count);
        foreach (WorkerCacheEntry entry in snapshot.Entries)
        {
            trackedById.TryGetValue(entry.JobId, out UpscaleJob? tracked);
            (Guid resolvedItemId, string itemName, string jellyfinSource) = ResolveCachedItemContext(entry, tracked);

            items.Add(new WorkerCacheItemDto
            {
                JobId = entry.JobId,
                WorkerName = entry.WorkerName,
                WorkerUrl = entry.WorkerUrl,
                ItemId = resolvedItemId,
                ItemName = itemName,
                SourcePath = jellyfinSource,
                WorkerSourcePath = entry.SourcePath,
                OutputPath = !string.IsNullOrWhiteSpace(entry.JellyfinOutputPath) ? entry.JellyfinOutputPath : entry.OutputPath,
                SourceExists = entry.SourceExists,
                State = entry.State,
                CompletedChunks = entry.CompletedChunks,
                TotalChunks = entry.TotalChunks,
                ProgressPercent = entry.ProgressPercent,
                CacheSizeBytes = entry.CacheSizeBytes,
                IsRunning = entry.IsRunning,
                Resumable = entry.Resumable,
                TrackedInQueue = tracked is not null,
                TrackedState = tracked?.State.ToString(),
                Settings = entry.Settings,
                ActiveBackend = entry.ActiveBackend,
                ActiveDevice = entry.ActiveDevice,
                ActivePrecision = entry.ActivePrecision,
                ActiveEncoder = entry.ActiveEncoder,
                Error = entry.Error,
                CreatedAt = entry.CreatedAt,
                UpdatedAt = entry.UpdatedAt
            });
        }

        return Ok(new WorkerPoolCacheResponseDto
        {
            WorkersScanned = snapshot.WorkersScanned,
            OfflineWorkers = snapshot.OfflineWorkers,
            TotalBytes = snapshot.TotalBytes,
            Entries = items
        });
    }

    /// <summary>
    /// Manually resumes a specific cached job from a worker host, restoring its exact saved
    /// settings and pinning execution to the worker holding its chunk cache (Admin only).
    /// </summary>
    [HttpPost("Cache/Resume")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<UpscaleJob>> ResumeFromWorkerCache(
        [FromBody] ResumeFromCacheRequest request,
        CancellationToken cancellationToken = default)
    {
        if (request is null || !JobManager.IsValidJobId(request.JobId))
        {
            return BadRequest(new { error = "Invalid job ID format." });
        }

        WorkerPoolCacheSnapshot snapshot = await _worker
            .GetAllWorkerCachesAsync(cancellationToken)
            .ConfigureAwait(false);
        string? normalizedTargetUrl = string.IsNullOrWhiteSpace(request.WorkerUrl)
            ? null
            : request.WorkerUrl.Trim().TrimEnd('/');

        WorkerCacheEntry? entry = snapshot.Entries.FirstOrDefault(e =>
            string.Equals(e.JobId, request.JobId, StringComparison.Ordinal) &&
            (normalizedTargetUrl is null ||
             string.Equals(e.WorkerUrl.TrimEnd('/'), normalizedTargetUrl, StringComparison.OrdinalIgnoreCase)));

        if (entry is null)
        {
            return NotFound(new { error = $"Cached job '{request.JobId}' was not found on the requested worker." });
        }

        UpscaleJob? tracked = _jobManager.GetJob(entry.JobId);
        (Guid itemId, string itemName, _) = ResolveCachedItemContext(entry, tracked);
        (Guid userId, bool _) = GetCallerIdentity();

        try
        {
            UpscaleJob resumed = await _jobManager
                .ResumeFromWorkerCacheAsync(entry, itemId, itemName, userId, cancellationToken)
                .ConfigureAwait(false);
            return Ok(resumed);
        }
        catch (InvalidOperationException ex)
        {
            return BadRequest(new { error = ex.Message });
        }
    }

    /// <summary>
    /// Deletes a non-running cached job directory from the specified worker host (Admin only).
    /// </summary>
    [HttpDelete("Cache/{jobId}")]
    [Authorize(Policy = "RequiresElevation")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<IActionResult> DeleteWorkerCache(
        [FromRoute] string jobId,
        [FromQuery] string? workerUrl = null,
        CancellationToken cancellationToken = default)
    {
        if (!JobManager.IsValidJobId(jobId))
        {
            return BadRequest(new { error = "Invalid job ID format." });
        }

        try
        {
            bool deleted = await _worker
                .DeleteWorkerCacheAsync(jobId, workerUrl, cancellationToken)
                .ConfigureAwait(false);
            return deleted
                ? Ok(new { jobId, deleted = true, workerUrl })
                : NotFound(new { error = $"Cache entry '{jobId}' not found." });
        }
        catch (Exception ex)
        {
            return StatusCode(StatusCodes.Status409Conflict, new { error = ex.Message });
        }
    }

    /// <summary>
    /// Scans Jellyfin video libraries to report present media, resolutions, content classes,
    /// existing upscaled versions, and active queue state (Admin only).
    /// </summary>
    [HttpGet("Scanner")]
    [Authorize(Policy = "RequiresElevation")]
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
        [FromQuery] int? preferredModelScale = null,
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
            PreferredModelScale = preferredModelScale,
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
            if (item is null || string.IsNullOrWhiteSpace(item.Path) || !IsItemVisibleToCaller(item, userId, isAdmin))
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

            SourceVideoMetrics metrics = SourceVideoMetrics.FromBaseItem(item);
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
                PluginConfiguration effectiveConfig = MediaScanner.BuildEffectiveConfigForScale(
                    config,
                    request.PreferredModelScale);
                ContentClassificationResult cls = _classifier.Classify(ContentMetadataSnapshot.FromBaseItem(item));
                ModelRecommendationResult rec = _recommender.Recommend(
                    cls,
                    metrics,
                    UpscaleMode.PreUpscale,
                    models,
                    benchmarks,
                    effectiveConfig);
                resolvedModelId = rec.RecommendedModelId;
            }

            var jobReq = new EnqueueJobRequest
            {
                ItemId = itemId,
                ModelId = resolvedModelId,
                TargetHeight = targetHeight,
                Codec = request.Codec,
                Cq = request.Cq,
                OutputMode = request.OutputMode,
                Deinterlace = request.Deinterlace,
                BitDepth = request.BitDepth,
                BypassScheduleWindow = request.BypassScheduleWindow ?? true,
                PreferredWorkerUrl = isAdmin ? request.PreferredWorkerUrl : null
            };

            UpscaleJob job;
            try
            {
                job = _jobManager.EnqueueJob(item.Id, displayName, item.Path, userId, jobReq);
            }
            catch (InvalidOperationException ex)
            {
                return BadRequest(new { error = ex.Message });
            }

            activeItemIds.Add(itemId);
            response.Queued.Add(isAdmin ? job : RedactJobForNonAdmin(job));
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
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        BaseItem? item = _libraryManager.GetItemById(itemId);
        if (item is null || !IsItemVisibleToCaller(item, userId, isAdmin))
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
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public async Task<ActionResult<StartRealtimeSessionResultDto>> StartRealtimeSession(
        [FromBody] StartRealtimeUpscaleRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (userId == Guid.Empty)
        {
            return Forbid();
        }

        BaseItem? item = _libraryManager.GetItemById(request.ItemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path) || !IsItemVisibleToCaller(item, userId, isAdmin))
        {
            return NotFound(new { error = $"Library item {request.ItemId} not found or has no media path." });
        }

        try
        {
            RealtimeSessionRecord session = await _sessionManager.StartSessionAsync(
                item.Id,
                item.Path,
                userId,
                ContentMetadataSnapshot.FromBaseItem(item),
                SourceVideoMetrics.FromBaseItem(item),
                request,
                cancellationToken).ConfigureAwait(false);
            return Created(session.PlaylistUrl, StartRealtimeSessionResultDto.FromRecord(session));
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
    /// Lists active real-time AI upscaling sessions (all sessions for admins; caller's own sessions for non-admins).
    /// </summary>
    [HttpGet("Sessions")]
    [Authorize]
    public async Task<ActionResult<IReadOnlyList<RealtimeSessionRecord>>> GetRealtimeSessions(
        CancellationToken cancellationToken = default)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        List<RealtimeSessionRecord> visible = _sessionManager.GetActiveSessions()
            .Where(s => isAdmin || (userId != Guid.Empty && s.UserId == userId))
            .ToList();

        if (visible.Count > 0)
        {
            await Task.WhenAll(visible.Select(s =>
                _sessionManager.RefreshSessionTelemetryAsync(s, TimeSpan.FromSeconds(2), cancellationToken)))
                .ConfigureAwait(false);
        }

        if (isAdmin)
        {
            return Ok(visible);
        }

        return Ok(visible.Select(RedactRealtimeSessionForNonAdmin).ToList());
    }

    /// <summary>
    /// Seeks an active real-time AI upscaling session to a new timestamp.
    /// </summary>
    [HttpPost("Sessions/{sessionId}/Seek")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<RealtimeSessionRecord>> SeekRealtimeSession(
        [FromRoute] string sessionId,
        [FromBody] SeekRealtimeRequest request,
        CancellationToken cancellationToken)
    {
        RealtimeSessionRecord? existing = _sessionManager.GetSession(sessionId);
        if (existing is null)
        {
            return NotFound();
        }

        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!isAdmin && (userId == Guid.Empty || existing.UserId != userId))
        {
            return Forbid();
        }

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
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<IActionResult> StopRealtimeSession(
        [FromRoute] string sessionId,
        CancellationToken cancellationToken)
    {
        RealtimeSessionRecord? existing = _sessionManager.GetSession(sessionId);
        if (existing is null)
        {
            return NotFound();
        }

        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (!isAdmin && (userId == Guid.Empty || existing.UserId != userId))
        {
            return Forbid();
        }

        bool stopped = await _sessionManager.StopSessionAsync(sessionId, cancellationToken).ConfigureAwait(false);
        return stopped ? Ok(new { sessionId, stopped = true }) : NotFound();
    }

    /// <summary>
    /// Returns the caller's active playback state (works on both Jellyfin Web and Jellyfin Media Player / mpv,
    /// including for non-admin users who cannot list all server sessions).
    /// </summary>
    [HttpGet("Playback/Current")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<CurrentPlaybackStateDto>> GetCurrentPlayback(
        [FromQuery] string? deviceId = null,
        CancellationToken cancellationToken = default)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        SessionInfo? session = FindCallerPlaybackSession(userId, deviceId);
        if (session?.NowPlayingItem is null)
        {
            return Ok(new CurrentPlaybackStateDto { HasActivePlayback = false });
        }

        Guid itemId = session.NowPlayingItem.Id;
        string? mediaSourceId = session.PlayState?.MediaSourceId;
        RealtimeSessionRecord? activeRt = _sessionManager.GetActiveSessionForItem(itemId, userId, deviceId ?? session.DeviceId);

        if (activeRt is not null)
        {
            await _sessionManager
                .RefreshSessionTelemetryAsync(activeRt, TimeSpan.FromMilliseconds(1500), cancellationToken)
                .ConfigureAwait(false);
        }

        bool isAiActive = (!string.IsNullOrWhiteSpace(mediaSourceId) &&
            mediaSourceId.StartsWith(UpscaleMediaSourceProvider.MediaSourceIdPrefix, StringComparison.OrdinalIgnoreCase))
            || activeRt is not null;

        if (!string.IsNullOrWhiteSpace(mediaSourceId) && !isAiActive)
        {
            _sessionManager.RememberOriginalMediaSource(userId, itemId, mediaSourceId, deviceId ?? session.DeviceId);
        }

        BaseItem? libraryItem = _libraryManager.GetItemById(itemId);
        IReadOnlyList<MediaStream> itemStreams = libraryItem is not null ? libraryItem.GetMediaStreams() : [];
        int? currentSubIndex = session.PlayState?.SubtitleStreamIndex;
        (_, _, int? currentBurnSubIndex, List<int> bitmapSubIndices) = RealtimeSessionManager.ResolveStreamMappings(
            itemStreams,
            session.PlayState?.AudioStreamIndex,
            currentSubIndex);

        SourceVideoMetrics metrics = libraryItem is not null
            ? SourceVideoMetrics.FromBaseItem(libraryItem, itemStreams)
            : new SourceVideoMetrics
            {
                Width = session.NowPlayingItem.Width ?? 0,
                Height = session.NowPlayingItem.Height ?? 0
            };

        long runTimeTicks = libraryItem?.RunTimeTicks ?? session.NowPlayingItem.RunTimeTicks ?? 0;
        long rawSessionTicks = session.PlayState?.PositionTicks ?? 0;
        long absolutePositionTicks = activeRt is not null
            ? (activeRt.LastReportedAbsoluteTicks > 0
                ? activeRt.LastReportedAbsoluteTicks
                : activeRt.ComputeAbsolutePositionTicks(rawSessionTicks, positionIsAbsolute: activeRt.UsesInPlacePlayer))
            : rawSessionTicks;

        RealtimeSessionRecord? exposedRt = activeRt is null
            ? null
            : (isAdmin ? activeRt : RedactRealtimeSessionForNonAdmin(activeRt));

        return Ok(new CurrentPlaybackStateDto
        {
            HasActivePlayback = true,
            JellyfinSessionId = session.Id,
            Client = session.Client,
            DeviceName = session.DeviceName,
            SupportsRemoteControl = session.SupportsRemoteControl,
            ItemId = itemId,
            ItemName = session.NowPlayingItem.Name ?? libraryItem?.Name ?? string.Empty,
            SourceWidth = metrics.Width,
            SourceHeight = metrics.Height,
            SourceFps = activeRt is not null && activeRt.SourceFps > 0 ? activeRt.SourceFps : Math.Round(metrics.Fps, 2),
            RunTimeTicks = runTimeTicks,
            PositionTicks = rawSessionTicks,
            AbsolutePositionTicks = absolutePositionTicks,
            IsPaused = session.PlayState?.IsPaused ?? false,
            MediaSourceId = mediaSourceId,
            AudioStreamIndex = session.PlayState?.AudioStreamIndex,
            SubtitleStreamIndex = currentSubIndex,
            ActiveSubtitleIsBitmap = currentBurnSubIndex.HasValue,
            BitmapSubtitleIndices = bitmapSubIndices,
            IsAiUpscaleActive = isAiActive,
            UsesInPlacePlayer = activeRt?.UsesInPlacePlayer ?? false,
            ServiceFps = activeRt?.ServiceFps ?? 0.0,
            AvgFps = activeRt?.AvgFps ?? 0.0,
            FramesProcessed = activeRt?.FramesProcessed ?? 0,
            ActiveBackend = activeRt?.ActiveBackend,
            WorkerName = activeRt?.WorkerName,
            WorkerId = activeRt?.WorkerId,
            ActiveRealtimeSession = exposedRt,
            OriginalMediaSourceId = _sessionManager.GetOriginalMediaSource(userId, itemId)
        });
    }

    /// <summary>
    /// Starts the real-time AI upscaling HLS session on the GPU worker with user-chosen options,
    /// activates the PlaybackInfo stream router for this item, and switches the active player
    /// (Jellyfin Media Player / mpv or Jellyfin Web) using the item's real GUID.
    /// </summary>
    [HttpPost("Playback/Switch")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    [ProducesResponseType(StatusCodes.Status502BadGateway)]
    public async Task<ActionResult<SwitchPlaybackResultDto>> SwitchRealtimePlayback(
        [FromBody] SwitchRealtimePlaybackRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (userId == Guid.Empty)
        {
            return Forbid();
        }

        bool requireActive = !request.PreferInPlaceSwap;
        SessionInfo? session = FindCallerPlaybackSession(userId, request.DeviceId, requireActivePlayback: requireActive);

        Guid itemId = request.ItemId != Guid.Empty
            ? request.ItemId
            : (session?.NowPlayingItem?.Id ?? Guid.Empty);
        if (itemId == Guid.Empty)
        {
            return NotFound(new { error = "No active playback item found for this client." });
        }

        BaseItem? item = _libraryManager.GetItemById(itemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path) || !IsItemVisibleToCaller(item, userId, isAdmin))
        {
            return NotFound(new { error = $"Library item {itemId} not found or has no media path." });
        }

        if (requireActive && (session is null || session.NowPlayingItem?.Id != itemId))
        {
            return Conflict(new { error = "Playback is no longer active.", aborted = true });
        }

        string effectiveDeviceId = !string.IsNullOrWhiteSpace(request.DeviceId)
            ? request.DeviceId.Trim()
            : (session?.DeviceId ?? string.Empty);

        string? currentMediaSourceId = session?.PlayState?.MediaSourceId;
        if (!string.IsNullOrWhiteSpace(currentMediaSourceId) &&
            !currentMediaSourceId.StartsWith(UpscaleMediaSourceProvider.MediaSourceIdPrefix, StringComparison.OrdinalIgnoreCase))
        {
            _sessionManager.RememberOriginalMediaSource(userId, itemId, currentMediaSourceId, effectiveDeviceId);
        }

        // Preserve real source timestamp even when changing options mid-stream on an active AI session,
        // and guard against transcoded HTML5 video.currentTime resetting near 0s on mid-video switches.
        RealtimeSessionRecord? priorSession = _sessionManager.GetActiveSessionForItem(itemId, userId, effectiveDeviceId);
        long clientTicks = request.PositionTicks is > 0 ? request.PositionTicks.Value : 0;
        long sessionTicks = session?.PlayState?.PositionTicks ?? 0;
        long absoluteSourceTicks = ResolveAbsolutePlaybackTicks(
            priorSession,
            clientTicks,
            request.PositionIsAbsolute,
            sessionTicks,
            item.RunTimeTicks,
            guardHtml5ZeroReset: true);

        _logger.LogInformation(
            "Switching item {ItemId} to real-time AI upscale at {StartSeconds:0.1f}s (preferInPlace={PreferInPlace}, posAbsolute={PosAbs}, clientTicks={ClientTicks}, sessionTicks={SessionTicks}, priorSession={HasPrior}).",
            itemId,
            absoluteSourceTicks / (double)TimeSpan.TicksPerSecond,
            request.PreferInPlaceSwap,
            request.PositionIsAbsolute,
            clientTicks,
            sessionTicks,
            priorSession is not null);

        PlaybackOwnerKey ownerKey = PlaybackOwnerKey.Create(userId, effectiveDeviceId, itemId);
        OwnerSlot slot = _sessionManager.GetOrCreateOwnerSlot(ownerKey);
        long generation = slot.NextGeneration();
        using CancellationTokenSource provisioningCts = slot.BeginProvisioningCts(cancellationToken);

        string? supersededPlaySessionId = !string.IsNullOrWhiteSpace(request.PlaySessionId)
            ? request.PlaySessionId
            : _sessionManager.GetLivePlaySessionId(userId, effectiveDeviceId, itemId);

        // Release any previous AI session for this item+device before starting the new resolution/model on the GPU.
        await _sessionManager
            .StopSessionsForItemAsync(itemId, userId, effectiveDeviceId, provisioningCts.Token)
            .ConfigureAwait(false);

        string? realMediaSourceId = _sessionManager.GetOriginalMediaSource(userId, itemId, effectiveDeviceId);
        IReadOnlyList<MediaStream> itemStreams = item.GetMediaStreams();
        int? activeAudioIndex = RealtimeSessionManager.ResolveDefaultAudioStreamIndex(
            itemStreams,
            session?.PlayState?.AudioStreamIndex);
        int? rawSubIndex = request.SubtitleStreamIndex.HasValue
            ? (request.SubtitleStreamIndex.Value >= 0 ? request.SubtitleStreamIndex.Value : null)
            : session?.PlayState?.SubtitleStreamIndex;
        int? activeSubIndex = rawSubIndex is >= 0 ? rawSubIndex : null;

        bool hasAudio = itemStreams.Any(s => s.Type == MediaStreamType.Audio);
        (int? audioOrdinal, int? burnSubOrdinal, int? burnedSubStreamIndex, List<int> bitmapSubIndices) =
            RealtimeSessionManager.ResolveStreamMappings(itemStreams, activeAudioIndex, activeSubIndex);

        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        string effectiveCodec = RealtimeSessionManager.ResolvePreferredCodec(
            request.Codec,
            config.RealtimeCodec,
            request.PreferInPlaceSwap ? request.SupportedCodecs : null);

        string effectiveAudioPolicy = request.PreferInPlaceSwap &&
            string.Equals(request.AudioPolicy, "none", StringComparison.OrdinalIgnoreCase)
            ? "none"
            : "copy";

        long runTimeTicks = item.RunTimeTicks ?? session?.NowPlayingItem?.RunTimeTicks ?? 0;

        RealtimeSessionRecord rtRecord;
        try
        {
            rtRecord = await _sessionManager.StartSessionAsync(
                item.Id,
                item.Path,
                userId,
                ContentMetadataSnapshot.FromBaseItem(item),
                SourceVideoMetrics.FromBaseItem(item, itemStreams),
                new StartRealtimeUpscaleRequest
                {
                    ItemId = item.Id,
                    PositionTicks = absoluteSourceTicks,
                    TargetWidth = request.TargetWidth,
                    TargetHeight = request.TargetHeight,
                    ModelId = request.ModelId,
                    Codec = effectiveCodec,
                    Precision = request.Precision,
                    PreferredWorker = request.PreferredWorker,
                    Deinterlace = request.Deinterlace,
                    DedupMode = request.DedupMode,
                    AudioPolicy = effectiveAudioPolicy,
                    MediaSourceId = realMediaSourceId ?? item.Id.ToString("N"),
                    AudioStreamIndex = activeAudioIndex,
                    AudioStreamOrdinal = audioOrdinal,
                    SubtitleStreamIndex = activeSubIndex,
                    BurnSubtitleOrdinal = burnSubOrdinal,
                    BurnedSubtitleStreamIndex = burnedSubStreamIndex,
                    RunTimeTicks = runTimeTicks,
                    UsesInPlacePlayer = request.PreferInPlaceSwap,
                    DeviceId = effectiveDeviceId,
                    JellyfinSessionId = session?.Id,
                    ClientInstanceId = request.ClientInstanceId,
                    SupersededPlaySessionId = supersededPlaySessionId,
                    BoundPlaySessionId = request.PreferInPlaceSwap ? supersededPlaySessionId : null,
                    Mode = request.PreferInPlaceSwap ? RealtimeSessionMode.WebOverlay : RealtimeSessionMode.SessionSwitch,
                    Generation = generation,
                    LookaheadSegments = 1
                },
                provisioningCts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            slot.EndProvisioningCts(provisioningCts);
            return Conflict(new { error = "Playback closed during warmup.", aborted = true });
        }
        catch (InvalidOperationException ex)
        {
            slot.EndProvisioningCts(provisioningCts);
            int statusCode = ex.Message.Contains("limit", StringComparison.OrdinalIgnoreCase)
                || ex.Message.Contains("maximum", StringComparison.OrdinalIgnoreCase)
                ? StatusCodes.Status429TooManyRequests
                : StatusCodes.Status400BadRequest;
            return StatusCode(statusCode, new { error = ex.Message });
        }
        catch (Exception ex)
        {
            slot.EndProvisioningCts(provisioningCts);
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }

        // Post-warmup generation & active-playback fence: NEVER emit PlayNow after user closed playback!
        if (provisioningCts.IsCancellationRequested || !_sessionManager.IsGenerationCurrent(ownerKey, generation))
        {
            slot.EndProvisioningCts(provisioningCts);
            await _sessionManager.StopSessionAsync(rtRecord.SessionId, CancellationToken.None).ConfigureAwait(false);
            return Conflict(new { error = "Playback closed during warmup.", aborted = true });
        }

        bool switchedViaSession = false;

        if (!request.PreferInPlaceSwap)
        {
            SessionInfo? liveSession = FindCallerPlaybackSession(userId, effectiveDeviceId, requireActivePlayback: true);
            if (liveSession is null || liveSession.NowPlayingItem?.Id != itemId)
            {
                slot.EndProvisioningCts(provisioningCts);
                await _sessionManager.StopSessionAsync(rtRecord.SessionId, CancellationToken.None).ConfigureAwait(false);
                return Conflict(new { error = "Playback closed during warmup.", aborted = true });
            }

            rtRecord.UsesInPlacePlayer = false;
            rtRecord.Mode = RealtimeSessionMode.SessionSwitch;
            rtRecord.State = RealtimeSessionState.AwaitingSwitchAttach;
            rtRecord.AttachDeadlineUtc = DateTime.UtcNow.AddSeconds(15);
            rtRecord.SwitchGraceUntilUtc = DateTime.UtcNow.AddSeconds(15);

            if (!request.DeferPlayCommand)
            {
                try
                {
                    PlayRequest playReq = BuildQueuePreservingPlayRequest(
                        liveSession,
                        itemId,
                        realMediaSourceId,
                        startPositionTicks: rtRecord.UsesVodTimeline ? absoluteSourceTicks : 0,
                        audioStreamIndex: activeAudioIndex,
                        subtitleStreamIndex: activeSubIndex,
                        controllingUserId: userId);

                    await _jellyfinSessions.SendPlayCommand(
                        liveSession.Id,
                        liveSession.Id,
                        playReq,
                        cancellationToken).ConfigureAwait(false);
                    switchedViaSession = true;
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "SendPlayCommand failed for session {SessionId}; returning direct playlist info for client fallback.", liveSession.Id);
                }
            }
        }

        slot.EndProvisioningCts(provisioningCts);

        return Ok(new SwitchPlaybackResultDto
        {
            SwitchedViaSession = switchedViaSession,
            InPlaceSwapReady = request.PreferInPlaceSwap,
            JellyfinSessionId = session?.Id,
            Client = session?.Client,
            ItemId = itemId,
            SessionId = rtRecord.SessionId,
            PlaylistUrl = rtRecord.PlaylistUrl,
            StopUrl = rtRecord.StopUrl,
            HeartbeatUrl = rtRecord.HeartbeatUrl,
            MediaSourceId = realMediaSourceId ?? itemId.ToString("N"),
            PositionTicks = absoluteSourceTicks,
            StartSeconds = rtRecord.StartSeconds,
            RunTimeTicks = rtRecord.RunTimeTicks,
            SegmentSeconds = rtRecord.SegmentSeconds,
            TotalSegments = rtRecord.TotalSegments,
            VodTimeline = rtRecord.UsesVodTimeline,
            HasAudio = !string.Equals(effectiveAudioPolicy, "none", StringComparison.OrdinalIgnoreCase) && hasAudio,
            VideoOnlyOverlay = string.Equals(effectiveAudioPolicy, "none", StringComparison.OrdinalIgnoreCase),
            BurnedSubtitleStreamIndex = burnedSubStreamIndex,
            BitmapSubtitleIndices = bitmapSubIndices,
            TargetWidth = rtRecord.OutputWidth,
            TargetHeight = rtRecord.OutputHeight,
            ModelId = rtRecord.ModelId,
            ModelExplanation = rtRecord.ModelExplanation,
            Codec = rtRecord.Codec,
            Precision = rtRecord.Precision,
            DedupMode = rtRecord.DedupMode,
            WorkerId = rtRecord.WorkerId,
            WorkerName = rtRecord.WorkerName,
            ServiceFps = rtRecord.ServiceFps,
            SourceFps = rtRecord.SourceFps,
            ActiveBackend = rtRecord.ActiveBackend
        });
    }

    /// <summary>
    /// Second phase of JMP's pause-first switch: re-verifies playback is still open and dispatches
    /// a queue-preserving <c>PlayNow</c> command pointing at the already-warmed Full-VOD session.
    /// </summary>
    [HttpPost("Playback/CommitSwitch")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status409Conflict)]
    public async Task<ActionResult<SwitchPlaybackResultDto>> CommitRealtimeSwitch(
        [FromBody] CommitSwitchRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (userId == Guid.Empty)
        {
            return Forbid();
        }

        RealtimeSessionRecord? rtRecord = !string.IsNullOrWhiteSpace(request.SessionId)
            ? _sessionManager.GetSession(request.SessionId)
            : (request.ItemId != Guid.Empty ? _sessionManager.GetActiveSessionForItem(request.ItemId, userId, request.DeviceId) : null);
        if (rtRecord is null || rtRecord.IsStopped)
        {
            return NotFound(new { error = "Active real-time AI upscale session not found." });
        }

        if (!isAdmin && rtRecord.UserId != userId)
        {
            return Forbid();
        }

        string effectiveDeviceId = !string.IsNullOrWhiteSpace(request.DeviceId)
            ? request.DeviceId.Trim()
            : rtRecord.DeviceId;
        SessionInfo? liveSession = FindCallerPlaybackSession(userId, effectiveDeviceId, requireActivePlayback: true);
        if (liveSession is null || liveSession.NowPlayingItem?.Id != rtRecord.ItemId)
        {
            await _sessionManager.StopSessionAsync(rtRecord.SessionId, CancellationToken.None).ConfigureAwait(false);
            return Conflict(new { error = "Playback is no longer active.", aborted = true });
        }

        long targetTicks = request.PositionTicks is > 0
            ? request.PositionTicks.Value
            : rtRecord.StartPositionTicks;
        string? realMediaSourceId = _sessionManager.GetOriginalMediaSource(userId, rtRecord.ItemId, effectiveDeviceId)
            ?? rtRecord.MediaSourceId;

        rtRecord.Mode = RealtimeSessionMode.SessionSwitch;
        rtRecord.UsesInPlacePlayer = false;
        rtRecord.State = RealtimeSessionState.AwaitingSwitchAttach;
        rtRecord.AttachDeadlineUtc = DateTime.UtcNow.AddSeconds(15);
        rtRecord.SwitchGraceUntilUtc = DateTime.UtcNow.AddSeconds(15);

        PlayRequest playReq = BuildQueuePreservingPlayRequest(
            liveSession,
            rtRecord.ItemId,
            realMediaSourceId,
            startPositionTicks: rtRecord.UsesVodTimeline ? targetTicks : 0,
            audioStreamIndex: rtRecord.AudioStreamIndex,
            subtitleStreamIndex: rtRecord.SubtitleStreamIndex,
            controllingUserId: userId);

        await _jellyfinSessions.SendPlayCommand(
            liveSession.Id,
            liveSession.Id,
            playReq,
            cancellationToken).ConfigureAwait(false);

        return Ok(new SwitchPlaybackResultDto
        {
            SwitchedViaSession = true,
            InPlaceSwapReady = false,
            JellyfinSessionId = liveSession.Id,
            Client = liveSession.Client,
            ItemId = rtRecord.ItemId,
            SessionId = rtRecord.SessionId,
            PlaylistUrl = rtRecord.PlaylistUrl,
            StopUrl = rtRecord.StopUrl,
            HeartbeatUrl = rtRecord.HeartbeatUrl,
            MediaSourceId = realMediaSourceId ?? rtRecord.ItemId.ToString("N"),
            PositionTicks = targetTicks,
            StartSeconds = rtRecord.StartSeconds,
            RunTimeTicks = rtRecord.RunTimeTicks,
            SegmentSeconds = rtRecord.SegmentSeconds,
            TotalSegments = rtRecord.TotalSegments,
            VodTimeline = rtRecord.UsesVodTimeline,
            TargetWidth = rtRecord.OutputWidth,
            TargetHeight = rtRecord.OutputHeight,
            ModelId = rtRecord.ModelId,
            ModelExplanation = rtRecord.ModelExplanation,
            Codec = rtRecord.Codec,
            Precision = rtRecord.Precision,
            DedupMode = rtRecord.DedupMode,
            WorkerId = rtRecord.WorkerId,
            WorkerName = rtRecord.WorkerName,
            ServiceFps = rtRecord.ServiceFps,
            SourceFps = rtRecord.SourceFps,
            ActiveBackend = rtRecord.ActiveBackend
        });
    }

    private static PlayRequest BuildQueuePreservingPlayRequest(
        SessionInfo session,
        Guid itemId,
        string? mediaSourceId,
        long startPositionTicks,
        int? audioStreamIndex,
        int? subtitleStreamIndex,
        Guid controllingUserId)
    {
        Guid[] itemIds = [itemId];
        int? startIndex = null;

        if (session.NowPlayingQueue is { Count: > 1 } queue)
        {
            List<Guid> queueIds = queue
                .Select(q => q.Id)
                .Where(id => id != Guid.Empty)
                .ToList();
            int idx = queueIds.IndexOf(itemId);
            if (idx >= 0)
            {
                itemIds = [.. queueIds];
                startIndex = idx;
            }
        }

        return new PlayRequest
        {
            PlayCommand = PlayCommand.PlayNow,
            ItemIds = itemIds,
            StartIndex = startIndex,
            MediaSourceId = mediaSourceId,
            StartPositionTicks = Math.Max(0L, startPositionTicks),
            AudioStreamIndex = audioStreamIndex,
            SubtitleStreamIndex = subtitleStreamIndex,
            ControllingUserId = controllingUserId
        };
    }

    /// <summary>
    /// Transitions an already-started in-place AI upscale session to a standard Jellyfin
    /// <c>PlayNow</c> session switch without restarting the GPU worker pipeline (used when
    /// the browser cannot decode the chosen codec via MSE in-place).
    /// </summary>
    [HttpPost("Playback/FallbackSwitch")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<SwitchPlaybackResultDto>> FallbackSwitchRealtimePlayback(
        [FromBody] FallbackSwitchRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, bool isAdmin) = GetCallerIdentity();
        if (userId == Guid.Empty)
        {
            return Forbid();
        }

        RealtimeSessionRecord? rtRecord = !string.IsNullOrWhiteSpace(request.SessionId)
            ? _sessionManager.GetSession(request.SessionId)
            : (request.ItemId != Guid.Empty ? _sessionManager.GetActiveSessionForItem(request.ItemId, userId) : null);

        if (rtRecord is null)
        {
            return NotFound(new { error = "Active real-time AI upscale session not found." });
        }

        if (!isAdmin && rtRecord.UserId != userId)
        {
            return Forbid();
        }

        SessionInfo? session = FindCallerPlaybackSession(userId, request.DeviceId, requireActivePlayback: true);
        if (session is null || session.NowPlayingItem?.Id != rtRecord.ItemId)
        {
            return NotFound(new { error = "No active Jellyfin playback session found for fallback switch." });
        }

        if (string.Equals(rtRecord.AudioPolicy, "none", StringComparison.OrdinalIgnoreCase))
        {
            BaseItem? fallbackItem = _libraryManager.GetItemById(rtRecord.ItemId);
            if (fallbackItem is not null && !string.IsNullOrWhiteSpace(fallbackItem.Path))
            {
                IReadOnlyList<MediaStream> fbStreams = fallbackItem.GetMediaStreams();
                int? fbAudioIndex = session.PlayState?.AudioStreamIndex ?? rtRecord.AudioStreamIndex;
                int? fbSubIndex = session.PlayState?.SubtitleStreamIndex ?? rtRecord.SubtitleStreamIndex;
                (int? fbAudioOrd, int? fbBurnOrd, int? fbBurnIdx, _) =
                    RealtimeSessionManager.ResolveStreamMappings(fbStreams, fbAudioIndex, fbSubIndex);
                rtRecord = await _sessionManager.ReconfigureSessionTracksAsync(
                    rtRecord,
                    ContentMetadataSnapshot.FromBaseItem(fallbackItem),
                    SourceVideoMetrics.FromBaseItem(fallbackItem, fbStreams),
                    fbAudioIndex,
                    fbAudioOrd,
                    fbSubIndex,
                    fbBurnOrd,
                    fbBurnIdx,
                    overrideAudioPolicy: "copy",
                    overrideUsesInPlacePlayer: false,
                    cancellationToken: cancellationToken).ConfigureAwait(false);
            }
        }

        rtRecord.UsesInPlacePlayer = false;
        rtRecord.Mode = RealtimeSessionMode.SessionSwitch;
        rtRecord.State = RealtimeSessionState.AwaitingSwitchAttach;
        rtRecord.AttachDeadlineUtc = DateTime.UtcNow.AddSeconds(15);
        rtRecord.SwitchGraceUntilUtc = DateTime.UtcNow.AddSeconds(15);

        string? realMediaSourceId = _sessionManager.GetOriginalMediaSource(userId, rtRecord.ItemId, request.DeviceId ?? session.DeviceId)
            ?? rtRecord.MediaSourceId;

        bool switchedViaSession = false;
        try
        {
            PlayRequest playReq = BuildQueuePreservingPlayRequest(
                session,
                rtRecord.ItemId,
                realMediaSourceId,
                startPositionTicks: rtRecord.UsesVodTimeline ? rtRecord.StartPositionTicks : 0,
                audioStreamIndex: session.PlayState?.AudioStreamIndex,
                subtitleStreamIndex: session.PlayState?.SubtitleStreamIndex,
                controllingUserId: userId);

            await _jellyfinSessions.SendPlayCommand(
                session.Id,
                session.Id,
                playReq,
                cancellationToken).ConfigureAwait(false);
            switchedViaSession = true;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Fallback SendPlayCommand failed for session {SessionId}.", session.Id);
        }

        return Ok(new SwitchPlaybackResultDto
        {
            SwitchedViaSession = switchedViaSession,
            InPlaceSwapReady = false,
            JellyfinSessionId = session.Id,
            Client = session.Client,
            ItemId = rtRecord.ItemId,
            SessionId = rtRecord.SessionId,
            PlaylistUrl = rtRecord.PlaylistUrl,
            MediaSourceId = realMediaSourceId ?? rtRecord.ItemId.ToString("N"),
            PositionTicks = rtRecord.StartPositionTicks,
            StartSeconds = rtRecord.StartSeconds,
            RunTimeTicks = rtRecord.RunTimeTicks,
            TargetWidth = rtRecord.OutputWidth,
            TargetHeight = rtRecord.OutputHeight,
            ModelId = rtRecord.ModelId,
            ModelExplanation = rtRecord.ModelExplanation,
            Codec = rtRecord.Codec,
            Precision = rtRecord.Precision,
            DedupMode = rtRecord.DedupMode,
            WorkerId = rtRecord.WorkerId,
            WorkerName = rtRecord.WorkerName,
            ServiceFps = rtRecord.ServiceFps,
            SourceFps = rtRecord.SourceFps,
            ActiveBackend = rtRecord.ActiveBackend
        });
    }

    /// <summary>
    /// Stops active real-time AI upscaling for the playing item and restores the original media stream
    /// at the exact real movie timestamp on both Jellyfin Media Player (mpv) and Jellyfin Web.
    /// </summary>
    [HttpPost("Playback/Restore")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<IActionResult> RestoreOriginalPlayback(
        [FromBody] RestorePlaybackRequest request,
        CancellationToken cancellationToken)
    {
        (Guid userId, _) = GetCallerIdentity();
        SessionInfo? session = FindCallerPlaybackSession(userId, request.DeviceId);

        Guid itemId = request.ItemId != Guid.Empty
            ? request.ItemId
            : (session?.NowPlayingItem?.Id ?? Guid.Empty);

        RealtimeSessionRecord? activeRt = itemId != Guid.Empty
            ? _sessionManager.GetActiveSessionForItem(itemId, userId)
            : null;

        long clientTicks = request.PositionTicks is > 0 ? request.PositionTicks.Value : 0;
        long restoredTicks = ResolveAbsolutePlaybackTicks(
            activeRt,
            clientTicks,
            request.PositionIsAbsolute,
            session?.PlayState?.PositionTicks ?? 0,
            runTimeTicks: null,
            guardHtml5ZeroReset: false);

        if (itemId != Guid.Empty)
        {
            await _sessionManager
                .StopSessionsForItemAsync(itemId, userId, cancellationToken)
                .ConfigureAwait(false);
        }

        string? originalMediaSourceId = itemId != Guid.Empty
            ? _sessionManager.GetOriginalMediaSource(userId, itemId)
            : null;

        bool restoredViaSession = false;
        if (!request.SkipSessionCommand && session is not null && itemId != Guid.Empty)
        {
            try
            {
                await _jellyfinSessions.SendPlayCommand(
                    session.Id,
                    session.Id,
                    new PlayRequest
                    {
                        PlayCommand = PlayCommand.PlayNow,
                        ItemIds = [itemId],
                        MediaSourceId = originalMediaSourceId,
                        StartPositionTicks = restoredTicks,
                        AudioStreamIndex = session.PlayState?.AudioStreamIndex,
                        SubtitleStreamIndex = session.PlayState?.SubtitleStreamIndex,
                        ControllingUserId = userId
                    },
                    cancellationToken).ConfigureAwait(false);
                restoredViaSession = true;
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Restore SendPlayCommand failed for session {SessionId}.", session.Id);
            }
        }

        return Ok(new
        {
            restored = true,
            restoredViaSession,
            itemId,
            mediaSourceId = originalMediaSourceId,
            positionTicks = restoredTicks
        });
    }

    /// <summary>
    /// Idempotent beacon-friendly stop endpoint used on <c>pagehide</c>/<c>beforeunload</c>/close
    /// (accepts either Jellyfin auth or the session's opaque <c>?st=</c> stream token).
    /// </summary>
    [HttpPost("Sessions/{sessionId}/Stop")]
    [AllowAnonymous]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<IActionResult> BeaconStopRealtimeSession(
        [FromRoute] string sessionId,
        [FromQuery] string? st = null,
        CancellationToken cancellationToken = default)
    {
        if (!_sessionManager.ValidateStreamToken(sessionId, st))
        {
            RealtimeSessionRecord? existing = _sessionManager.GetSession(sessionId);
            if (existing is null)
            {
                return Ok(new { sessionId, stopped = true });
            }

            if (User.Identity?.IsAuthenticated != true)
            {
                return Unauthorized();
            }

            (Guid callerUserId, bool isAdmin) = GetCallerIdentity();
            if (!isAdmin && (callerUserId == Guid.Empty || existing.UserId != callerUserId))
            {
                return Forbid();
            }
        }

        await _sessionManager.StopSessionAsync(sessionId, cancellationToken).ConfigureAwait(false);
        return Ok(new { sessionId, stopped = true });
    }

    /// <summary>
    /// Lightweight liveness heartbeat sent by active Web/JMP clients so paused sessions stay alive
    /// while crashed or abruptly closed clients are reaped quickly.
    /// </summary>
    [HttpPost("Sessions/{sessionId}/Heartbeat")]
    [AllowAnonymous]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status410Gone)]
    public async Task<IActionResult> HeartbeatRealtimeSession(
        [FromRoute] string sessionId,
        [FromQuery] string? st = null,
        [FromBody] HeartbeatRealtimeRequest? request = null,
        CancellationToken cancellationToken = default)
    {
        IActionResult? authFailure = AuthorizeStreamAccess(sessionId, st, out RealtimeSessionRecord? record);
        if (authFailure is not null)
        {
            return authFailure;
        }

        if (record is null || record.IsStopped)
        {
            return StatusCode(StatusCodes.Status410Gone, new { alive = false });
        }

        bool alive = await _sessionManager
            .HeartbeatSessionAsync(sessionId, request?.IsPaused ?? false, cancellationToken)
            .ConfigureAwait(false);
        return alive
            ? Ok(new
            {
                alive = true,
                serviceFps = record.ServiceFps,
                avgFps = record.AvgFps,
                sourceFps = record.SourceFps,
                framesProcessed = record.FramesProcessed,
                framesReused = record.FramesReused,
                backend = record.ActiveBackend,
                workerName = record.WorkerName,
                workerId = record.WorkerId,
                workerState = record.WorkerState
            })
            : StatusCode(StatusCodes.Status410Gone, new { alive = false });
    }

    /// <summary>
    /// Proxies HLS playlists (.m3u8) and fMP4 media segments (init.mp4 / .m4s) from the Docker worker
    /// so Jellyfin clients stay authenticated through Jellyfin and never connect directly to port 7865.
    /// Accepts either standard Jellyfin user authentication or the session's per-stream cryptographic token (<c>?st=...</c>)
    /// so native players like mpv in Jellyfin Media Player can fetch segments cleanly.
    /// </summary>
    [HttpGet("Stream/{sessionId}/{file}")]
    [AllowAnonymous]
    public async Task<IActionResult> ProxyRealtimeStream(
        [FromRoute] string sessionId,
        [FromRoute] string file,
        [FromQuery] string? st = null,
        CancellationToken cancellationToken = default)
    {
        IActionResult? authFailure = AuthorizeStreamAccess(sessionId, st, out RealtimeSessionRecord? record);
        if (authFailure is not null)
        {
            return authFailure;
        }

        if (record is null || record.IsStopped)
        {
            return StatusCode(StatusCodes.Status410Gone);
        }

        using CancellationTokenSource? linked = record is not null
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, record.SessionCts.Token)
            : null;
        CancellationToken effectiveCt = linked?.Token ?? cancellationToken;

        WorkerStreamResponse? asset;
        try
        {
            asset = await _sessionManager
                .OpenStreamAssetAsync(sessionId, file, effectiveCt)
                .ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (record?.IsStopped == true)
        {
            return StatusCode(StatusCodes.Status410Gone);
        }

        if (asset is null)
        {
            return NotFound();
        }

        Response.RegisterForDisposeAsync(asset);
        if (asset.ContentLength.HasValue)
        {
            Response.ContentLength = asset.ContentLength.Value;
        }

        Response.Headers.CacheControl = file.EndsWith(".m3u8", StringComparison.OrdinalIgnoreCase)
            ? "no-store"
            : "private, max-age=60";
        return File(asset.Stream, asset.ContentType);
    }

    /// <summary>
    /// Serves time-shifted text/ASS/WebVTT subtitles aligned to the real-time AI upscale HLS session's
    /// <see cref="RealtimeSessionRecord.StartSeconds"/> so subtitles stay visible and perfectly in sync
    /// on both Jellyfin Web (JASSUB / HTML5 track) and Jellyfin Media Player (mpv / libass).
    /// </summary>
    [HttpGet("Stream/{sessionId}/Subtitles/{streamIndex:int}.{format}")]
    [AllowAnonymous]
    public async Task<IActionResult> GetRealtimeSubtitles(
        [FromRoute] string sessionId,
        [FromRoute] int streamIndex,
        [FromRoute] string format,
        [FromQuery] string? st = null,
        CancellationToken cancellationToken = default)
    {
        IActionResult? authFailure = AuthorizeStreamAccess(sessionId, st, out RealtimeSessionRecord? record);
        if (authFailure is not null)
        {
            return authFailure;
        }

        if (record is null)
        {
            return NotFound();
        }

        BaseItem? item = _libraryManager.GetItemById(record.ItemId);
        if (item is null)
        {
            return NotFound();
        }

        string normalizedFormat = format.Trim().ToLowerInvariant() switch
        {
            "ass" or "ssa" => "ass",
            "vtt" or "webvtt" => "vtt",
            "srt" or "subrip" => "srt",
            _ => string.Empty
        };

        if (string.IsNullOrEmpty(normalizedFormat))
        {
            return BadRequest(new { error = $"Unsupported subtitle format '{format}'." });
        }

        string contentType = normalizedFormat switch
        {
            "ass" => "text/x-ssa; charset=utf-8",
            "srt" => "application/x-subrip; charset=utf-8",
            _ => "text/vtt; charset=utf-8"
        };

        string mediaSourceId = string.IsNullOrWhiteSpace(record.MediaSourceId)
            ? item.Id.ToString("N")
            : record.MediaSourceId;
        // In VOD timeline mode, media PTS equals movie time so subtitles must NOT be shifted.
        long startTimeTicks = record.UsesVodTimeline ? 0L : record.ServerOnlyOffsetTicks;

        try
        {
            Stream subtitleStream = await _subtitleEncoder.GetSubtitles(
                item,
                mediaSourceId,
                streamIndex,
                normalizedFormat,
                startTimeTicks,
                endTimeTicks: 0,
                preserveOriginalTimestamps: false,
                cancellationToken: cancellationToken).ConfigureAwait(false);

            Response.Headers.CacheControl = "no-store";
            return File(subtitleStream, contentType);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(
                ex,
                "Failed to extract {Format} subtitles (stream {Index}) for AI session {SessionId}.",
                normalizedFormat,
                streamIndex,
                sessionId);
            return StatusCode(StatusCodes.Status502BadGateway, new { error = ex.Message });
        }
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

        Response.Headers.CacheControl = "no-cache";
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

        SourceVideoMetrics sourceMetrics = SourceVideoMetrics.FromBaseItem(item);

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

    private (Guid ItemId, string ItemName, string JellyfinSource) ResolveCachedItemContext(
        WorkerCacheEntry entry,
        UpscaleJob? tracked)
    {
        string jellyfinSource = !string.IsNullOrWhiteSpace(entry.JellyfinSourcePath)
            ? entry.JellyfinSourcePath
            : entry.SourcePath;

        BaseItem? libraryItem = null;
        if (tracked is not null && tracked.ItemId != Guid.Empty)
        {
            libraryItem = _libraryManager.GetItemById(tracked.ItemId);
        }

        if (libraryItem is null && !string.IsNullOrWhiteSpace(jellyfinSource))
        {
            try
            {
                libraryItem = _libraryManager.FindByPath(jellyfinSource, isFolder: false);
            }
            catch
            {
                // Ignore lookup failures on unmapped/removed paths.
            }
        }

        Guid itemId = libraryItem?.Id ?? tracked?.ItemId ?? Guid.Empty;
        string itemName = !string.IsNullOrWhiteSpace(tracked?.ItemName)
            ? tracked.ItemName
            : (!string.IsNullOrWhiteSpace(libraryItem?.Name)
                ? libraryItem.Name
                : Path.GetFileNameWithoutExtension(jellyfinSource));
        return (itemId, itemName, jellyfinSource);
    }

    private static long ResolveAbsolutePlaybackTicks(
        RealtimeSessionRecord? session,
        long clientTicks,
        bool positionIsAbsolute,
        long jellyfinSessionTicks,
        long? runTimeTicks,
        bool guardHtml5ZeroReset)
    {
        long resolved;
        if (session is not null)
        {
            if (positionIsAbsolute || session.UsesInPlacePlayer)
            {
                resolved = clientTicks > 0
                    ? clientTicks
                    : (session.LastReportedAbsoluteTicks > 0
                        ? session.LastReportedAbsoluteTicks
                        : session.StartPositionTicks);
            }
            else if (clientTicks > 0)
            {
                resolved = session.ComputeAbsolutePositionTicks(clientTicks, positionIsAbsolute: false);
            }
            else if (session.LastReportedAbsoluteTicks > 0)
            {
                resolved = session.LastReportedAbsoluteTicks;
            }
            else
            {
                resolved = session.ComputeAbsolutePositionTicks(jellyfinSessionTicks, positionIsAbsolute: false);
            }
        }
        else if (clientTicks <= 0)
        {
            resolved = jellyfinSessionTicks;
        }
        else if (guardHtml5ZeroReset &&
                 !positionIsAbsolute &&
                 clientTicks <= TimeSpan.FromSeconds(10).Ticks &&
                 jellyfinSessionTicks > clientTicks + TimeSpan.FromSeconds(15).Ticks)
        {
            // Protect against transcoded HTML5 <video>.currentTime resetting near 0s mid-video.
            resolved = jellyfinSessionTicks;
        }
        else
        {
            resolved = clientTicks;
        }

        if (runTimeTicks is > 0 && resolved > runTimeTicks.Value)
        {
            resolved = runTimeTicks.Value;
        }

        return resolved;
    }

    private SessionInfo? FindCallerPlaybackSession(
        Guid userId,
        string? deviceId,
        bool requireActivePlayback = false)
    {
        List<SessionInfo> userSessions = _jellyfinSessions.Sessions
            .Where(s => s.UserId == userId)
            .ToList();

        if (!string.IsNullOrWhiteSpace(deviceId))
        {
            SessionInfo? exactDevice = userSessions.FirstOrDefault(s =>
                string.Equals(s.DeviceId, deviceId, StringComparison.OrdinalIgnoreCase) &&
                s.NowPlayingItem is not null);
            if (exactDevice is not null)
            {
                return exactDevice;
            }

            if (requireActivePlayback)
            {
                return null;
            }

            exactDevice = userSessions.FirstOrDefault(s =>
                string.Equals(s.DeviceId, deviceId, StringComparison.OrdinalIgnoreCase));
            if (exactDevice is not null)
            {
                return exactDevice;
            }
        }

        return userSessions
            .Where(s => s.NowPlayingItem is not null)
            .OrderByDescending(s => s.LastPlaybackCheckIn)
            .FirstOrDefault();
    }

    private bool IsItemVisibleToCaller(BaseItem item, Guid userId, bool isAdmin)
    {
        if (userId != Guid.Empty)
        {
            User? user = _userManager.GetUserById(userId);
            return user is not null && item.IsVisible(user);
        }

        return isAdmin;
    }

    private IActionResult? AuthorizeStreamAccess(
        string sessionId,
        string? streamToken,
        out RealtimeSessionRecord? record)
    {
        record = _sessionManager.GetSession(sessionId);
        if (_sessionManager.ValidateStreamToken(sessionId, streamToken))
        {
            return null;
        }

        if (User.Identity?.IsAuthenticated != true)
        {
            return Unauthorized();
        }

        if (record is null)
        {
            return NotFound();
        }

        (Guid callerUserId, bool isAdmin) = GetCallerIdentity();
        if (isAdmin || (callerUserId != Guid.Empty && record.UserId == callerUserId))
        {
            return null;
        }

        return Forbid();
    }

    private static UpscaleJob RedactJobForNonAdmin(UpscaleJob job) => new()
    {
        Id = job.Id,
        ItemId = job.ItemId,
        ItemName = job.ItemName,
        RequestedByUserId = job.RequestedByUserId,
        SourcePath = string.Empty,
        OutputPath = string.Empty,
        ModelId = job.ModelId,
        Backend = job.Backend,
        Precision = job.Precision,
        TargetHeight = job.TargetHeight,
        TargetWidth = job.TargetWidth,
        Codec = job.Codec,
        Cq = job.Cq,
        Preset = job.Preset,
        ChunkSeconds = job.ChunkSeconds,
        GpuIndex = job.GpuIndex,
        Deinterlace = job.Deinterlace,
        BitDepth = job.BitDepth,
        ReplaceOriginal = job.ReplaceOriginal,
        BypassScheduleWindow = job.BypassScheduleWindow,
        State = job.State,
        ProgressPercent = job.ProgressPercent,
        CompletedChunks = job.CompletedChunks,
        TotalChunks = job.TotalChunks,
        AvgFps = job.AvgFps,
        EtaSeconds = job.EtaSeconds,
        Error = job.Error,
        LibraryRefreshed = job.LibraryRefreshed,
        CacheCleaned = job.CacheCleaned,
        CreatedAtUtc = job.CreatedAtUtc,
        UpdatedAtUtc = job.UpdatedAtUtc,
        CompletedAtUtc = job.CompletedAtUtc
    };

    private static RealtimeSessionRecord RedactRealtimeSessionForNonAdmin(RealtimeSessionRecord session) => new()
    {
        SessionId = session.SessionId,
        ItemId = session.ItemId,
        UserId = session.UserId,
        DeviceId = session.DeviceId,
        JellyfinSessionId = session.JellyfinSessionId,
        ClientInstanceId = session.ClientInstanceId,
        Mode = session.Mode,
        State = session.State,
        Generation = session.Generation,
        UsesVodTimeline = session.UsesVodTimeline,
        SegmentSeconds = session.SegmentSeconds,
        TotalSegments = session.TotalSegments,
        IsPaused = session.IsPaused,
        LastHeartbeatUtc = session.LastHeartbeatUtc,
        ModelId = session.ModelId,
        ModelExplanation = session.ModelExplanation,
        Codec = session.Codec,
        Precision = session.Precision,
        Deinterlace = session.Deinterlace,
        DedupMode = session.DedupMode,
        AudioPolicy = session.AudioPolicy,
        WorkerName = session.WorkerName,
        WorkerUrl = null,
        WorkerId = session.WorkerId,
        SourceFps = session.SourceFps,
        ServiceFps = session.ServiceFps,
        AvgFps = session.AvgFps,
        FramesProcessed = session.FramesProcessed,
        FramesReused = session.FramesReused,
        ActiveBackend = session.ActiveBackend,
        WorkerState = session.WorkerState,
        MediaSourceId = session.MediaSourceId,
        AudioStreamIndex = session.AudioStreamIndex,
        SubtitleStreamIndex = session.SubtitleStreamIndex,
        BurnedSubtitleStreamIndex = session.BurnedSubtitleStreamIndex,
        OutputWidth = session.OutputWidth,
        OutputHeight = session.OutputHeight,
        StartSeconds = session.StartSeconds,
        RunTimeTicks = session.RunTimeTicks,
        ClientStartTimeTicks = session.ClientStartTimeTicks,
        UsesInPlacePlayer = session.UsesInPlacePlayer,
        LastReportedAbsoluteTicks = session.LastReportedAbsoluteTicks,
        StartedAtUtc = session.StartedAtUtc,
        LastAccessUtc = session.LastAccessUtc,
        SwitchGraceUntilUtc = session.SwitchGraceUntilUtc
    };

    private (Guid UserId, bool IsAdmin) GetCallerIdentity()
        => ClaimsIdentityHelper.ResolveCallerIdentity(User);
}

/// <summary>
/// Direct start response returned by <c>POST /AIUpscale/Sessions</c> to the owning user,
/// including the authenticated <see cref="PlaylistUrl"/> without exposing the raw stream token separately.
/// </summary>
public sealed class StartRealtimeSessionResultDto
{
    public string SessionId { get; init; } = string.Empty;

    public Guid ItemId { get; init; }

    public Guid UserId { get; init; }

    public string ModelId { get; init; } = string.Empty;

    public string ModelExplanation { get; init; } = string.Empty;

    public string Codec { get; init; } = "h264_nvenc";

    public string Precision { get; init; } = "auto";

    public string? MediaSourceId { get; init; }

    public int? SubtitleStreamIndex { get; init; }

    public int? BurnedSubtitleStreamIndex { get; init; }

    public int OutputWidth { get; init; }

    public int OutputHeight { get; init; }

    public double StartSeconds { get; set; }

    public string PlaylistUrl { get; init; } = string.Empty;

    public DateTime StartedAtUtc { get; init; } = DateTime.UtcNow;

    public DateTime LastAccessUtc { get; set; } = DateTime.UtcNow;

    public static StartRealtimeSessionResultDto FromRecord(RealtimeSessionRecord record) => new()
    {
        SessionId = record.SessionId,
        ItemId = record.ItemId,
        UserId = record.UserId,
        ModelId = record.ModelId,
        ModelExplanation = record.ModelExplanation,
        Codec = record.Codec,
        Precision = record.Precision,
        MediaSourceId = record.MediaSourceId,
        SubtitleStreamIndex = record.SubtitleStreamIndex,
        BurnedSubtitleStreamIndex = record.BurnedSubtitleStreamIndex,
        OutputWidth = record.OutputWidth,
        OutputHeight = record.OutputHeight,
        StartSeconds = record.StartSeconds,
        PlaylistUrl = record.PlaylistUrl,
        StartedAtUtc = record.StartedAtUtc,
        LastAccessUtc = record.LastAccessUtc
    };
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

    public bool MiddlewareInjectionActive { get; set; }

    public bool WorkerReachable { get; set; }

    public string? WorkerVersion { get; set; }

    public string? WorkerTier { get; set; }

    public string? TensorRtVersion { get; set; }

    public string? WorkerError { get; set; }

    public double MinFreeGb { get; set; }

    public double? CacheFreeGb { get; set; }

    public bool DiskSpaceLow { get; set; }

    public int OnlineWorkerCount { get; set; }

    public int TotalWorkerCount { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Workers/Test</c> to probe a remote worker node before saving.
/// </summary>
public sealed class TestWorkerNodeRequest
{
    public string? Name { get; set; }

    public string Url { get; set; } = string.Empty;

    public string? ApiKey { get; set; }

    public int Priority { get; set; }

    public int MaxConcurrentJobs { get; set; } = 1;

    public int MaxRealtimeSessions { get; set; }

    public bool AllowRealtime { get; set; } = true;

    public bool AllowBatch { get; set; } = true;

    public List<WorkerPathMapping>? PathMappings { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Jobs/{jobId}/AssignWorker</c>.
/// </summary>
public sealed class AssignJobWorkerRequest
{
    public string? WorkerUrl { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Jobs/ReassignWorker</c>.
/// </summary>
public sealed class BulkReassignJobsWorkerRequest
{
    public string? TargetWorkerUrl { get; set; }

    public List<string>? JobIds { get; set; }

    public string? SourceWorkerUrl { get; set; }

    public bool IncludeActive { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Preview</c> interactive before/after frame comparison.
/// </summary>
public sealed class PreviewFrameRequest
{
    public Guid ItemId { get; set; }

    public string? ModelId { get; set; }

    public double? TimestampSeconds { get; set; }

    public int? TargetHeight { get; set; }

    public int? TargetWidth { get; set; }

    public string? Precision { get; set; }

    public string? Deinterlace { get; set; }

    public string? Format { get; set; }
}

/// <summary>
/// Seek payload accepted by <c>POST /AIUpscale/Sessions/{sessionId}/Seek</c>.
/// </summary>
public sealed class SeekRealtimeRequest
{
    public double? PositionSeconds { get; set; }

    public long? PositionTicks { get; set; }
}

/// <summary>
/// Active playback snapshot returned by <c>GET /AIUpscale/Playback/Current</c> for Web &amp; JMP OSD controls.
/// </summary>
public sealed class CurrentPlaybackStateDto
{
    public bool HasActivePlayback { get; set; }

    public string? JellyfinSessionId { get; set; }

    public string? Client { get; set; }

    public string? DeviceName { get; set; }

    public bool SupportsRemoteControl { get; set; }

    public Guid ItemId { get; set; }

    public string ItemName { get; set; } = string.Empty;

    public int SourceWidth { get; set; }

    public int SourceHeight { get; set; }

    public double SourceFps { get; set; }

    public long RunTimeTicks { get; set; }

    public long PositionTicks { get; set; }

    public long AbsolutePositionTicks { get; set; }

    public bool IsPaused { get; set; }

    public string? MediaSourceId { get; set; }

    public int? AudioStreamIndex { get; set; }

    public int? SubtitleStreamIndex { get; set; }

    public bool ActiveSubtitleIsBitmap { get; set; }

    public List<int> BitmapSubtitleIndices { get; set; } = [];

    public bool IsAiUpscaleActive { get; set; }

    public bool UsesInPlacePlayer { get; set; }

    public double ServiceFps { get; set; }

    public double AvgFps { get; set; }

    public int FramesProcessed { get; set; }

    public string? ActiveBackend { get; set; }

    public string? WorkerName { get; set; }

    public string? WorkerId { get; set; }

    public RealtimeSessionRecord? ActiveRealtimeSession { get; set; }

    public string? OriginalMediaSourceId { get; set; }
}

/// <summary>
/// Shared abstract base request for real-time playback control endpoints targeting a client device and item.
/// </summary>
public abstract class RealtimePlaybackRequestBase
{
    public string? DeviceId { get; set; }

    public Guid ItemId { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Playback/Switch</c>.
/// </summary>
public sealed class SwitchRealtimePlaybackRequest : RealtimePlaybackRequestBase
{
    public long? PositionTicks { get; set; }

    public bool PositionIsAbsolute { get; set; }

    public bool PreferInPlaceSwap { get; set; }

    public bool OverlayOnly { get; set; }

    public bool DeferPlayCommand { get; set; }

    public string? PlaySessionId { get; set; }

    public string? ClientInstanceId { get; set; }

    public int? TargetWidth { get; set; }

    public int? TargetHeight { get; set; }

    public string? ModelId { get; set; }

    public string? Codec { get; set; }

    public string? Precision { get; set; }

    public string? PreferredWorker { get; set; }

    public string? Deinterlace { get; set; }

    public string? DedupMode { get; set; }

    public string? AudioPolicy { get; set; }

    public int? SubtitleStreamIndex { get; set; }

    public List<string>? SupportedCodecs { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Playback/FallbackSwitch</c>.
/// </summary>
public sealed class FallbackSwitchRequest : RealtimePlaybackRequestBase
{
    public string? SessionId { get; set; }
}

/// <summary>
/// Result returned by <c>POST /AIUpscale/Playback/Switch</c>.
/// </summary>
public sealed class SwitchPlaybackResultDto
{
    public bool SwitchedViaSession { get; set; }

    public bool InPlaceSwapReady { get; set; }

    public string? JellyfinSessionId { get; set; }

    public string? Client { get; set; }

    public Guid ItemId { get; set; }

    public string SessionId { get; set; } = string.Empty;

    public string PlaylistUrl { get; set; } = string.Empty;

    public string? StopUrl { get; set; }

    public string? HeartbeatUrl { get; set; }

    public string MediaSourceId { get; set; } = string.Empty;

    public long PositionTicks { get; set; }

    public double StartSeconds { get; set; }

    public long RunTimeTicks { get; set; }

    public double SegmentSeconds { get; set; } = 2.0;

    public int TotalSegments { get; set; }

    public bool VodTimeline { get; set; }

    public bool Aborted { get; set; }

    public bool HasAudio { get; set; }

    public bool VideoOnlyOverlay { get; set; }

    public int? BurnedSubtitleStreamIndex { get; set; }

    public List<int> BitmapSubtitleIndices { get; set; } = [];

    public int? TargetWidth { get; set; }

    public int? TargetHeight { get; set; }

    public string ModelId { get; set; } = "auto";

    public string? ModelExplanation { get; set; }

    public string? Codec { get; set; }

    public string? Precision { get; set; }

    public string? Deinterlace { get; set; }

    public string? DedupMode { get; set; }

    public string? WorkerId { get; set; }

    public string? WorkerName { get; set; }

    public double ServiceFps { get; set; }

    public double SourceFps { get; set; }

    public string? ActiveBackend { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Playback/CommitSwitch</c>.
/// </summary>
public sealed class CommitSwitchRequest : RealtimePlaybackRequestBase
{
    public string? SessionId { get; set; }

    public long? PositionTicks { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Sessions/{sessionId}/Heartbeat</c>.
/// </summary>
public sealed class HeartbeatRealtimeRequest
{
    public bool IsPaused { get; set; }
}

/// <summary>
/// Request payload for <c>POST /AIUpscale/Playback/Restore</c>.
/// </summary>
public sealed class RestorePlaybackRequest : RealtimePlaybackRequestBase
{
    public long? PositionTicks { get; set; }

    public bool PositionIsAbsolute { get; set; }

    public bool SkipSessionCommand { get; set; }
}

/// <summary>
/// Cached job entry discovered on a worker host for inspection and manual resume.
/// </summary>
public sealed class WorkerCacheItemDto
{
    public string JobId { get; set; } = string.Empty;

    public string WorkerName { get; set; } = string.Empty;

    public string WorkerUrl { get; set; } = string.Empty;

    public Guid ItemId { get; set; }

    public string ItemName { get; set; } = string.Empty;

    public string SourcePath { get; set; } = string.Empty;

    public string WorkerSourcePath { get; set; } = string.Empty;

    public string OutputPath { get; set; } = string.Empty;

    public bool SourceExists { get; set; }

    public string State { get; set; } = "interrupted";

    public int CompletedChunks { get; set; }

    public int TotalChunks { get; set; }

    public double ProgressPercent { get; set; }

    public long CacheSizeBytes { get; set; }

    public bool IsRunning { get; set; }

    public bool Resumable { get; set; }

    public bool TrackedInQueue { get; set; }

    public string? TrackedState { get; set; }

    public WorkerJobSettings Settings { get; set; } = new();

    public string? ActiveBackend { get; set; }

    public string? ActiveDevice { get; set; }

    public string? ActivePrecision { get; set; }

    public string? ActiveEncoder { get; set; }

    public string? Error { get; set; }

    public string? CreatedAt { get; set; }

    public string? UpdatedAt { get; set; }
}

/// <summary>
/// Aggregated worker cache response returned by <c>GET /AIUpscale/Cache</c>.
/// </summary>
public sealed class WorkerPoolCacheResponseDto
{
    public int WorkersScanned { get; set; }

    public List<string> OfflineWorkers { get; set; } = [];

    public long TotalBytes { get; set; }

    public List<WorkerCacheItemDto> Entries { get; set; } = [];
}

/// <summary>
/// Request body for <c>POST /AIUpscale/Cache/Resume</c>.
/// </summary>
public sealed class ResumeFromCacheRequest
{
    public string JobId { get; set; } = string.Empty;

    public string? WorkerUrl { get; set; }
}
