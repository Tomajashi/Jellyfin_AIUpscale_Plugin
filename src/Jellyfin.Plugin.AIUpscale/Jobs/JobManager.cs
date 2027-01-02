using System.Text.RegularExpressions;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.Providers;
using MediaBrowser.Model.IO;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Request parameters for enqueueing a pre-upscaling job.
/// </summary>
public sealed class EnqueueJobRequest
{
    public Guid ItemId { get; set; }

    public string? ModelId { get; set; }

    public string? Backend { get; set; }

    public string? Precision { get; set; }

    public int? TargetHeight { get; set; }

    public int? TargetWidth { get; set; }

    public string? Codec { get; set; }

    public int? Cq { get; set; }

    public string? Preset { get; set; }

    public OutputMode? OutputMode { get; set; }

    public int? GpuIndex { get; set; }

    public string? Deinterlace { get; set; }

    public string? BitDepth { get; set; }

    /// <summary>
    /// When <c>true</c> (default for manual user "Run Now" enqueues), the job dispatches immediately
    /// even outside <see cref="BatchScheduleWindow"/>. Automated library watch rules set this to <c>false</c>.
    /// </summary>
    public bool? BypassScheduleWindow { get; set; }

    /// <summary>
    /// Optional target worker host URL to pin this job to (must be an enabled batch-capable host).
    /// Leave null/empty to let the pool split queued jobs automatically across batch workers.
    /// </summary>
    public string? PreferredWorkerUrl { get; set; }
}

/// <summary>
/// Summary returned after splitting queued batch jobs across online batch-capable worker hosts.
/// </summary>
public sealed class QueueDistributionResult
{
    public string Mode { get; init; } = "split_balanced";

    public int DistributedCount { get; init; }

    public Dictionary<string, int> AssignmentsByWorker { get; init; } = new(StringComparer.OrdinalIgnoreCase);

    public List<string> RealtimeOnlyBlockedWorkers { get; init; } = [];
}

/// <summary>
/// Summary returned after bulk-reassigning jobs to a target batch worker host (or Auto).
/// </summary>
public sealed class BulkReassignWorkerResult
{
    public int ReassignedCount { get; init; }

    public int MigratedActiveCount { get; init; }

    public int CacheMovedCount { get; init; }

    public long CacheTransferredBytes { get; init; }

    public int SkippedCount { get; init; }

    public string? TargetWorkerName { get; init; }

    public string? TargetWorkerUrl { get; init; }

    public List<string> SkippedReasons { get; init; } = [];

    public List<string> CacheTransferNotes { get; init; } = [];
}

/// <summary>
/// Coordinates persistent pre-upscaling jobs between SQLite, the Dockerized worker, and Jellyfin library scans.
/// </summary>
public sealed class JobManager
{
    private static readonly Regex ValidJobIdRegex = new(
        @"^[A-Za-z0-9_-]{1,64}$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly JobStore _store;
    private readonly IWorkerClient _worker;
    private readonly WorkerPoolRouter? _poolRouter;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly Func<Guid, CancellationToken, Task> _refreshItemCallback;
    private readonly Func<DateTime> _localNowProvider;
    private readonly ILogger<JobManager> _logger;
    private readonly SemaphoreSlim _reconcileLock = new(1, 1);

    /// <summary>
    /// Initializes a new instance of the <see cref="JobManager"/> class for runtime DI.
    /// </summary>
    public JobManager(
        JobStore store,
        IWorkerClient worker,
        ILibraryManager libraryManager,
        IFileSystem fileSystem,
        ILogger<JobManager> logger,
        WorkerPoolRouter? poolRouter = null)
        : this(
            store,
            worker,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            (itemId, ct) => RefreshItemOrParentAsync(libraryManager, fileSystem, itemId, ct),
            logger,
            null,
            poolRouter)
    {
    }

    internal JobManager(
        JobStore store,
        IWorkerClient worker,
        Func<PluginConfiguration> configProvider,
        Func<Guid, CancellationToken, Task> refreshItemCallback,
        ILogger<JobManager> logger,
        Func<DateTime>? localNowProvider = null,
        WorkerPoolRouter? poolRouter = null)
    {
        _store = store;
        _worker = worker;
        _poolRouter = poolRouter;
        _configProvider = configProvider;
        _refreshItemCallback = refreshItemCallback;
        _localNowProvider = localNowProvider ?? (() => DateTime.Now);
        _logger = logger;
    }

    /// <summary>
    /// Validates that a job identifier contains only safe alphanumeric, hyphen, or underscore characters (1-64 chars).
    /// </summary>
    public static bool IsValidJobId(string? jobId)
        => !string.IsNullOrWhiteSpace(jobId) && ValidJobIdRegex.IsMatch(jobId);

    /// <summary>
    /// Checks whether a user is allowed to enqueue or manage pre-upscaling jobs.
    /// </summary>
    public bool CanUserPreUpscale(Guid userId, bool isAdministrator)
    {
        if (isAdministrator)
        {
            return true;
        }

        PluginConfiguration config = _configProvider();
        if (!config.PreUpscaleAdminsOnly)
        {
            return true;
        }

        return config.AllowedUserIds.Contains(userId);
    }

    /// <summary>
    /// Enqueues a new persistent pre-upscaling job for a Jellyfin media item.
    /// </summary>
    public UpscaleJob EnqueueJob(
        Guid itemId,
        string itemName,
        string sourcePath,
        Guid requestedByUserId,
        EnqueueJobRequest request)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);

        PluginConfiguration config = _configProvider();
        int targetHeight = request.TargetHeight is > 0 ? request.TargetHeight.Value : config.DefaultTargetHeight;
        string modelId = ResolveModelId(request.ModelId, config);
        OutputMode effectiveOutputMode = request.OutputMode ?? config.OutputMode;
        string deinterlace = string.IsNullOrWhiteSpace(request.Deinterlace)
            ? (string.IsNullOrWhiteSpace(config.DeinterlaceMode) ? "auto" : config.DeinterlaceMode.Trim())
            : request.Deinterlace.Trim();
        string bitDepth = string.IsNullOrWhiteSpace(request.BitDepth)
            ? (string.IsNullOrWhiteSpace(config.OutputBitDepth) ? "auto" : config.OutputBitDepth.Trim())
            : request.BitDepth.Trim();

        string? preferredWorkerUrl = null;
        string? preferredWorkerName = null;
        WorkerNodeConfig? pinned = null;
        if (!string.IsNullOrWhiteSpace(request.PreferredWorkerUrl))
        {
            pinned = _poolRouter?.FindNodeByUrl(request.PreferredWorkerUrl);
            if (pinned is not null)
            {
                if (!pinned.Enabled)
                {
                    throw new InvalidOperationException($"Worker '{pinned.Name}' is disabled and cannot accept queued jobs.");
                }

                if (!pinned.AllowBatch)
                {
                    throw new InvalidOperationException($"Worker '{pinned.Name}' is locked to Real-Time Only and cannot accept batch queue jobs.");
                }

                if (pinned.MaxTargetHeight > 0 && targetHeight > pinned.MaxTargetHeight)
                {
                    throw new InvalidOperationException(
                        $"Worker '{pinned.Name}' is limited to {pinned.MaxTargetHeight}p max target height (job targets {targetHeight}p).");
                }

                preferredWorkerUrl = pinned.GetEffectiveUrl();
                preferredWorkerName = pinned.Name;
            }
            else
            {
                preferredWorkerUrl = request.PreferredWorkerUrl.Trim().TrimEnd('/');
                preferredWorkerName = preferredWorkerUrl;
            }
        }

        string effectivePrecision = string.IsNullOrWhiteSpace(request.Precision)
            ? (pinned is not null && !string.IsNullOrWhiteSpace(pinned.Precision) ? pinned.Precision.Trim() : config.Precision)
            : request.Precision.Trim();
        string effectiveCodec = string.IsNullOrWhiteSpace(request.Codec)
            ? (pinned is not null && !string.IsNullOrWhiteSpace(pinned.PreferredCodec) ? pinned.PreferredCodec.Trim() : config.DefaultCodec)
            : request.Codec.Trim();
        string effectivePreset = string.IsNullOrWhiteSpace(request.Preset)
            ? (pinned is not null && !string.IsNullOrWhiteSpace(pinned.PreferredPreset) ? pinned.PreferredPreset.Trim() : "p4")
            : request.Preset.Trim();
        int effectiveChunkSeconds = Math.Clamp(
            pinned is not null && pinned.ChunkSeconds > 0 ? pinned.ChunkSeconds : config.ChunkSeconds,
            5,
            600);
        int effectiveGpuIndex = request.GpuIndex
            ?? (pinned is not null && pinned.GpuIndex >= 0
                ? pinned.GpuIndex
                : (config.GpuIndices.Length > 0 ? config.GpuIndices[0] : 0));
        bool effectiveAllowCpuFallback = pinned?.AllowCpuEncodeFallback ?? config.AllowCpuEncodeFallback;
        string effectiveTrashFolder = string.IsNullOrWhiteSpace(config.TrashFolderName)
            ? ".aiupscale-trash"
            : config.TrashFolderName.Trim();
        int effectiveTrashRetentionDays = Math.Max(0, config.TrashRetentionDays);

        string outputPath = OutputPathResolver.Resolve(
            sourcePath,
            config,
            targetHeight: targetHeight,
            targetWidth: request.TargetWidth,
            modelId: modelId,
            codec: effectiveCodec,
            overrideMode: effectiveOutputMode);

        var job = new UpscaleJob
        {
            Id = Guid.NewGuid().ToString("N"),
            ItemId = itemId,
            ItemName = string.IsNullOrWhiteSpace(itemName) ? Path.GetFileNameWithoutExtension(sourcePath) : itemName,
            RequestedByUserId = requestedByUserId,
            SourcePath = sourcePath,
            OutputPath = outputPath,
            ModelId = modelId,
            Backend = string.IsNullOrWhiteSpace(request.Backend) ? "auto" : request.Backend.Trim(),
            Precision = effectivePrecision,
            TargetHeight = targetHeight,
            TargetWidth = request.TargetWidth,
            Codec = effectiveCodec,
            Cq = request.Cq ?? config.DefaultCq,
            Preset = effectivePreset,
            ChunkSeconds = effectiveChunkSeconds,
            GpuIndex = effectiveGpuIndex,
            Deinterlace = deinterlace,
            BitDepth = bitDepth,
            AllowCpuFallback = effectiveAllowCpuFallback,
            OutputMode = effectiveOutputMode,
            ReplaceOriginal = effectiveOutputMode == OutputMode.ReplaceOriginalWithTrash,
            TrashFolderName = effectiveTrashFolder,
            TrashRetentionDays = effectiveTrashRetentionDays,
            BypassScheduleWindow = request.BypassScheduleWindow ?? true,
            PreferredWorkerName = preferredWorkerName,
            PreferredWorkerUrl = preferredWorkerUrl,
            State = UpscaleJobState.Queued
        };

        _store.Upsert(job);
        _logger.LogInformation(
            "Queued AI Upscale job {JobId} for '{ItemName}' ({Source} -> {Output}, model={Model}, height={Height}p)",
            job.Id,
            job.ItemName,
            job.SourcePath,
            job.OutputPath,
            job.ModelId,
            job.TargetHeight);
        return job;
    }

    public List<UpscaleJob> GetJobs() => _store.GetAll();

    public UpscaleJob? GetJob(string jobId) => _store.GetById(jobId);

    public async Task<UpscaleJob?> PauseJobAsync(string jobId, CancellationToken cancellationToken = default)
    {
        UpscaleJob? job = _store.GetById(jobId);
        if (job is null)
        {
            return null;
        }

        try
        {
            await _worker.PauseBatchJobAsync(jobId, job.WorkerUrl, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Worker pause request failed for job {JobId}; marking paused locally.", jobId);
        }

        if (!job.IsTerminal)
        {
            job.State = UpscaleJobState.Paused;
            _store.Upsert(job);
        }

        return job;
    }

    public async Task<UpscaleJob?> ResumeJobAsync(
        string jobId,
        bool applyCurrentOptions = false,
        string? resolvedModelId = null,
        CancellationToken cancellationToken = default)
    {
        UpscaleJob? job = _store.GetById(jobId);
        if (job is null || job.State == UpscaleJobState.Completed)
        {
            return job;
        }

        if (applyCurrentOptions)
        {
            ApplyCurrentSettingsToJob(job, _configProvider(), resolvedModelId);
        }
        else
        {
            PreserveWorkerAffinityForCachedProgress(job);
        }

        job.State = UpscaleJobState.Queued;
        job.Error = null;
        job.CompletedAtUtc = null;
        job.CacheCleaned = false;
        _store.Upsert(job);

        try
        {
            await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Immediate dispatch after resuming job {JobId} failed; scheduled task will retry.", jobId);
        }

        return _store.GetById(jobId) ?? job;
    }

    /// <summary>
    /// Resumes all paused, interrupted, cancelled, and failed jobs.
    /// By default (<paramref name="applyCurrentOptions"/> = <c>false</c>), every job preserves its exact
    /// saved model, resolution, encoding settings, chunk progress, and worker cache affinity.
    /// </summary>
    public async Task<int> ResumeAllJobsAsync(
        bool applyCurrentOptions = false,
        Func<UpscaleJob, CancellationToken, Task<string?>>? modelResolver = null,
        Guid? onlyForUserId = null,
        CancellationToken cancellationToken = default)
    {
        PluginConfiguration config = _configProvider();
        List<UpscaleJob> targets = _store.GetAll()
            .Where(j =>
                j.State is UpscaleJobState.Paused
                    or UpscaleJobState.Interrupted
                    or UpscaleJobState.Cancelled
                    or UpscaleJobState.Failed)
            .Where(j => !onlyForUserId.HasValue || j.RequestedByUserId == onlyForUserId.Value)
            .ToList();

        if (targets.Count == 0)
        {
            return 0;
        }

        foreach (UpscaleJob job in targets)
        {
            if (applyCurrentOptions)
            {
                string? resolvedModel = null;
                if (modelResolver is not null)
                {
                    try
                    {
                        resolvedModel = await modelResolver(job, cancellationToken).ConfigureAwait(false);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogDebug(ex, "Could not re-resolve model for job {JobId}; keeping existing model {Model}.", job.Id, job.ModelId);
                    }
                }

                ApplyCurrentSettingsToJob(job, config, resolvedModel);
            }
            else
            {
                PreserveWorkerAffinityForCachedProgress(job);
            }

            job.State = UpscaleJobState.Queued;
            job.Error = null;
            job.CompletedAtUtc = null;
            job.CacheCleaned = false;
            _store.Upsert(job);
        }

        try
        {
            await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Immediate dispatch after Resume All failed; scheduled task will retry.");
        }

        _logger.LogInformation(
            "Resumed {Count} pre-upscale job(s) (applyCurrentOptions={ApplyOptions}).",
            targets.Count,
            applyCurrentOptions);
        return targets.Count;
    }

    internal static bool ApplyCurrentSettingsToJob(
        UpscaleJob job,
        PluginConfiguration config,
        string? resolvedModelId = null)
    {
        int newTargetHeight = config.DefaultTargetHeight > 0 ? config.DefaultTargetHeight : job.TargetHeight;
        string newCodec = !string.IsNullOrWhiteSpace(config.DefaultCodec) ? config.DefaultCodec.Trim() : job.Codec;
        int newCq = config.DefaultCq;
        string newPrecision = !string.IsNullOrWhiteSpace(config.Precision) ? config.Precision.Trim() : job.Precision;
        string newDeinterlace = !string.IsNullOrWhiteSpace(config.DeinterlaceMode) ? config.DeinterlaceMode.Trim() : job.Deinterlace;
        string newBitDepth = !string.IsNullOrWhiteSpace(config.OutputBitDepth) ? config.OutputBitDepth.Trim() : job.BitDepth;
        int newChunkSeconds = Math.Clamp(config.ChunkSeconds, 5, 600);
        int newGpuIndex = config.GpuIndices.Length > 0 ? config.GpuIndices[0] : job.GpuIndex;
        bool newAllowCpuFallback = config.AllowCpuEncodeFallback;
        OutputMode newOutputMode = config.OutputMode;
        bool newReplaceOriginal = newOutputMode == OutputMode.ReplaceOriginalWithTrash;
        string newTrashFolderName = string.IsNullOrWhiteSpace(config.TrashFolderName)
            ? ".aiupscale-trash"
            : config.TrashFolderName.Trim();
        int newTrashRetentionDays = Math.Max(0, config.TrashRetentionDays);
        string newModelId = !string.IsNullOrWhiteSpace(resolvedModelId)
            ? resolvedModelId.Trim()
            : job.ModelId;

        string newOutputPath = OutputPathResolver.Resolve(
            job.SourcePath,
            config,
            targetHeight: newTargetHeight,
            targetWidth: null,
            modelId: newModelId,
            codec: newCodec,
            overrideMode: newOutputMode);

        bool changed =
            !string.Equals(job.ModelId, newModelId, StringComparison.Ordinal) ||
            job.TargetHeight != newTargetHeight ||
            !string.Equals(job.Codec, newCodec, StringComparison.OrdinalIgnoreCase) ||
            job.Cq != newCq ||
            !string.Equals(job.Precision, newPrecision, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(job.Deinterlace, newDeinterlace, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(job.BitDepth, newBitDepth, StringComparison.OrdinalIgnoreCase) ||
            job.ChunkSeconds != newChunkSeconds ||
            job.AllowCpuFallback != newAllowCpuFallback ||
            job.OutputMode != newOutputMode ||
            !string.Equals(job.OutputPath, newOutputPath, StringComparison.Ordinal);

        job.ModelId = newModelId;
        job.TargetHeight = newTargetHeight;
        job.TargetWidth = null;
        job.Codec = newCodec;
        job.Cq = newCq;
        job.Precision = newPrecision;
        job.Deinterlace = newDeinterlace;
        job.BitDepth = newBitDepth;
        job.ChunkSeconds = newChunkSeconds;
        job.GpuIndex = newGpuIndex;
        job.AllowCpuFallback = newAllowCpuFallback;
        job.OutputMode = newOutputMode;
        job.ReplaceOriginal = newReplaceOriginal;
        job.TrashFolderName = newTrashFolderName;
        job.TrashRetentionDays = newTrashRetentionDays;
        job.OutputPath = newOutputPath;

        if (changed)
        {
            job.ProgressPercent = 0.0;
            job.CompletedChunks = 0;
            job.TotalChunks = 0;
            job.AvgFps = 0.0;
            job.EtaSeconds = null;
            job.LibraryRefreshed = false;
            job.CacheCleaned = false;
        }

        return changed;
    }

    /// <summary>
    /// Manually resumes a cached job discovered on a specific worker host, restoring its exact
    /// job ID, saved upscaling/encoding settings, chunk counts, and worker pin so all cached chunks
    /// on that worker are reused without re-encoding.
    /// </summary>
    public async Task<UpscaleJob> ResumeFromWorkerCacheAsync(
        WorkerCacheEntry cacheEntry,
        Guid itemId,
        string itemName,
        Guid requestedByUserId,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(cacheEntry);
        if (!IsValidJobId(cacheEntry.JobId))
        {
            throw new InvalidOperationException($"Invalid cached job ID '{cacheEntry.JobId}'.");
        }

        if (!cacheEntry.SourceExists)
        {
            throw new InvalidOperationException($"Source file '{cacheEntry.SourcePath}' is no longer accessible on worker '{cacheEntry.WorkerName}'.");
        }

        if (cacheEntry.IsRunning)
        {
            throw new InvalidOperationException($"Cached job '{cacheEntry.JobId}' is already running on '{cacheEntry.WorkerName}'.");
        }

        if (string.Equals(cacheEntry.State, "completed", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException($"Cached job '{cacheEntry.JobId}' is already completed.");
        }

        WorkerNodeConfig? targetNode = !string.IsNullOrWhiteSpace(cacheEntry.WorkerUrl)
            ? _poolRouter?.FindNodeByUrl(cacheEntry.WorkerUrl)
            : null;
        if (targetNode is not null)
        {
            if (!targetNode.Enabled)
            {
                throw new InvalidOperationException($"Worker '{targetNode.Name}' is disabled; enable it before resuming its cache.");
            }

            if (!targetNode.AllowBatch)
            {
                throw new InvalidOperationException($"Worker '{targetNode.Name}' is set to Real-Time Only; allow Batch on it to resume its cache.");
            }
        }

        string normalizedWorkerUrl = targetNode?.GetEffectiveUrl()
            ?? (cacheEntry.WorkerUrl?.Trim().TrimEnd('/') ?? string.Empty);
        string workerName = targetNode?.Name
            ?? (string.IsNullOrWhiteSpace(cacheEntry.WorkerName) ? normalizedWorkerUrl : cacheEntry.WorkerName);

        WorkerJobSettings s = cacheEntry.Settings ?? new WorkerJobSettings();
        UpscaleJob? existing = _store.GetById(cacheEntry.JobId);

        string sourcePath = !string.IsNullOrWhiteSpace(cacheEntry.JellyfinSourcePath)
            ? cacheEntry.JellyfinSourcePath
            : (!string.IsNullOrWhiteSpace(existing?.SourcePath) ? existing.SourcePath : cacheEntry.SourcePath);
        string outputPath = !string.IsNullOrWhiteSpace(cacheEntry.JellyfinOutputPath)
            ? cacheEntry.JellyfinOutputPath
            : (!string.IsNullOrWhiteSpace(existing?.OutputPath) ? existing.OutputPath : cacheEntry.OutputPath);

        string resolvedName = !string.IsNullOrWhiteSpace(itemName)
            ? itemName
            : (!string.IsNullOrWhiteSpace(existing?.ItemName)
                ? existing.ItemName
                : Path.GetFileNameWithoutExtension(sourcePath));

        UpscaleJob job = existing ?? new UpscaleJob
        {
            Id = cacheEntry.JobId,
            CreatedAtUtc = DateTime.TryParse(cacheEntry.CreatedAt, out DateTime parsedCreated)
                ? parsedCreated.ToUniversalTime()
                : DateTime.UtcNow
        };

        job.ItemId = itemId != Guid.Empty ? itemId : job.ItemId;
        job.ItemName = resolvedName;
        if (job.RequestedByUserId == Guid.Empty)
        {
            job.RequestedByUserId = requestedByUserId;
        }

        job.SourcePath = sourcePath;
        job.OutputPath = outputPath;
        job.ModelId = string.IsNullOrWhiteSpace(s.ModelId) ? job.ModelId : s.ModelId.Trim();
        job.Backend = string.IsNullOrWhiteSpace(s.Backend) ? "auto" : s.Backend.Trim();
        job.Precision = string.IsNullOrWhiteSpace(s.Precision) ? "auto" : s.Precision.Trim();
        job.TargetHeight = s.TargetHeight > 0 ? s.TargetHeight : job.TargetHeight;
        job.TargetWidth = s.TargetWidth;
        job.Codec = string.IsNullOrWhiteSpace(s.Codec) ? "hevc_nvenc" : s.Codec.Trim();
        job.Cq = s.Cq > 0 ? s.Cq : 20;
        job.Preset = string.IsNullOrWhiteSpace(s.Preset) ? "p4" : s.Preset.Trim();
        job.ChunkSeconds = Math.Clamp(s.ChunkSeconds > 0 ? s.ChunkSeconds : 45, 5, 600);
        job.GpuIndex = Math.Max(0, s.GpuIndex);
        job.Deinterlace = string.IsNullOrWhiteSpace(s.Deinterlace) ? "auto" : s.Deinterlace.Trim();
        job.BitDepth = string.IsNullOrWhiteSpace(s.BitDepth) ? "auto" : s.BitDepth.Trim();
        job.AllowCpuFallback = s.AllowCpuFallback;
        job.ReplaceOriginal = s.ReplaceOriginal;
        job.OutputMode = s.ReplaceOriginal ? OutputMode.ReplaceOriginalWithTrash : job.OutputMode;
        job.TrashFolderName = string.IsNullOrWhiteSpace(s.TrashFolderName) ? ".aiupscale-trash" : s.TrashFolderName.Trim();
        job.TrashRetentionDays = Math.Max(0, s.TrashRetentionDays);
        job.BypassScheduleWindow = true;
        job.CompletedChunks = cacheEntry.CompletedChunks;
        job.TotalChunks = cacheEntry.TotalChunks;
        job.ProgressPercent = cacheEntry.ProgressPercent;
        job.ActiveBackend = cacheEntry.ActiveBackend;
        job.ActiveDevice = cacheEntry.ActiveDevice;
        job.ActivePrecision = cacheEntry.ActivePrecision;
        job.ActiveEncoder = cacheEntry.ActiveEncoder;
        job.Error = null;
        job.CompletedAtUtc = null;
        job.LibraryRefreshed = false;
        job.CacheCleaned = false;
        job.WorkerUrl = string.IsNullOrWhiteSpace(normalizedWorkerUrl) ? job.WorkerUrl : normalizedWorkerUrl;
        job.WorkerName = string.IsNullOrWhiteSpace(workerName) ? job.WorkerName : workerName;
        job.PreferredWorkerUrl = string.IsNullOrWhiteSpace(normalizedWorkerUrl) ? null : normalizedWorkerUrl;
        job.PreferredWorkerName = string.IsNullOrWhiteSpace(workerName) ? null : workerName;
        job.State = UpscaleJobState.Queued;

        _store.Upsert(job);

        try
        {
            await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Immediate dispatch after resuming cached job {JobId} failed; scheduled task will retry.", job.Id);
        }

        return _store.GetById(job.Id) ?? job;
    }

    public async Task<bool> CancelJobAsync(
        string jobId,
        bool deleteCache = false,
        CancellationToken cancellationToken = default)
    {
        UpscaleJob? job = _store.GetById(jobId);
        if (job is null)
        {
            return false;
        }

        try
        {
            await _worker.CancelBatchJobAsync(jobId, deleteCache, job.WorkerUrl, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Worker cancel request failed for {JobId}; cancelling locally.", jobId);
        }

        job.State = UpscaleJobState.Cancelled;
        _store.Upsert(job);
        return true;
    }

    /// <summary>
    /// Deletes all failed and cancelled jobs from the queue (and cleans up their worker chunk caches).
    /// When <paramref name="onlyForUserId"/> is provided, only jobs owned by that user are removed.
    /// </summary>
    public async Task<int> ClearFailedAndCancelledJobsAsync(
        Guid? onlyForUserId = null,
        CancellationToken cancellationToken = default)
    {
        List<UpscaleJob> targets = _store.GetAll()
            .Where(j =>
                (j.State == UpscaleJobState.Failed || j.State == UpscaleJobState.Cancelled) &&
                (!onlyForUserId.HasValue || j.RequestedByUserId == onlyForUserId.Value))
            .ToList();

        int removed = 0;
        foreach (UpscaleJob job in targets)
        {
            try
            {
                await _worker.CancelBatchJobAsync(job.Id, deleteCache: true, job.WorkerUrl, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Worker cache cleanup skipped while clearing job {JobId}.", job.Id);
            }

            if (_store.Delete(job.Id))
            {
                removed++;
            }
        }

        if (removed > 0)
        {
            _logger.LogInformation("Cleared {Count} failed/cancelled pre-upscale job(s) from the queue.", removed);
        }

        return removed;
    }

    /// <summary>
    /// Removes all completed pre-upscaling jobs from history (and cleans their temporary worker chunk caches
    /// without touching the finalized upscaled output files).
    /// When <paramref name="onlyForUserId"/> is provided, only completed jobs owned by that user are removed.
    /// </summary>
    public async Task<int> ClearCompletedJobsAsync(
        Guid? onlyForUserId = null,
        CancellationToken cancellationToken = default)
    {
        List<UpscaleJob> targets = _store.GetAll()
            .Where(j =>
                j.State == UpscaleJobState.Completed &&
                (!onlyForUserId.HasValue || j.RequestedByUserId == onlyForUserId.Value))
            .ToList();

        int removed = 0;
        foreach (UpscaleJob job in targets)
        {
            if (await DeleteCompletedJobRecordAsync(job, cancellationToken).ConfigureAwait(false))
            {
                removed++;
            }
        }

        if (removed > 0)
        {
            _logger.LogInformation("Cleared {Count} completed pre-upscale job(s) from history.", removed);
        }

        return removed;
    }

    /// <summary>
    /// Removes a single completed pre-upscaling job from history (and cleans its temporary worker chunk cache
    /// without touching the finalized upscaled output file).
    /// </summary>
    public async Task<bool> RemoveCompletedJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
    {
        UpscaleJob? job = _store.GetById(jobId);
        if (job is null)
        {
            return false;
        }

        if (job.State != UpscaleJobState.Completed)
        {
            throw new InvalidOperationException("Only completed jobs can be removed from completed history.");
        }

        return await DeleteCompletedJobRecordAsync(job, cancellationToken).ConfigureAwait(false);
    }

    private async Task<bool> DeleteCompletedJobRecordAsync(
        UpscaleJob job,
        CancellationToken cancellationToken)
    {
        try
        {
            await _worker.DeleteWorkerCacheAsync(job.Id, job.WorkerUrl, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker cache cleanup skipped while removing completed job {JobId}.", job.Id);
        }

        return _store.Delete(job.Id);
    }

    /// <summary>
    /// Stops and cancels all non-terminal jobs (queued, processing, paused, interrupted, muxing).
    /// Queued jobs are marked cancelled first so stopping active jobs never dispatches another queued item.
    /// </summary>
    public async Task<int> CancelAllActiveJobsAsync(
        bool deleteCache = false,
        Guid? onlyForUserId = null,
        CancellationToken cancellationToken = default)
    {
        List<UpscaleJob> targets = _store.GetAll()
            .Where(j =>
                !j.IsTerminal &&
                (!onlyForUserId.HasValue || j.RequestedByUserId == onlyForUserId.Value))
            .ToList();

        if (targets.Count == 0)
        {
            return 0;
        }

        // Mark all targeted jobs cancelled in SQLite first so worker events / reconcile
        // cannot dispatch another queued job while active jobs are being cancelled.
        foreach (UpscaleJob job in targets)
        {
            job.State = UpscaleJobState.Cancelled;
            _store.Upsert(job);
        }

        foreach (UpscaleJob job in targets)
        {
            try
            {
                await _worker.CancelBatchJobAsync(job.Id, deleteCache, job.WorkerUrl, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Worker cancel request failed while stopping all jobs for {JobId}.", job.Id);
            }
        }

        _logger.LogInformation("Stopped and cancelled {Count} active/queued pre-upscale job(s).", targets.Count);
        return targets.Count;
    }

    /// <summary>
    /// Assigns (or clears when <paramref name="workerUrl"/> is null/empty) a target batch worker host
    /// for any non-completed job, including actively running jobs (which are cleanly stopped on the
    /// current host, have their chunk cache transferred to the new host so completed chunks are preserved,
    /// and are immediately queued for the new host). Strictly rejects hosts locked to Real-Time Only.
    /// </summary>
    public async Task<UpscaleJob?> AssignJobWorkerAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        UpscaleJob? job = _store.GetById(jobId);
        if (job is null)
        {
            return null;
        }

        if (job.State == UpscaleJobState.Completed)
        {
            throw new InvalidOperationException("Cannot reassign a completed job.");
        }

        string? targetUrl = null;
        string? targetName = null;
        if (!string.IsNullOrWhiteSpace(workerUrl))
        {
            WorkerNodeConfig target = ValidateBatchTargetWorker(workerUrl, job.TargetHeight);
            targetUrl = target.GetEffectiveUrl();
            targetName = target.Name;
        }

        string? previousWorkerUrl = job.WorkerUrl?.Trim().TrimEnd('/');
        bool wasActive = job.IsActiveOnWorker;
        bool wasStaged = job.IsPrefetchingOrStaged;

        if (wasActive || wasStaged)
        {
            (bool alreadyOnTarget, _) = await MigrateActiveJobOffCurrentWorkerAsync(
                job,
                targetUrl,
                targetName,
                deleteCacheIfNoChunks: wasStaged && job.CompletedChunks == 0,
                cancellationToken).ConfigureAwait(false);
            if (alreadyOnTarget)
            {
                return job;
            }
        }

        await RelocateJobCacheForReassignmentAsync(
            job,
            previousWorkerUrl,
            targetUrl,
            targetName,
            wasActive,
            cancellationToken).ConfigureAwait(false);

        job.PreferredWorkerUrl = targetUrl;
        job.PreferredWorkerName = targetName;
        _store.Upsert(job);

        try
        {
            await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Immediate dispatch after reassigning job {JobId} skipped.", jobId);
        }

        return _store.GetById(jobId) ?? job;
    }

    /// <summary>
    /// Bulk-reassigns matching jobs (by explicit <paramref name="jobIds"/> or optional <paramref name="sourceWorkerUrl"/>)
    /// to <paramref name="targetWorkerUrl"/> (or Auto when null/empty), moving cached chunks to the new worker
    /// so progress is preserved, and strictly excluding Real-Time Only hosts.
    /// </summary>
    public async Task<BulkReassignWorkerResult> ReassignJobsWorkerAsync(
        string? targetWorkerUrl,
        IEnumerable<string>? jobIds = null,
        string? sourceWorkerUrl = null,
        bool includeActive = false,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? targetNode = null;
        string? normalizedTargetUrl = null;
        string? targetName = null;
        if (!string.IsNullOrWhiteSpace(targetWorkerUrl))
        {
            targetNode = ValidateBatchTargetWorker(targetWorkerUrl, requiredTargetHeight: 0);
            normalizedTargetUrl = targetNode.GetEffectiveUrl();
            targetName = targetNode.Name;
        }

        HashSet<string>? explicitIds = jobIds is not null
            ? jobIds.Where(IsValidJobId).ToHashSet(StringComparer.Ordinal)
            : null;
        if (explicitIds is { Count: 0 })
        {
            explicitIds = null;
        }

        string? normalizedSourceUrl = string.IsNullOrWhiteSpace(sourceWorkerUrl)
            ? null
            : sourceWorkerUrl.Trim().TrimEnd('/');

        List<UpscaleJob> candidates = _store.GetAll()
            .Where(j => j.State != UpscaleJobState.Completed)
            .Where(j =>
            {
                if (explicitIds is not null)
                {
                    return explicitIds.Contains(j.Id);
                }

                bool stateEligible = j.State is UpscaleJobState.Queued
                        or UpscaleJobState.Interrupted
                        or UpscaleJobState.Paused
                        or UpscaleJobState.Staging
                        or UpscaleJobState.Staged
                    || (includeActive && j.IsActiveOnWorker);
                if (!stateEligible)
                {
                    return false;
                }

                if (normalizedSourceUrl is not null)
                {
                    string? activeUrl = j.WorkerUrl?.Trim().TrimEnd('/');
                    string? prefUrl = j.PreferredWorkerUrl?.Trim().TrimEnd('/');
                    return string.Equals(activeUrl, normalizedSourceUrl, StringComparison.OrdinalIgnoreCase)
                        || string.Equals(prefUrl, normalizedSourceUrl, StringComparison.OrdinalIgnoreCase);
                }

                return true;
            })
            .ToList();

        int reassigned = 0;
        int migratedActive = 0;
        int cacheMovedCount = 0;
        long cacheTransferredBytes = 0;
        var skippedReasons = new List<string>();
        var cacheTransferNotes = new List<string>();

        foreach (UpscaleJob job in candidates)
        {
            if (targetNode is not null && !targetNode.CanHandleBatchJob(job.TargetHeight))
            {
                skippedReasons.Add(
                    $"'{job.ItemName}' targets {job.TargetHeight}p which exceeds {targetNode.Name}'s {targetNode.MaxTargetHeight}p limit.");
                continue;
            }

            string? previousWorkerUrl = job.WorkerUrl?.Trim().TrimEnd('/');
            bool wasActive = job.IsActiveOnWorker;
            bool wasStaged = job.IsPrefetchingOrStaged;

            if (wasActive || wasStaged)
            {
                (bool alreadyOnTarget, bool migrated) = await MigrateActiveJobOffCurrentWorkerAsync(
                    job,
                    normalizedTargetUrl,
                    targetName,
                    deleteCacheIfNoChunks: wasStaged && job.CompletedChunks == 0,
                    cancellationToken).ConfigureAwait(false);
                if (alreadyOnTarget)
                {
                    reassigned++;
                    continue;
                }

                if (migrated && wasActive)
                {
                    migratedActive++;
                }
            }

            WorkerCacheTransferResult transfer = await RelocateJobCacheForReassignmentAsync(
                job,
                previousWorkerUrl,
                normalizedTargetUrl,
                targetName,
                wasActive,
                cancellationToken).ConfigureAwait(false);
            if (transfer.Transferred)
            {
                cacheMovedCount++;
                cacheTransferredBytes += transfer.TransferredBytes;
            }
            else if (!string.IsNullOrWhiteSpace(transfer.Error))
            {
                cacheTransferNotes.Add($"'{job.ItemName}': {transfer.Error}");
            }

            job.PreferredWorkerUrl = normalizedTargetUrl;
            job.PreferredWorkerName = targetName;
            _store.Upsert(job);
            reassigned++;
        }

        if (reassigned > 0)
        {
            try
            {
                await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Immediate dispatch after bulk worker reassignment skipped.");
            }
        }

        return new BulkReassignWorkerResult
        {
            ReassignedCount = reassigned,
            MigratedActiveCount = migratedActive,
            CacheMovedCount = cacheMovedCount,
            CacheTransferredBytes = cacheTransferredBytes,
            SkippedCount = skippedReasons.Count,
            TargetWorkerName = targetName,
            TargetWorkerUrl = normalizedTargetUrl,
            SkippedReasons = skippedReasons,
            CacheTransferNotes = cacheTransferNotes
        };
    }

    private async Task<(bool AlreadyOnTarget, bool Migrated)> MigrateActiveJobOffCurrentWorkerAsync(
        UpscaleJob job,
        string? targetUrl,
        string? targetName,
        bool deleteCacheIfNoChunks,
        CancellationToken cancellationToken)
    {
        string? currentUrl = job.WorkerUrl?.Trim().TrimEnd('/');
        bool sameActiveWorker = !string.IsNullOrWhiteSpace(targetUrl) &&
            !string.IsNullOrWhiteSpace(currentUrl) &&
            string.Equals(currentUrl, targetUrl, StringComparison.OrdinalIgnoreCase);

        if (sameActiveWorker)
        {
            job.PreferredWorkerUrl = targetUrl;
            job.PreferredWorkerName = targetName;
            _store.Upsert(job);
            return (true, false);
        }

        try
        {
            await _worker
                .CancelBatchJobAsync(job.Id, deleteCache: deleteCacheIfNoChunks, currentUrl, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(
                ex,
                "Cancel on previous worker {OldWorker} failed while migrating active job {JobId}; continuing reassignment.",
                job.WorkerName ?? currentUrl ?? "unknown",
                job.Id);
        }

        if (deleteCacheIfNoChunks)
        {
            job.WorkerUrl = null;
            job.WorkerName = null;
        }

        job.Error = null;
        job.AvgFps = 0.0;
        job.EtaSeconds = null;
        job.State = UpscaleJobState.Queued;
        return (false, true);
    }

    private async Task<WorkerCacheTransferResult> RelocateJobCacheForReassignmentAsync(
        UpscaleJob job,
        string? sourceWorkerUrl,
        string? targetWorkerUrl,
        string? targetWorkerName,
        bool hadWorkerActivity,
        CancellationToken cancellationToken)
    {
        string? srcNorm = string.IsNullOrWhiteSpace(sourceWorkerUrl) ? null : sourceWorkerUrl.Trim().TrimEnd('/');
        string? dstNorm = string.IsNullOrWhiteSpace(targetWorkerUrl) ? null : targetWorkerUrl.Trim().TrimEnd('/');

        if (srcNorm is null)
        {
            return new WorkerCacheTransferResult { JobId = job.Id, Transferred = false };
        }

        if (dstNorm is null)
        {
            // Reassigned to Auto: keep WorkerUrl pointing to the cache owner only when cached progress exists,
            // so ReconcileAndDispatchAsync moves the cache once a concrete destination worker is selected.
            if (!hadWorkerActivity && job.CompletedChunks <= 0 && job.TotalChunks <= 0)
            {
                job.WorkerUrl = null;
                job.WorkerName = null;
            }

            return new WorkerCacheTransferResult { JobId = job.Id, Transferred = false };
        }

        if (string.Equals(srcNorm, dstNorm, StringComparison.OrdinalIgnoreCase))
        {
            return new WorkerCacheTransferResult { JobId = job.Id, Transferred = false };
        }

        if (!hadWorkerActivity && job.CompletedChunks <= 0 && job.TotalChunks <= 0)
        {
            job.WorkerUrl = null;
            job.WorkerName = null;
            return new WorkerCacheTransferResult { JobId = job.Id, Transferred = false };
        }

        WorkerCacheTransferResult result = await TryTransferJobCacheAsync(
            job,
            srcNorm,
            dstNorm,
            targetWorkerName,
            cancellationToken).ConfigureAwait(false);

        if (!result.Transferred)
        {
            // Clear stale source pointer so dispatch to targetWorkerUrl proceeds cleanly without re-attempting.
            job.WorkerUrl = null;
            job.WorkerName = null;
        }

        return result;
    }

    private async Task<WorkerCacheTransferResult> TryTransferJobCacheAsync(
        UpscaleJob job,
        string sourceWorkerUrl,
        string targetWorkerUrl,
        string? targetWorkerName,
        CancellationToken cancellationToken)
    {
        try
        {
            WorkerCacheTransferResult result = await _worker
                .TransferBatchJobCacheAsync(
                    job.Id,
                    sourceWorkerUrl,
                    targetWorkerUrl,
                    job.SourcePath,
                    job.OutputPath,
                    deleteSourceAfterTransfer: true,
                    cancellationToken)
                .ConfigureAwait(false);

            if (result.Transferred)
            {
                job.WorkerUrl = targetWorkerUrl;
                job.WorkerName = string.IsNullOrWhiteSpace(targetWorkerName) ? targetWorkerUrl : targetWorkerName;
                if (result.TotalChunks > 0)
                {
                    job.CompletedChunks = result.CompletedChunks;
                    job.TotalChunks = result.TotalChunks;
                    job.ProgressPercent = result.ProgressPercent;
                }

                _logger.LogInformation(
                    "Moved chunk cache for job {JobId} ({Done}/{Total} chunks, {Bytes} bytes) from {OldWorker} to {NewWorker}.",
                    job.Id,
                    result.CompletedChunks,
                    result.TotalChunks,
                    result.TransferredBytes,
                    sourceWorkerUrl,
                    targetWorkerUrl);
            }

            return result;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(
                ex,
                "Cache transfer for job {JobId} from {OldWorker} to {NewWorker} failed; continuing reassignment without moving cache.",
                job.Id,
                sourceWorkerUrl,
                targetWorkerUrl);
            return new WorkerCacheTransferResult
            {
                JobId = job.Id,
                Transferred = false,
                Error = ex.Message
            };
        }
    }

    private async Task EnsureCacheOnTargetWorkerBeforeDispatchAsync(
        UpscaleJob job,
        WorkerNodeConfig targetNode,
        CancellationToken cancellationToken)
    {
        string targetUrl = targetNode.GetEffectiveUrl();
        string? currentCacheUrl = job.WorkerUrl?.Trim().TrimEnd('/');
        if (string.IsNullOrWhiteSpace(currentCacheUrl) ||
            string.Equals(currentCacheUrl, targetUrl, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        WorkerCacheTransferResult transfer = await TryTransferJobCacheAsync(
            job,
            currentCacheUrl,
            targetUrl,
            targetNode.Name,
            cancellationToken).ConfigureAwait(false);
        if (transfer.Transferred)
        {
            _store.Upsert(job);
        }
    }

    private WorkerNodeConfig ValidateBatchTargetWorker(string workerUrl, int requiredTargetHeight)
    {
        WorkerNodeConfig? target = _poolRouter?.FindNodeByUrl(workerUrl);
        if (target is null)
        {
            throw new InvalidOperationException($"Worker host '{workerUrl}' was not found in the configured worker pool.");
        }

        if (!target.Enabled)
        {
            throw new InvalidOperationException($"Worker '{target.Name}' is disabled.");
        }

        if (!target.AllowBatch)
        {
            throw new InvalidOperationException($"Worker '{target.Name}' is locked to Real-Time Only and cannot accept batch queue jobs.");
        }

        if (requiredTargetHeight > 0 && target.MaxTargetHeight > 0 && requiredTargetHeight > target.MaxTargetHeight)
        {
            throw new InvalidOperationException(
                $"Worker '{target.Name}' is limited to {target.MaxTargetHeight}p max target height (job targets {requiredTargetHeight}p).");
        }

        return target;
    }

    /// <summary>
    /// Explicitly splits all currently queued/interrupted jobs across eligible batch-capable worker hosts
    /// according to <paramref name="modeOverride"/> (or <see cref="PluginConfiguration.QueueDistributionMode"/>),
    /// strictly excluding workers locked to Real-Time Only, then immediately dispatches ready slots.
    /// Pass <c>"auto"</c> or <c>"clear"</c> to clear pre-assignments back to dynamic pool dispatch.
    /// </summary>
    public async Task<QueueDistributionResult> DistributeQueuedJobsAsync(
        string? modeOverride = null,
        CancellationToken cancellationToken = default)
    {
        PluginConfiguration config = _configProvider();
        string rawMode = (modeOverride ?? config.QueueDistributionMode ?? "split_balanced").Trim().ToLowerInvariant();
        bool clearOnly = rawMode is "auto" or "clear";
        string effectiveMode = clearOnly ? "auto" : WorkerPoolRouter.NormalizeDistributionMode(rawMode);

        List<WorkerNodeConfig> allEnabled = _poolRouter?.GetConfiguredNodes() ?? [];
        List<string> blockedRtOnly = allEnabled
            .Where(n => !n.AllowBatch)
            .Select(n => n.Name)
            .ToList();

        List<UpscaleJob> allJobs = _store.GetAll();
        List<UpscaleJob> queuedJobs = allJobs
            .Where(j => j.State is UpscaleJobState.Queued or UpscaleJobState.Interrupted)
            .OrderBy(j => j.State == UpscaleJobState.Interrupted ? 0 : 1)
            .ThenBy(j => j.CreatedAtUtc)
            .ToList();

        var assignmentsByWorker = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        if (clearOnly)
        {
            foreach (UpscaleJob job in queuedJobs)
            {
                job.PreferredWorkerUrl = null;
                job.PreferredWorkerName = null;
                _store.Upsert(job);
            }

            try
            {
                await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Immediate dispatch after clearing worker assignments skipped.");
            }

            return new QueueDistributionResult
            {
                Mode = "auto",
                DistributedCount = queuedJobs.Count,
                AssignmentsByWorker = assignmentsByWorker,
                RealtimeOnlyBlockedWorkers = blockedRtOnly
            };
        }

        List<WorkerNodeConfig> batchHosts = _poolRouter is not null
            ? await _poolRouter.GetOnlineBatchWorkersAsync(cancellationToken).ConfigureAwait(false)
            : [];
        if (batchHosts.Count == 0 && _poolRouter is not null)
        {
            // If all batch hosts are momentarily offline, still allow planning the split across enabled batch hosts
            // (strictly excluding Real-Time Only hosts).
            batchHosts = _poolRouter.GetBatchCapableNodes();
        }

        if (batchHosts.Count == 0)
        {
            // Clear any stale pins to Real-Time Only workers.
            foreach (UpscaleJob job in queuedJobs)
            {
                if (!string.IsNullOrWhiteSpace(job.PreferredWorkerUrl))
                {
                    job.PreferredWorkerUrl = null;
                    job.PreferredWorkerName = null;
                    _store.Upsert(job);
                }
            }

            return new QueueDistributionResult
            {
                Mode = effectiveMode,
                DistributedCount = 0,
                AssignmentsByWorker = assignmentsByWorker,
                RealtimeOnlyBlockedWorkers = blockedRtOnly
            };
        }

        // Track currently active load per batch host so balanced/weighted splits account for in-flight jobs.
        var assignedLoad = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (WorkerNodeConfig host in batchHosts)
        {
            string url = host.GetEffectiveUrl();
            int active = allJobs.Count(j =>
                j.IsActiveOnWorker &&
                string.Equals(j.WorkerUrl?.TrimEnd('/'), url, StringComparison.OrdinalIgnoreCase));
            assignedLoad[url] = active;
        }

        int rrIndex = 0;
        int distributedCount = 0;
        foreach (UpscaleJob job in queuedJobs)
        {
            List<WorkerNodeConfig> compatibleHosts = batchHosts
                .Where(h => h.CanHandleBatchJob(job.TargetHeight))
                .ToList();
            if (compatibleHosts.Count == 0)
            {
                continue;
            }

            WorkerNodeConfig chosen;
            if (string.Equals(effectiveMode, "single_worker", StringComparison.Ordinal))
            {
                chosen = compatibleHosts[0];
            }
            else if (string.Equals(effectiveMode, "split_round_robin", StringComparison.Ordinal))
            {
                chosen = compatibleHosts[rrIndex % compatibleHosts.Count];
                rrIndex++;
            }
            else if (string.Equals(effectiveMode, "split_weighted", StringComparison.Ordinal))
            {
                chosen = compatibleHosts
                    .OrderBy(h => (double)assignedLoad[h.GetEffectiveUrl()] / Math.Max(1, h.MaxConcurrentJobs))
                    .ThenByDescending(h => Math.Max(1, h.MaxConcurrentJobs))
                    .ThenBy(h => h.Priority)
                    .First();
            }
            else if (string.Equals(effectiveMode, "priority_fill", StringComparison.Ordinal))
            {
                WorkerNodeConfig? underCap = compatibleHosts
                    .OrderBy(h => h.Priority)
                    .FirstOrDefault(h => assignedLoad[h.GetEffectiveUrl()] < Math.Max(1, h.MaxConcurrentJobs));
                chosen = underCap ?? compatibleHosts
                    .OrderBy(h => assignedLoad[h.GetEffectiveUrl()])
                    .ThenBy(h => h.Priority)
                    .First();
            }
            else
            {
                // split_balanced: keep active + queued count evenly balanced across all compatible batch hosts
                chosen = compatibleHosts
                    .OrderBy(h => assignedLoad[h.GetEffectiveUrl()])
                    .ThenBy(h => (double)assignedLoad[h.GetEffectiveUrl()] / Math.Max(1, h.MaxConcurrentJobs))
                    .ThenBy(h => h.Priority)
                    .First();
            }

            string chosenUrl = chosen.GetEffectiveUrl();
            job.PreferredWorkerUrl = chosenUrl;
            job.PreferredWorkerName = chosen.Name;
            _store.Upsert(job);

            assignedLoad[chosenUrl] = assignedLoad.GetValueOrDefault(chosenUrl, 0) + 1;
            assignmentsByWorker[chosen.Name] = assignmentsByWorker.GetValueOrDefault(chosen.Name, 0) + 1;
            distributedCount++;
        }

        try
        {
            await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Immediate dispatch after distributing queue failed; scheduled task will retry.");
        }

        _logger.LogInformation(
            "Distributed {Count} queued job(s) across {HostCount} batch worker(s) using mode '{Mode}'.",
            distributedCount,
            batchHosts.Count,
            effectiveMode);

        return new QueueDistributionResult
        {
            Mode = effectiveMode,
            DistributedCount = distributedCount,
            AssignmentsByWorker = assignmentsByWorker,
            RealtimeOnlyBlockedWorkers = blockedRtOnly
        };
    }

    /// <summary>
    /// Applies a real-time job update pushed over the worker's <c>WS /events</c> stream,
    /// immediately refreshing the item's parent folder on completion and dispatching the next queued job.
    /// </summary>
    public async Task<bool> ApplyWorkerEventAsync(
        WorkerEventMessage evt,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(evt);
        if (!IsValidJobId(evt.JobId))
        {
            return false;
        }

        UpscaleJob? job = _store.GetById(evt.JobId!);
        if (job is null)
        {
            return false;
        }

        // Ignore stale events arriving from a previous worker after live reassignment.
        if (!string.IsNullOrWhiteSpace(evt.WorkerUrl))
        {
            string evtUrl = evt.WorkerUrl.Trim().TrimEnd('/');
            if (!string.IsNullOrWhiteSpace(job.WorkerUrl) &&
                !string.Equals(job.WorkerUrl.Trim().TrimEnd('/'), evtUrl, StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }

            if (job.State == UpscaleJobState.Queued &&
                !string.IsNullOrWhiteSpace(job.PreferredWorkerUrl) &&
                !string.Equals(job.PreferredWorkerUrl.Trim().TrimEnd('/'), evtUrl, StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }
        }

        if (job.State == UpscaleJobState.Queued &&
            !string.IsNullOrWhiteSpace(evt.State) &&
            UpscaleJob.ParseWorkerState(evt.State) is UpscaleJobState.Cancelled or UpscaleJobState.Paused or UpscaleJobState.Failed)
        {
            return false;
        }

        if (!string.IsNullOrWhiteSpace(evt.State))
        {
            job.State = UpscaleJob.ParseWorkerState(evt.State);
        }

        if (evt.ProgressPercent.HasValue)
        {
            job.ProgressPercent = evt.ProgressPercent.Value;
        }

        if (evt.CompletedChunks.HasValue)
        {
            job.CompletedChunks = evt.CompletedChunks.Value;
        }

        if (evt.TotalChunks.HasValue)
        {
            job.TotalChunks = evt.TotalChunks.Value;
        }

        if (evt.AvgFps.HasValue)
        {
            job.AvgFps = evt.AvgFps.Value;
        }

        if (evt.EtaSeconds.HasValue)
        {
            job.EtaSeconds = evt.EtaSeconds.Value;
        }

        ApplyRuntimeMetadata(
            job,
            evt.ActiveBackend,
            evt.ActiveDevice,
            evt.ActivePrecision,
            evt.ActiveEncoder,
            evt.BackendWarning,
            evt.Error);

        bool completedEvent = string.Equals(evt.Event, "job_completed", StringComparison.OrdinalIgnoreCase)
            || job.State == UpscaleJobState.Completed;
        if (completedEvent)
        {
            job.State = UpscaleJobState.Completed;
            job.ProgressPercent = 100.0;
            job.EtaSeconds = 0.0;
            if (!job.CompletedAtUtc.HasValue)
            {
                job.CompletedAtUtc = DateTime.UtcNow;
            }
        }

        _store.Upsert(job);

        if (completedEvent && !job.LibraryRefreshed)
        {
            await TryRefreshLibraryAsync(job, cancellationToken).ConfigureAwait(false);
            _store.Upsert(job);
        }

        if (job.IsTerminal
            || job.State is UpscaleJobState.Paused or UpscaleJobState.Muxing or UpscaleJobState.Finalizing)
        {
            await ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        }

        return true;
    }

    private static async Task RefreshItemOrParentAsync(
        ILibraryManager libraryManager,
        IFileSystem fileSystem,
        Guid itemId,
        CancellationToken cancellationToken)
    {
        BaseItem? item = libraryManager.GetItemById(itemId);
        if (item is not null)
        {
            var refreshOptions = new MetadataRefreshOptions(new DirectoryService(fileSystem))
            {
                MetadataRefreshMode = MetadataRefreshMode.Default,
                ImageRefreshMode = MetadataRefreshMode.Default,
                ReplaceAllMetadata = false,
                ReplaceAllImages = false
            };

            if (item.GetParent() is Folder parentFolder)
            {
                await parentFolder
                    .ValidateChildren(
                        new Progress<double>(),
                        refreshOptions,
                        recursive: false,
                        allowRemoveRoot: false,
                        cancellationToken)
                    .ConfigureAwait(false);
            }

            await item.RefreshMetadata(refreshOptions, cancellationToken).ConfigureAwait(false);
            return;
        }

        await libraryManager.ValidateMediaLibrary(new Progress<double>(), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Synchronizes job progress from the worker, refreshes Jellyfin libraries on completion,
    /// and dispatches or re-submits unfinished jobs (crash/restart recovery) up to MaxConcurrentJobs.
    /// </summary>
    public async Task ReconcileAndDispatchAsync(CancellationToken cancellationToken = default)
    {
        await _reconcileLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (!await _worker.IsHealthyAsync(cancellationToken).ConfigureAwait(false))
            {
                _logger.LogDebug("Skipping queue reconciliation: worker is unreachable.");
                return;
            }

            WorkerPoolJobsSnapshot snapshot = await _worker
                .GetBatchJobsSnapshotAsync(cancellationToken)
                .ConfigureAwait(false);
            Dictionary<string, WorkerJobManifest> workerMap = snapshot.Jobs.ToDictionary(j => j.JobId, StringComparer.Ordinal);
            List<UpscaleJob> localJobs = _store.GetAll();

            // 1. Sync state from worker(s) -> SQLite and refresh Jellyfin library on newly completed items.
            foreach (UpscaleJob job in localJobs)
            {
                if (workerMap.TryGetValue(job.Id, out WorkerJobManifest? remote))
                {
                    // Do not let a stale terminal/paused worker record or old-worker record overwrite a job
                    // that was just resumed, retried, or reassigned locally; Step 2 will dispatch it.
                    // Always accept a remote Completed state so already-completed jobs immediately transfer.
                    UpscaleJobState remoteState = UpscaleJob.ParseWorkerState(remote.State);
                    if (job.State == UpscaleJobState.Queued &&
                        remoteState != UpscaleJobState.Completed &&
                        (remoteState is UpscaleJobState.Cancelled or UpscaleJobState.Failed or UpscaleJobState.Paused ||
                         (!string.IsNullOrWhiteSpace(job.PreferredWorkerUrl) &&
                          !string.IsNullOrWhiteSpace(remote.WorkerUrl) &&
                          !string.Equals(job.PreferredWorkerUrl.TrimEnd('/'), remote.WorkerUrl.TrimEnd('/'), StringComparison.OrdinalIgnoreCase))))
                    {
                        continue;
                    }

                    ApplyWorkerManifest(job, remote);
                    if (job.State == UpscaleJobState.Completed && !job.LibraryRefreshed)
                    {
                        await TryRefreshLibraryAsync(job, cancellationToken).ConfigureAwait(false);
                    }

                    _store.Upsert(job);
                }
                else if (job.IsActiveOnWorker || job.IsPrefetchingOrStaged)
                {
                    // Only mark Interrupted/Queued if the assigned worker actually responded (confirming it lost
                    // in-memory state after restart) or if no worker URL was recorded. If the assigned host
                    // is merely unreachable right now, avoid re-dispatching the same file to another host.
                    bool assignedHostOnline =
                        snapshot.OnlineWorkerUrls.Count == 0 ||
                        string.IsNullOrWhiteSpace(job.WorkerUrl) ||
                        snapshot.OnlineWorkerUrls.Contains(job.WorkerUrl.TrimEnd('/'));

                    if (assignedHostOnline)
                    {
                        job.State = job.IsPrefetchingOrStaged ? UpscaleJobState.Queued : UpscaleJobState.Interrupted;
                        if (job.State == UpscaleJobState.Queued && job.CompletedChunks == 0)
                        {
                            job.WorkerUrl = null;
                            job.WorkerName = null;
                        }

                        _store.Upsert(job);
                    }
                    else
                    {
                        _logger.LogWarning(
                            "Assigned worker {Worker} for active job {JobId} is currently offline; waiting before re-dispatch.",
                            job.WorkerName ?? job.WorkerUrl,
                            job.Id);
                    }
                }
            }

            // 2. Dispatch GPU upscaling jobs (freeing GPU slots as soon as a job enters Muxing/Finalizing),
            //    then pre-stage up to 1x batch size extra jobs (2x batch size total pulled per worker)
            //    so the next job starts GPU upscaling immediately from local cache with zero NAS collision.
            PluginConfiguration config = _configProvider();
            bool withinScheduleWindow = config.BatchScheduleWindow.IsWithinWindow(_localNowProvider());
            bool usePoolScheduling = _poolRouter is not null && _poolRouter.HasExplicitWorkerPool();

            static int DispatchPriorityRank(UpscaleJobState state) => state switch
            {
                UpscaleJobState.Staged => 0,
                UpscaleJobState.Staging => 1,
                UpscaleJobState.Interrupted => 2,
                _ => 3
            };

            List<UpscaleJob> dispatchCandidates = localJobs
                .Where(j => j.State is UpscaleJobState.Staged or UpscaleJobState.Staging or UpscaleJobState.Interrupted or UpscaleJobState.Queued)
                .Where(j => withinScheduleWindow || j.BypassScheduleWindow)
                .OrderBy(j => DispatchPriorityRank(j.State))
                .ThenBy(j => j.CreatedAtUtc)
                .ToList();

            if (usePoolScheduling && _poolRouter is not null)
            {
                var gpuActiveByNode = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                var stagedByNode = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                foreach (UpscaleJob j in localJobs)
                {
                    if (string.IsNullOrWhiteSpace(j.WorkerUrl))
                    {
                        continue;
                    }

                    string key = j.WorkerUrl.TrimEnd('/');
                    if (j.ConsumesGpuSlot)
                    {
                        gpuActiveByNode[key] = gpuActiveByNode.GetValueOrDefault(key, 0) + 1;
                    }
                    else if (j.IsPrefetchingOrStaged)
                    {
                        stagedByNode[key] = stagedByNode.GetValueOrDefault(key, 0) + 1;
                    }
                }

                string distributionMode = WorkerPoolRouter.NormalizeDistributionMode(config.QueueDistributionMode);

                // Phase A: Fill GPU upscaling slots up to MaxConcurrentJobs per worker
                foreach (UpscaleJob job in dispatchCandidates)
                {
                    // Already-staged jobs stay bound to their resident worker and promote there as soon as a GPU slot opens.
                    if (job.IsPrefetchingOrStaged && !string.IsNullOrWhiteSpace(job.WorkerUrl))
                    {
                        WorkerNodeConfig? residentNode = _poolRouter.FindNodeByUrl(job.WorkerUrl);
                        if (residentNode is not null && residentNode.CanHandleBatchJob(job.TargetHeight))
                        {
                            string residentUrl = residentNode.GetEffectiveUrl();
                            bool residentOnline =
                                snapshot.OnlineWorkerUrls.Count == 0 ||
                                snapshot.OnlineWorkerUrls.Contains(residentUrl);
                            int residentGpuActive = gpuActiveByNode.GetValueOrDefault(residentUrl, 0);
                            int residentCap = Math.Max(1, residentNode.MaxConcurrentJobs);

                            if (!residentOnline || residentGpuActive >= residentCap)
                            {
                                continue;
                            }

                            try
                            {
                                WorkerCreateJobRequest promoteReq = BuildCreateJobRequest(job, config, residentNode);
                                WorkerJobManifest submitted = await _worker
                                    .SubmitBatchJobAsync(promoteReq, residentNode, cancellationToken)
                                    .ConfigureAwait(false);

                                ApplyWorkerManifest(job, submitted);
                                job.WorkerName = submitted.WorkerName ?? residentNode.Name;
                                job.WorkerUrl = submitted.WorkerUrl ?? residentUrl;
                                if (job.State is UpscaleJobState.Queued or UpscaleJobState.Staged)
                                {
                                    job.State = UpscaleJobState.Processing;
                                }

                                _store.Upsert(job);
                                stagedByNode[residentUrl] = Math.Max(0, stagedByNode.GetValueOrDefault(residentUrl, 0) - 1);
                                gpuActiveByNode[residentUrl] = residentGpuActive + 1;
                            }
                            catch (Exception ex)
                            {
                                _logger.LogWarning(
                                    ex,
                                    "Failed to promote staged job {JobId} on worker {Worker} ({Url}).",
                                    job.Id,
                                    residentNode.Name,
                                    residentUrl);
                                job.Error = ex.Message;
                                _store.Upsert(job);
                            }

                            continue;
                        }
                    }

                    // 1. Honor explicit per-job worker assignment (created by manual pinning or Split Queue),
                    //    strictly enforcing that Real-Time Only hosts (AllowBatch == false) NEVER accept batch jobs.
                    if (!string.IsNullOrWhiteSpace(job.PreferredWorkerUrl))
                    {
                        WorkerNodeConfig? pinnedNode = _poolRouter.FindNodeByUrl(job.PreferredWorkerUrl);
                        if (pinnedNode is null || !pinnedNode.CanHandleBatchJob(job.TargetHeight))
                        {
                            // Host was removed, disabled, locked to Real-Time Only, or capped below job height:
                            // clear invalid pin so another compatible batch host can take the job instead.
                            job.PreferredWorkerUrl = null;
                            job.PreferredWorkerName = null;
                            _store.Upsert(job);
                        }
                        else
                        {
                            string pinnedUrl = pinnedNode.GetEffectiveUrl();
                            bool pinnedOnline =
                                snapshot.OnlineWorkerUrls.Count == 0 ||
                                snapshot.OnlineWorkerUrls.Contains(pinnedUrl);
                            int pinnedActive = gpuActiveByNode.GetValueOrDefault(pinnedUrl, 0);
                            int pinnedCap = Math.Max(1, pinnedNode.MaxConcurrentJobs);

                            if (!pinnedOnline || pinnedActive >= pinnedCap)
                            {
                                // Leave this job queued for its assigned host; Phase B may pre-stage it.
                                continue;
                            }

                            try
                            {
                                await EnsureCacheOnTargetWorkerBeforeDispatchAsync(job, pinnedNode, cancellationToken).ConfigureAwait(false);
                                WorkerCreateJobRequest createReq = BuildCreateJobRequest(job, config, pinnedNode);
                                WorkerJobManifest submitted = await _worker
                                    .SubmitBatchJobAsync(createReq, pinnedNode, cancellationToken)
                                    .ConfigureAwait(false);

                                ApplyWorkerManifest(job, submitted);
                                job.WorkerName = submitted.WorkerName ?? pinnedNode.Name;
                                job.WorkerUrl = submitted.WorkerUrl ?? pinnedUrl;
                                if (job.State == UpscaleJobState.Queued)
                                {
                                    job.State = UpscaleJobState.Processing;
                                }

                                _store.Upsert(job);
                                gpuActiveByNode[pinnedUrl] = pinnedActive + 1;
                            }
                            catch (Exception ex)
                            {
                                _logger.LogWarning(
                                    ex,
                                    "Failed to dispatch pinned upscale job {JobId} to worker {Worker} ({Url}).",
                                    job.Id,
                                    pinnedNode.Name,
                                    pinnedUrl);
                                job.Error = ex.Message;
                                _store.Upsert(job);
                            }

                            continue;
                        }
                    }

                    var failedNodes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    bool dispatched = false;
                    Exception? lastError = null;

                    while (true)
                    {
                        WorkerNodeConfig? targetNode = await _poolRouter
                            .SelectBatchWorkerAsync(
                                gpuActiveByNode,
                                failedNodes,
                                distributionMode,
                                cancellationToken,
                                requiredTargetHeight: job.TargetHeight)
                            .ConfigureAwait(false);
                        if (targetNode is null)
                        {
                            break;
                        }

                        string nodeUrl = targetNode.GetEffectiveUrl();
                        try
                        {
                            await EnsureCacheOnTargetWorkerBeforeDispatchAsync(job, targetNode, cancellationToken).ConfigureAwait(false);
                            WorkerCreateJobRequest createReq = BuildCreateJobRequest(job, config, targetNode);
                            WorkerJobManifest submitted = await _worker
                                .SubmitBatchJobAsync(createReq, targetNode, cancellationToken)
                                .ConfigureAwait(false);

                            ApplyWorkerManifest(job, submitted);
                            job.WorkerName = submitted.WorkerName ?? targetNode.Name;
                            job.WorkerUrl = submitted.WorkerUrl ?? nodeUrl;
                            if (job.State == UpscaleJobState.Queued)
                            {
                                job.State = UpscaleJobState.Processing;
                            }

                            _store.Upsert(job);
                            gpuActiveByNode[nodeUrl] = gpuActiveByNode.GetValueOrDefault(nodeUrl, 0) + 1;
                            dispatched = true;
                            break;
                        }
                        catch (Exception ex)
                        {
                            lastError = ex;
                            failedNodes.Add(nodeUrl);
                            _logger.LogWarning(
                                ex,
                                "Failed to dispatch upscale job {JobId} to worker {Worker} ({Url}); trying next available host.",
                                job.Id,
                                targetNode.Name,
                                nodeUrl);
                        }
                    }

                    if (!dispatched && lastError is not null)
                    {
                        job.Error = lastError.Message;
                        _store.Upsert(job);
                    }
                }

                // Phase B: Prefetch / pre-stage up to 1x batch size extra jobs per worker (2x batch size total)
                if (config.PrefetchNextBatchJobs)
                {
                    foreach (UpscaleJob job in localJobs
                        .Where(j => j.State == UpscaleJobState.Queued)
                        .Where(j => withinScheduleWindow || j.BypassScheduleWindow)
                        .OrderBy(j => j.CreatedAtUtc))
                    {
                        if (!string.IsNullOrWhiteSpace(job.PreferredWorkerUrl))
                        {
                            WorkerNodeConfig? pinnedNode = _poolRouter.FindNodeByUrl(job.PreferredWorkerUrl);
                            if (pinnedNode is null || !pinnedNode.CanHandleBatchJob(job.TargetHeight))
                            {
                                continue;
                            }

                            string pinnedUrl = pinnedNode.GetEffectiveUrl();
                            bool pinnedOnline =
                                snapshot.OnlineWorkerUrls.Count == 0 ||
                                snapshot.OnlineWorkerUrls.Contains(pinnedUrl);
                            int batchSize = Math.Max(1, pinnedNode.MaxConcurrentJobs);
                            int stagedHere = stagedByNode.GetValueOrDefault(pinnedUrl, 0);
                            int gpuHere = gpuActiveByNode.GetValueOrDefault(pinnedUrl, 0);

                            if (!pinnedOnline || gpuHere <= 0 || stagedHere >= batchSize)
                            {
                                continue;
                            }

                            if (await TryStageJobOnNodeAsync(job, config, pinnedNode, cancellationToken).ConfigureAwait(false))
                            {
                                stagedByNode[pinnedUrl] = stagedHere + 1;
                            }

                            continue;
                        }

                        var stageFailedNodes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                        while (true)
                        {
                            WorkerNodeConfig? stageNode = await _poolRouter
                                .SelectBatchWorkerAsync(
                                    stagedByNode,
                                    stageFailedNodes,
                                    distributionMode,
                                    cancellationToken,
                                    requiredTargetHeight: job.TargetHeight)
                                .ConfigureAwait(false);
                            if (stageNode is null)
                            {
                                break;
                            }

                            string nodeUrl = stageNode.GetEffectiveUrl();
                            if (gpuActiveByNode.GetValueOrDefault(nodeUrl, 0) <= 0)
                            {
                                stageFailedNodes.Add(nodeUrl);
                                continue;
                            }

                            if (await TryStageJobOnNodeAsync(job, config, stageNode, cancellationToken).ConfigureAwait(false))
                            {
                                stagedByNode[nodeUrl] = stagedByNode.GetValueOrDefault(nodeUrl, 0) + 1;
                                break;
                            }

                            stageFailedNodes.Add(nodeUrl);
                        }
                    }
                }
            }
            else
            {
                int maxConcurrent = Math.Max(1, config.MaxConcurrentJobs);
                int gpuActive = localJobs.Count(j => j.ConsumesGpuSlot);
                int stagedCount = localJobs.Count(j => j.IsPrefetchingOrStaged);

                // Phase A: Fill GPU upscaling slots (prioritizing already-staged jobs)
                foreach (UpscaleJob job in dispatchCandidates)
                {
                    if (gpuActive >= maxConcurrent)
                    {
                        break;
                    }

                    bool wasPreStaged = job.IsPrefetchingOrStaged;
                    try
                    {
                        WorkerCreateJobRequest createReq = BuildCreateJobRequest(job, config);
                        WorkerJobManifest submitted = await _worker
                            .SubmitBatchJobAsync(createReq, cancellationToken)
                            .ConfigureAwait(false);

                        ApplyWorkerManifest(job, submitted);
                        if (job.State is UpscaleJobState.Queued or UpscaleJobState.Staged)
                        {
                            job.State = UpscaleJobState.Processing;
                        }

                        _store.Upsert(job);
                        if (wasPreStaged)
                        {
                            stagedCount = Math.Max(0, stagedCount - 1);
                        }

                        gpuActive++;
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "Failed to dispatch upscale job {JobId} to worker.", job.Id);
                        job.Error = ex.Message;
                        _store.Upsert(job);
                    }
                }

                // Phase B: Prefetch / pre-stage up to maxConcurrent extra jobs (2x batch size total)
                if (config.PrefetchNextBatchJobs && gpuActive > 0 && stagedCount < maxConcurrent)
                {
                    foreach (UpscaleJob job in localJobs
                        .Where(j => j.State == UpscaleJobState.Queued)
                        .Where(j => withinScheduleWindow || j.BypassScheduleWindow)
                        .OrderBy(j => j.CreatedAtUtc))
                    {
                        if (stagedCount >= maxConcurrent)
                        {
                            break;
                        }

                        if (await TryStageJobOnNodeAsync(job, config, targetNode: null, cancellationToken).ConfigureAwait(false))
                        {
                            stagedCount++;
                        }
                    }
                }
            }
        }
        finally
        {
            _reconcileLock.Release();
        }
    }

    private async Task<bool> TryStageJobOnNodeAsync(
        UpscaleJob job,
        PluginConfiguration config,
        WorkerNodeConfig? targetNode,
        CancellationToken cancellationToken)
    {
        try
        {
            if (targetNode is not null)
            {
                await EnsureCacheOnTargetWorkerBeforeDispatchAsync(job, targetNode, cancellationToken).ConfigureAwait(false);
            }

            WorkerCreateJobRequest stageReq = BuildCreateJobRequest(
                job,
                config,
                targetNode,
                autoStart: false,
                stageOnly: true);

            WorkerJobManifest submitted = targetNode is not null
                ? await _worker.SubmitBatchJobAsync(stageReq, targetNode, cancellationToken).ConfigureAwait(false)
                : await _worker.SubmitBatchJobAsync(stageReq, cancellationToken).ConfigureAwait(false);

            ApplyWorkerManifest(job, submitted);
            if (targetNode is not null)
            {
                job.WorkerName = submitted.WorkerName ?? targetNode.Name;
                job.WorkerUrl = submitted.WorkerUrl ?? targetNode.GetEffectiveUrl();
            }

            if (job.State == UpscaleJobState.Queued)
            {
                job.State = UpscaleJobState.Staging;
            }

            _store.Upsert(job);
            return true;
        }
        catch (Exception ex)
        {
            _logger.LogDebug(
                ex,
                "Background prefetch staging skipped for job {JobId} on worker {Worker}.",
                job.Id,
                targetNode?.Name ?? "Primary");
            return false;
        }
    }

    private async Task TryRefreshLibraryAsync(UpscaleJob job, CancellationToken cancellationToken)
    {
        try
        {
            await _refreshItemCallback(job.ItemId, cancellationToken).ConfigureAwait(false);
            job.LibraryRefreshed = true;
            _logger.LogInformation(
                "Refreshed Jellyfin library for item {ItemId} after completing job {JobId} ({Output})",
                job.ItemId,
                job.Id,
                job.OutputPath);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Library refresh failed for completed job {JobId}; will retry on next sync.", job.Id);
        }
    }

    private void PreserveWorkerAffinityForCachedProgress(UpscaleJob job)
    {
        if (!string.IsNullOrWhiteSpace(job.PreferredWorkerUrl) ||
            string.IsNullOrWhiteSpace(job.WorkerUrl) ||
            (job.CompletedChunks <= 0 && job.TotalChunks <= 0))
        {
            return;
        }

        WorkerNodeConfig? existingNode = _poolRouter?.FindNodeByUrl(job.WorkerUrl);
        if (existingNode is not null && existingNode.CanHandleBatchJob(job.TargetHeight))
        {
            job.PreferredWorkerUrl = existingNode.GetEffectiveUrl();
            job.PreferredWorkerName = existingNode.Name;
        }
    }

    private static WorkerCreateJobRequest BuildCreateJobRequest(
        UpscaleJob job,
        PluginConfiguration config,
        WorkerNodeConfig? targetNode = null,
        bool autoStart = true,
        bool stageOnly = false)
    {
        // Once a job has already started on a worker or accumulated cached chunks, NEVER mutate
        // its saved settings on re-dispatch — changing any field alters the worker's settings_hash
        // and would invalidate its on-disk chunk cache.
        bool allowInitialNodeDefaults =
            targetNode is not null &&
            job.CompletedChunks == 0 &&
            job.TotalChunks == 0 &&
            string.IsNullOrWhiteSpace(job.WorkerUrl);

        string precision = allowInitialNodeDefaults && !string.IsNullOrWhiteSpace(targetNode!.Precision)
            ? targetNode.Precision.Trim()
            : job.Precision;
        string codec = allowInitialNodeDefaults && !string.IsNullOrWhiteSpace(targetNode!.PreferredCodec)
            ? targetNode.PreferredCodec.Trim()
            : job.Codec;
        string preset = allowInitialNodeDefaults && !string.IsNullOrWhiteSpace(targetNode!.PreferredPreset)
            ? targetNode.PreferredPreset.Trim()
            : job.Preset;
        int chunkSeconds = allowInitialNodeDefaults && targetNode!.ChunkSeconds > 0
            ? Math.Clamp(targetNode.ChunkSeconds, 5, 600)
            : Math.Clamp(job.ChunkSeconds > 0 ? job.ChunkSeconds : config.ChunkSeconds, 5, 600);
        int gpuIndex = allowInitialNodeDefaults && targetNode!.GpuIndex >= 0
            ? targetNode.GpuIndex
            : job.GpuIndex;
        bool allowCpuFallback = allowInitialNodeDefaults && targetNode!.AllowCpuEncodeFallback.HasValue
            ? targetNode.AllowCpuEncodeFallback.Value
            : job.AllowCpuFallback;
        string trashFolderName = string.IsNullOrWhiteSpace(job.TrashFolderName)
            ? (string.IsNullOrWhiteSpace(config.TrashFolderName) ? ".aiupscale-trash" : config.TrashFolderName.Trim())
            : job.TrashFolderName.Trim();
        int trashRetentionDays = Math.Max(0, job.TrashRetentionDays);

        // Freeze any initial node defaults directly onto the persisted job record so every
        // future pause/resume/restart dispatches the exact same settings_hash.
        if (allowInitialNodeDefaults)
        {
            job.Precision = precision;
            job.Codec = codec;
            job.Preset = preset;
            job.ChunkSeconds = chunkSeconds;
            job.GpuIndex = gpuIndex;
            job.AllowCpuFallback = allowCpuFallback;
            job.TrashFolderName = trashFolderName;
            job.TrashRetentionDays = trashRetentionDays;
        }

        return new WorkerCreateJobRequest
        {
            JobId = job.Id,
            SourcePath = job.SourcePath,
            OutputPath = job.OutputPath,
            AutoStart = autoStart,
            StageOnly = stageOnly,
            Settings = new WorkerJobSettings
            {
                ModelId = job.ModelId,
                Backend = job.Backend,
                Precision = precision,
                TargetHeight = job.TargetHeight,
                TargetWidth = job.TargetWidth,
                Codec = codec,
                Cq = job.Cq,
                Preset = preset,
                ChunkSeconds = chunkSeconds,
                AllowCpuFallback = allowCpuFallback,
                GpuIndex = gpuIndex,
                Deinterlace = string.IsNullOrWhiteSpace(job.Deinterlace) ? "auto" : job.Deinterlace,
                BitDepth = string.IsNullOrWhiteSpace(job.BitDepth) ? "auto" : job.BitDepth,
                ReplaceOriginal = job.ReplaceOriginal,
                TrashFolderName = trashFolderName,
                TrashRetentionDays = trashRetentionDays
            }
        };
    }

    private static void ApplyWorkerManifest(UpscaleJob job, WorkerJobManifest remote)
    {
        job.State = UpscaleJob.ParseWorkerState(remote.State);
        if (remote.Chunks.Count > 0 || remote.ProgressPercent > 0 || job.State == UpscaleJobState.Completed)
        {
            job.ProgressPercent = remote.ProgressPercent;
        }

        job.AvgFps = remote.AvgFps;
        job.EtaSeconds = remote.EtaSeconds;
        ApplyRuntimeMetadata(
            job,
            remote.ActiveBackend,
            remote.ActiveDevice,
            remote.ActivePrecision,
            remote.ActiveEncoder,
            remote.BackendWarning,
            remote.Error);
        if (!string.IsNullOrWhiteSpace(remote.WorkerName))
        {
            job.WorkerName = remote.WorkerName;
        }

        if (!string.IsNullOrWhiteSpace(remote.WorkerUrl))
        {
            job.WorkerUrl = remote.WorkerUrl;
        }

        if (remote.Chunks.Count > 0)
        {
            job.TotalChunks = remote.Chunks.Count;
            job.CompletedChunks = remote.Chunks.Count(c =>
                string.Equals(c.Status, "done", StringComparison.OrdinalIgnoreCase));
        }

        if (job.State == UpscaleJobState.Completed)
        {
            job.ProgressPercent = 100.0;
            job.EtaSeconds = 0.0;
            if (!job.CompletedAtUtc.HasValue)
            {
                job.CompletedAtUtc = DateTime.UtcNow;
            }
        }
    }

    private static void ApplyRuntimeMetadata(
        UpscaleJob job,
        string? activeBackend,
        string? activeDevice,
        string? activePrecision,
        string? activeEncoder,
        string? backendWarning,
        string? error)
    {
        if (!string.IsNullOrWhiteSpace(activeBackend))
        {
            job.ActiveBackend = activeBackend;
        }

        if (!string.IsNullOrWhiteSpace(activeDevice))
        {
            job.ActiveDevice = activeDevice;
        }

        if (!string.IsNullOrWhiteSpace(activePrecision))
        {
            job.ActivePrecision = activePrecision;
        }

        if (!string.IsNullOrWhiteSpace(activeEncoder))
        {
            job.ActiveEncoder = activeEncoder;
        }

        if (backendWarning is not null)
        {
            job.BackendWarning = backendWarning;
        }

        job.Error = error;
    }

    private static string ResolveModelId(string? requestedModelId, PluginConfiguration config)
    {
        if (!string.IsNullOrWhiteSpace(requestedModelId) &&
            !string.Equals(requestedModelId, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return requestedModelId.Trim();
        }

        if (!string.IsNullOrWhiteSpace(config.LiveActionModelId) &&
            !string.Equals(config.LiveActionModelId, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return config.LiveActionModelId.Trim();
        }

        return "lanczos_2x";
    }
}
