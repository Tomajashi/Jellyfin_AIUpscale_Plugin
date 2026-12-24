using System.Collections.Concurrent;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Worker;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Sessions;

/// <summary>
/// Parameters for starting a real-time upscaling stream for a Jellyfin video item.
/// </summary>
public sealed class StartRealtimeUpscaleRequest
{
    public Guid ItemId { get; set; }

    public long PositionTicks { get; set; }

    public int? TargetWidth { get; set; }

    public int? TargetHeight { get; set; }

    public string? ModelId { get; set; }

    public string? AudioPolicy { get; set; }
}

/// <summary>
/// Active real-time upscaling session record returned to clients and tracked on the Jellyfin server.
/// </summary>
public sealed class RealtimeSessionRecord
{
    public string SessionId { get; init; } = string.Empty;

    public Guid ItemId { get; init; }

    public Guid UserId { get; init; }

    public string ModelId { get; init; } = string.Empty;

    public string ModelExplanation { get; init; } = string.Empty;

    public int OutputWidth { get; init; }

    public int OutputHeight { get; init; }

    public double StartSeconds { get; set; }

    public string PlaylistUrl => $"/AIUpscale/Stream/{SessionId}/index.m3u8";

    public DateTime StartedAtUtc { get; init; } = DateTime.UtcNow;

    public DateTime LastAccessUtc { get; set; } = DateTime.UtcNow;
}

/// <summary>
/// Manages active real-time AI upscaling sessions, enforcing session limits,
/// selecting real-time-capable models, and proxying HLS stream assets from the Docker worker.
/// </summary>
public sealed class RealtimeSessionManager
{
    private readonly IWorkerClient _worker;
    private readonly ContentClassifier _classifier;
    private readonly ModelRecommender _recommender;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<RealtimeSessionManager> _logger;
    private readonly ConcurrentDictionary<string, RealtimeSessionRecord> _sessions = new(StringComparer.Ordinal);
    private readonly SemaphoreSlim _gate = new(1, 1);

    public RealtimeSessionManager(
        IWorkerClient worker,
        ContentClassifier classifier,
        ModelRecommender recommender,
        ILogger<RealtimeSessionManager> logger)
        : this(
            worker,
            classifier,
            recommender,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger)
    {
    }

    internal RealtimeSessionManager(
        IWorkerClient worker,
        ContentClassifier classifier,
        ModelRecommender recommender,
        Func<PluginConfiguration> configProvider,
        ILogger<RealtimeSessionManager> logger)
    {
        _worker = worker;
        _classifier = classifier;
        _recommender = recommender;
        _configProvider = configProvider;
        _logger = logger;
    }

    public IReadOnlyList<RealtimeSessionRecord> GetActiveSessions() => [.. _sessions.Values];

    public RealtimeSessionRecord? GetSession(string sessionId)
        => _sessions.TryGetValue(sessionId, out RealtimeSessionRecord? rec) ? rec : null;

    /// <summary>
    /// Computes safe target bounds from client screen size without ever downscaling below source height.
    /// </summary>
    public static (int TargetWidth, int TargetHeight) ResolveTargetResolution(
        int sourceWidth,
        int sourceHeight,
        int? requestedWidth,
        int? requestedHeight,
        int fallbackTargetHeight)
    {
        int desiredH = requestedHeight is > 0 ? requestedHeight.Value : fallbackTargetHeight;
        desiredH = Math.Clamp(desiredH, 480, 4320);

        if (sourceHeight > 0 && desiredH < sourceHeight)
        {
            desiredH = sourceHeight;
        }

        int desiredW;
        if (requestedWidth is > 0)
        {
            desiredW = Math.Clamp(requestedWidth.Value, 640, 7680);
            if (sourceWidth > 0 && desiredW < sourceWidth)
            {
                desiredW = sourceWidth;
            }
        }
        else if (sourceWidth > 0 && sourceHeight > 0)
        {
            desiredW = (int)Math.Round((sourceWidth * (double)desiredH) / sourceHeight);
        }
        else
        {
            desiredW = (int)Math.Round(desiredH * (16.0 / 9.0));
        }

        // Round to even dimensions required by YUV420P encoders
        desiredW = Math.Max(2, (desiredW / 2) * 2);
        desiredH = Math.Max(2, (desiredH / 2) * 2);
        return (desiredW, desiredH);
    }

    public async Task<RealtimeSessionRecord> StartSessionAsync(
        Guid itemId,
        string sourcePath,
        Guid userId,
        ContentMetadataSnapshot metadata,
        SourceVideoMetrics sourceMetrics,
        StartRealtimeUpscaleRequest request,
        CancellationToken cancellationToken = default)
    {
        PluginConfiguration config = _configProvider();
        if (!config.RealtimeEnabled)
        {
            throw new InvalidOperationException("Real-time AI upscaling is disabled by the server administrator.");
        }

        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            int maxSessions = Math.Max(1, config.MaxRealtimeSessions);
            if (_sessions.Count >= maxSessions)
            {
                throw new InvalidOperationException(
                    $"Maximum concurrent real-time AI upscaling sessions ({maxSessions}) reached.");
            }

            string modelId = request.ModelId ?? string.Empty;
            string explanation = "User-selected model";

            if (string.IsNullOrWhiteSpace(modelId) ||
                string.Equals(modelId, "auto", StringComparison.OrdinalIgnoreCase))
            {
                ContentClassificationResult cls = _classifier.Classify(metadata);
                List<WorkerModelStatus> models = [];
                List<WorkerBenchmarkResult> benchmarks = [];
                try
                {
                    models = await _worker.GetModelsAsync(cancellationToken).ConfigureAwait(false);
                    benchmarks = await _worker.GetBenchmarksAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    _logger.LogDebug(ex, "Could not fetch model catalog/benchmarks; using built-in fallback.");
                }

                ModelRecommendationResult rec = _recommender.Recommend(
                    cls,
                    sourceMetrics,
                    UpscaleMode.Realtime,
                    models,
                    benchmarks,
                    config);
                modelId = rec.RecommendedModelId;
                explanation = rec.Explanation;
            }

            (int targetW, int targetH) = ResolveTargetResolution(
                sourceMetrics.Width,
                sourceMetrics.Height,
                request.TargetWidth,
                request.TargetHeight,
                config.DefaultTargetHeight);

            double startSec = Math.Max(0.0, request.PositionTicks / (double)TimeSpan.TicksPerSecond);
            int gpuIndex = config.RealtimeGpuIndex >= 0
                ? config.RealtimeGpuIndex
                : (config.GpuIndices.Length > 0 ? config.GpuIndices[0] : 0);

            var workerReq = new WorkerStartSessionRequest
            {
                SourcePath = sourcePath,
                ModelId = modelId,
                Backend = "auto",
                Precision = config.Precision,
                TargetHeight = targetH,
                TargetWidth = targetW,
                StartSeconds = startSec,
                Codec = string.IsNullOrWhiteSpace(config.RealtimeCodec) ? "h264_nvenc" : config.RealtimeCodec,
                Cq = Math.Clamp(config.DefaultCq + 2, 14, 34),
                Preset = "p2",
                AudioPolicy = string.IsNullOrWhiteSpace(request.AudioPolicy) ? "copy" : request.AudioPolicy,
                GpuIndex = gpuIndex,
                AllowCpuFallback = config.AllowCpuEncodeFallback
            };

            WorkerRealtimeSessionInfo info = await _worker
                .StartRealtimeSessionAsync(workerReq, cancellationToken)
                .ConfigureAwait(false);

            var record = new RealtimeSessionRecord
            {
                SessionId = info.SessionId,
                ItemId = itemId,
                UserId = userId,
                ModelId = info.ModelId,
                ModelExplanation = explanation,
                OutputWidth = info.OutputWidth,
                OutputHeight = info.OutputHeight,
                StartSeconds = info.StartSeconds
            };

            _sessions[record.SessionId] = record;
            _logger.LogInformation(
                "Started real-time AI upscale session {SessionId} for item {ItemId} ({W}x{H}, model={Model})",
                record.SessionId,
                itemId,
                record.OutputWidth,
                record.OutputHeight,
                record.ModelId);
            return record;
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<RealtimeSessionRecord?> SeekSessionAsync(
        string sessionId,
        double positionSeconds,
        CancellationToken cancellationToken = default)
    {
        if (!_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? record))
        {
            return null;
        }

        WorkerRealtimeSessionInfo? updated = await _worker
            .SeekRealtimeSessionAsync(sessionId, Math.Max(0.0, positionSeconds), cancellationToken)
            .ConfigureAwait(false);

        if (updated is null)
        {
            _sessions.TryRemove(sessionId, out _);
            return null;
        }

        record.StartSeconds = updated.StartSeconds;
        record.LastAccessUtc = DateTime.UtcNow;
        return record;
    }

    public async Task<bool> StopSessionAsync(string sessionId, CancellationToken cancellationToken = default)
    {
        bool existed = _sessions.TryRemove(sessionId, out _);
        try
        {
            bool workerStopped = await _worker
                .StopRealtimeSessionAsync(sessionId, cancellationToken)
                .ConfigureAwait(false);
            return existed || workerStopped;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Error stopping real-time session {SessionId} on worker.", sessionId);
            return existed;
        }
    }

    public async Task<WorkerStreamAsset?> GetStreamAssetAsync(
        string sessionId,
        string filename,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(filename) ||
            filename.Contains("..", StringComparison.Ordinal) ||
            filename.Contains('/') ||
            filename.Contains('\\'))
        {
            return null;
        }

        if (_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? record))
        {
            record.LastAccessUtc = DateTime.UtcNow;
        }

        return await _worker
            .GetRealtimeStreamAssetAsync(sessionId, filename, cancellationToken)
            .ConfigureAwait(false);
    }
}
