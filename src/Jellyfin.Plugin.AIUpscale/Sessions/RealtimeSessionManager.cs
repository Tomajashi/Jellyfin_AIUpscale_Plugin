using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Model.Entities;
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

    public string? Codec { get; set; }

    public string? Precision { get; set; }

    public string? Deinterlace { get; set; }

    public string? DedupMode { get; set; }

    public string? AudioPolicy { get; set; }

    public string? MediaSourceId { get; set; }

    public int? AudioStreamIndex { get; set; }

    public int? AudioStreamOrdinal { get; set; }

    public int? SubtitleStreamIndex { get; set; }

    public int? BurnSubtitleOrdinal { get; set; }

    public int? BurnedSubtitleStreamIndex { get; set; }

    public long RunTimeTicks { get; set; }

    public long ClientStartTimeTicks { get; set; }

    public bool UsesInPlacePlayer { get; set; }
}

/// <summary>
/// User-selected real-time upscaling options staged right before switching playback on Web or JMP.
/// </summary>
public sealed class PendingRealtimePlaybackOptions
{
    public Guid UserId { get; init; }

    public Guid ItemId { get; init; }

    public long PositionTicks { get; init; }

    public int? TargetWidth { get; init; }

    public int? TargetHeight { get; init; }

    public string? ModelId { get; init; }

    public string? Codec { get; init; }

    public string? Precision { get; init; }

    public string? PublicBaseUrl { get; init; }

    public DateTime ExpiresAtUtc { get; init; } = DateTime.UtcNow.AddMinutes(2);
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

    public string Codec { get; init; } = "h264_nvenc";

    public string Precision { get; init; } = "auto";

    public string Deinterlace { get; init; } = "auto";

    public string DedupMode { get; init; } = "auto";

    public string AudioPolicy { get; init; } = "copy";

    [JsonIgnore]
    public string SourcePath { get; init; } = string.Empty;

    public string? WorkerName { get; init; }

    public string? WorkerUrl { get; init; }

    public string? MediaSourceId { get; init; }

    public int? AudioStreamIndex { get; set; }

    public int? SubtitleStreamIndex { get; set; }

    public int? BurnedSubtitleStreamIndex { get; init; }

    public int OutputWidth { get; init; }

    public int OutputHeight { get; init; }

    public double StartSeconds { get; set; }

    public long RunTimeTicks { get; init; }

    /// <summary>
    /// Gets or sets the client-side <c>StartTimeTicks</c> offset passed during a mid-stream
    /// track switch (<c>PlaybackInfo</c>), so external subtitles and progress reporting stay aligned
    /// with the client's own <c>transcodingOffset</c> / <c>sub-delay</c> without double-shifting.
    /// </summary>
    public long ClientStartTimeTicks { get; set; }

    /// <summary>
    /// Gets or sets a value indicating whether the client swapped the HLS stream directly
    /// into its active HTML5 video element without issuing a Jellyfin <c>PlayNow</c> restart.
    /// </summary>
    public bool UsesInPlacePlayer { get; set; }

    /// <summary>
    /// Gets the session start offset converted to Jellyfin ticks (100ns units).
    /// </summary>
    [JsonIgnore]
    public long StartPositionTicks => (long)Math.Round(Math.Max(0.0, StartSeconds) * TimeSpan.TicksPerSecond);

    /// <summary>
    /// Gets the server-only portion of <see cref="StartPositionTicks"/> not already accounted for
    /// by <see cref="ClientStartTimeTicks"/> on the player.
    /// </summary>
    [JsonIgnore]
    public long ServerOnlyOffsetTicks => Math.Max(0L, StartPositionTicks - Math.Max(0L, ClientStartTimeTicks));

    /// <summary>
    /// Latest relative playback timestamp reported by a session-switched player (since <see cref="StartSeconds"/>).
    /// </summary>
    [JsonIgnore]
    public long LastReportedRelativeTicks { get; set; }

    /// <summary>
    /// Latest resolved absolute movie timestamp (on the original item's timeline).
    /// </summary>
    public long LastReportedAbsoluteTicks { get; set; }

    /// <summary>
    /// Last UTC time watch-progress persistence was synced to Jellyfin user data.
    /// </summary>
    [JsonIgnore]
    public DateTime LastUserDataSyncUtc { get; set; } = DateTime.MinValue;

    /// <summary>
    /// Resolves a client-reported playback timestamp onto the original item's absolute movie timeline,
    /// avoiding double-counting <see cref="StartSeconds"/> when the player is already timeline-aligned.
    /// </summary>
    public long ComputeAbsolutePositionTicks(long reportedTicks, bool positionIsAbsolute = false)
    {
        long startTicks = StartPositionTicks;
        long clampedReported = Math.Max(0L, reportedTicks);
        long resolved = (UsesInPlacePlayer || positionIsAbsolute)
            ? (clampedReported > 0 ? clampedReported : startTicks)
            : ServerOnlyOffsetTicks + clampedReported;

        if (RunTimeTicks > 0 && resolved > RunTimeTicks)
        {
            resolved = RunTimeTicks;
        }

        return resolved;
    }

    /// <summary>
    /// Resolves the exact absolute movie timestamp for a mid-stream <c>PlaybackInfo</c> track switch
    /// using the client's <c>StartTimeTicks</c> when provided, falling back to the last reported ticks.
    /// </summary>
    public long ResolveTrackSwitchPositionTicks(long? requestedStartTimeTicks)
    {
        if (requestedStartTimeTicks is > 0)
        {
            long reqTicks = requestedStartTimeTicks.Value;
            long relativeCandidate = ComputeAbsolutePositionTicks(reqTicks, positionIsAbsolute: false);
            if (ServerOnlyOffsetTicks > 0 && LastReportedAbsoluteTicks > 0)
            {
                long distAbsolute = Math.Abs(reqTicks - LastReportedAbsoluteTicks);
                long distRelative = Math.Abs(relativeCandidate - LastReportedAbsoluteTicks);
                if (distAbsolute < distRelative)
                {
                    return RunTimeTicks > 0 ? Math.Min(reqTicks, RunTimeTicks) : reqTicks;
                }
            }

            return relativeCandidate;
        }

        return LastReportedAbsoluteTicks > 0 ? LastReportedAbsoluteTicks : StartPositionTicks;
    }

    [JsonIgnore]
    public string StreamToken { get; init; } = string.Empty;

    [JsonIgnore]
    public string PlaylistUrl => string.IsNullOrEmpty(StreamToken)
        ? $"/AIUpscale/Stream/{SessionId}/index.m3u8"
        : $"/AIUpscale/Stream/{SessionId}/index.m3u8?st={Uri.EscapeDataString(StreamToken)}";

    /// <summary>
    /// Returns <see cref="PlaylistUrl"/> annotated with <c>StartTimeTicks</c> when the client
    /// initiated a mid-stream track switch so Jellyfin players treat the stream as already seeked.
    /// </summary>
    public string GetTranscodingUrl()
    {
        string baseUrl = PlaylistUrl;
        if (ClientStartTimeTicks <= 0)
        {
            return baseUrl;
        }

        string sep = baseUrl.Contains('?', StringComparison.Ordinal) ? "&" : "?";
        return $"{baseUrl}{sep}StartTimeTicks={ClientStartTimeTicks}";
    }

    public DateTime StartedAtUtc { get; init; } = DateTime.UtcNow;

    public DateTime LastAccessUtc { get; set; } = DateTime.UtcNow;

    /// <summary>
    /// Transitional grace window during which a PlaybackStopped event from the old stream
    /// (triggered by SendPlayCommand switching into this AI stream) must not terminate this session.
    /// </summary>
    public DateTime SwitchGraceUntilUtc { get; set; } = DateTime.UtcNow.AddSeconds(15);
}

/// <summary>
/// Manages active real-time AI upscaling sessions, enforcing session limits,
/// selecting real-time-capable models, managing pending client switch options for Web &amp; JMP,
/// and proxying authenticated HLS stream assets from the Docker worker.
/// </summary>
public sealed class RealtimeSessionManager
{
    private static readonly Regex ExtXMapUriRegex = new(
        @"URI=""([^""]+)""",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly IWorkerClient _worker;
    private readonly ContentClassifier _classifier;
    private readonly ModelRecommender _recommender;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<RealtimeSessionManager> _logger;
    private readonly ConcurrentDictionary<string, RealtimeSessionRecord> _sessions = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<Guid, PendingRealtimePlaybackOptions> _pendingOptions = new();
    private readonly ConcurrentDictionary<(Guid UserId, Guid ItemId), string> _originalMediaSources = new();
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

    public RealtimeSessionRecord? GetActiveSessionForItem(Guid itemId, Guid userId)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return null;
        }

        return _sessions.Values
            .Where(s => s.ItemId == itemId && s.UserId == userId)
            .OrderByDescending(s => s.StartedAtUtc)
            .FirstOrDefault();
    }

    public void SetPendingPlaybackOptions(PendingRealtimePlaybackOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _pendingOptions[options.ItemId] = options;
    }

    public PendingRealtimePlaybackOptions? PeekPendingPlaybackOptions(Guid itemId)
    {
        if (_pendingOptions.TryGetValue(itemId, out PendingRealtimePlaybackOptions? opts))
        {
            if (opts.ExpiresAtUtc > DateTime.UtcNow)
            {
                return opts;
            }

            _pendingOptions.TryRemove(itemId, out _);
        }

        return null;
    }

    public PendingRealtimePlaybackOptions? ConsumePendingPlaybackOptions(Guid itemId)
    {
        if (_pendingOptions.TryRemove(itemId, out PendingRealtimePlaybackOptions? opts) &&
            opts.ExpiresAtUtc > DateTime.UtcNow)
        {
            return opts;
        }

        return null;
    }

    public void RememberOriginalMediaSource(Guid userId, Guid itemId, string? mediaSourceId)
    {
        if (string.IsNullOrWhiteSpace(mediaSourceId) ||
            mediaSourceId.StartsWith(MediaSources.UpscaleMediaSourceProvider.MediaSourceIdPrefix, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        _originalMediaSources[(userId, itemId)] = mediaSourceId;
    }

    public string? GetOriginalMediaSource(Guid userId, Guid itemId)
        => _originalMediaSources.TryGetValue((userId, itemId), out string? id) ? id : null;

    /// <summary>
    /// Validates a per-session opaque stream token in constant time so native players (such as mpv in JMP)
    /// can fetch HLS playlists and fMP4 segments through Jellyfin without exposing long-lived API keys.
    /// </summary>
    public bool ValidateStreamToken(string sessionId, string? providedToken)
    {
        if (string.IsNullOrWhiteSpace(sessionId) || string.IsNullOrWhiteSpace(providedToken))
        {
            return false;
        }

        if (!_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? record) ||
            string.IsNullOrEmpty(record.StreamToken))
        {
            return false;
        }

        byte[] expected = Encoding.UTF8.GetBytes(record.StreamToken);
        byte[] actual = Encoding.UTF8.GetBytes(providedToken);
        return expected.Length == actual.Length &&
            CryptographicOperations.FixedTimeEquals(expected, actual);
    }

    /// <summary>
    /// Appends <c>?st={streamToken}</c> to <c>#EXT-X-MAP</c> init URIs and segment lines in an HLS playlist
    /// so external/native players (e.g. JMP mpv) authenticate every segment request cleanly.
    /// </summary>
    public static string RewriteHlsPlaylistWithToken(string playlistContent, string streamToken)
    {
        if (string.IsNullOrEmpty(playlistContent) || string.IsNullOrEmpty(streamToken))
        {
            return playlistContent;
        }

        string querySuffix = $"st={Uri.EscapeDataString(streamToken)}";
        string[] lines = playlistContent.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');

        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i];
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            if (line.StartsWith("#EXT-X-MAP:", StringComparison.OrdinalIgnoreCase))
            {
                lines[i] = ExtXMapUriRegex.Replace(line, m =>
                {
                    string uri = m.Groups[1].Value;
                    if (uri.Contains("st=", StringComparison.OrdinalIgnoreCase))
                    {
                        return m.Value;
                    }

                    string sep = uri.Contains('?', StringComparison.Ordinal) ? "&" : "?";
                    return $"URI=\"{uri}{sep}{querySuffix}\"";
                });
            }
            else if (!line.StartsWith('#'))
            {
                if (!line.Contains("st=", StringComparison.OrdinalIgnoreCase))
                {
                    string sep = line.Contains('?', StringComparison.Ordinal) ? "&" : "?";
                    lines[i] = $"{line}{sep}{querySuffix}";
                }
            }
        }

        return string.Join('\n', lines);
    }

    /// <summary>
    /// Returns the external delivery format (<c>"ass"</c> or <c>"vtt"</c>) for text/styled subtitle codecs,
    /// or <c>null</c> for bitmap image subtitle codecs (PGS/VobSub/DVB) that require burn-in.
    /// </summary>
    public static string? ResolveSubtitleDeliveryFormat(string? codec)
    {
        if (string.IsNullOrWhiteSpace(codec))
        {
            return null;
        }

        string c = codec.Trim().ToLowerInvariant();
        if (c is "ass" or "ssa")
        {
            return "ass";
        }

        if (c is "subrip" or "srt" or "webvtt" or "vtt" or "mov_text" or "ttml" or "smi" or "sami"
            or "text" or "subviewer" or "microdvd" or "jacosub" or "mpl2" or "utf8" or "tx3g")
        {
            return "vtt";
        }

        return null;
    }

    /// <summary>
    /// Resolves embedded FFmpeg stream ordinals for the selected audio track and bitmap subtitle track,
    /// plus the full list of embedded bitmap subtitle indices (PGS / VobSub / DVB) on the item.
    /// </summary>
    public static (int? AudioOrdinal, int? BurnSubtitleOrdinal, int? BurnedSubtitleStreamIndex, List<int> BitmapSubtitleIndices) ResolveStreamMappings(
        IReadOnlyList<MediaStream> streams,
        int? audioStreamIndex,
        int? subtitleStreamIndex)
    {
        int? audioOrdinal = ResolveEmbeddedStreamOrdinal(streams, MediaStreamType.Audio, audioStreamIndex);
        int? burnSubOrdinal = null;
        int? burnedSubStreamIndex = null;
        var bitmapIndices = new List<int>();

        foreach (MediaStream sub in streams)
        {
            if (sub.Type != MediaStreamType.Subtitle || sub.IsExternal)
            {
                continue;
            }

            bool isBitmap = !sub.IsTextSubtitleStream &&
                ResolveSubtitleDeliveryFormat(sub.Codec) is null;
            if (isBitmap)
            {
                bitmapIndices.Add(sub.Index);
            }
        }

        if (subtitleStreamIndex.HasValue && subtitleStreamIndex.Value >= 0 &&
            bitmapIndices.Contains(subtitleStreamIndex.Value))
        {
            burnSubOrdinal = ResolveEmbeddedStreamOrdinal(streams, MediaStreamType.Subtitle, subtitleStreamIndex);
            if (burnSubOrdinal.HasValue)
            {
                burnedSubStreamIndex = subtitleStreamIndex.Value;
            }
        }

        return (audioOrdinal, burnSubOrdinal, burnedSubStreamIndex, bitmapIndices);
    }

    /// <summary>
    /// Maps a Jellyfin global stream index to its 0-based embedded ordinal within FFmpeg's stream type.
    /// </summary>
    public static int? ResolveEmbeddedStreamOrdinal(
        IReadOnlyList<MediaStream> streams,
        MediaStreamType streamType,
        int? jellyfinStreamIndex)
    {
        if (!jellyfinStreamIndex.HasValue || jellyfinStreamIndex.Value < 0)
        {
            return null;
        }

        int ordinal = 0;
        foreach (MediaStream s in streams)
        {
            if (s.Type != streamType || s.IsExternal)
            {
                continue;
            }

            if (s.Index == jellyfinStreamIndex.Value)
            {
                return ordinal;
            }

            ordinal++;
        }

        return null;
    }

    /// <summary>
    /// Selects a video codec compatible with the client's supported MSE codecs when in-place Web overlay
    /// playback is requested, preventing unnecessary session-switch fallbacks.
    /// </summary>
    public static string ResolvePreferredCodec(
        string? requestedCodec,
        string? configuredCodec,
        IReadOnlyList<string>? clientSupportedCodecs)
    {
        string candidate = !string.IsNullOrWhiteSpace(requestedCodec)
            ? requestedCodec.Trim()
            : (string.IsNullOrWhiteSpace(configuredCodec) ? "h264_nvenc" : configuredCodec.Trim());

        if (clientSupportedCodecs is null || clientSupportedCodecs.Count == 0)
        {
            return candidate;
        }

        if (clientSupportedCodecs.Any(c => string.Equals(c, candidate, StringComparison.OrdinalIgnoreCase)))
        {
            return candidate;
        }

        // Prefer H.264 NVENC first when falling back to a browser-MSE-supported codec for broadest reliability.
        string? h264 = clientSupportedCodecs.FirstOrDefault(c =>
            c.Contains("h264", StringComparison.OrdinalIgnoreCase) ||
            c.Contains("264", StringComparison.OrdinalIgnoreCase));
        if (!string.IsNullOrWhiteSpace(h264))
        {
            return h264.Trim();
        }

        string? firstValid = clientSupportedCodecs.FirstOrDefault(c => !string.IsNullOrWhiteSpace(c));
        return !string.IsNullOrWhiteSpace(firstValid) ? firstValid.Trim() : candidate;
    }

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

        if (userId == Guid.Empty)
        {
            throw new ArgumentException("A non-empty authenticated user ID is required to start a real-time session.", nameof(userId));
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
            ContentClassificationResult cls = _classifier.Classify(metadata);

            if (string.IsNullOrWhiteSpace(modelId) ||
                string.Equals(modelId, "auto", StringComparison.OrdinalIgnoreCase))
            {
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

            string resolvedCodec = !string.IsNullOrWhiteSpace(request.Codec)
                ? request.Codec.Trim()
                : (string.IsNullOrWhiteSpace(config.RealtimeCodec) ? "h264_nvenc" : config.RealtimeCodec);
            string resolvedPrecision = !string.IsNullOrWhiteSpace(request.Precision)
                ? request.Precision.Trim()
                : config.Precision;
            string resolvedDeinterlace = !string.IsNullOrWhiteSpace(request.Deinterlace)
                ? request.Deinterlace.Trim()
                : (string.IsNullOrWhiteSpace(config.DeinterlaceMode) ? "auto" : config.DeinterlaceMode.Trim());
            string resolvedDedupMode = ResolveRealtimeDedupMode(
                request.DedupMode,
                config.AnimationRealtimeFrameMode,
                cls.ContentClass == ContentClass.Animation);

            string resolvedAudioPolicy = !string.IsNullOrWhiteSpace(request.AudioPolicy)
                ? request.AudioPolicy.Trim().ToLowerInvariant()
                : "copy";
            if (resolvedAudioPolicy is not ("copy" or "aac" or "none"))
            {
                resolvedAudioPolicy = "copy";
            }

            var workerReq = new WorkerStartSessionRequest
            {
                SourcePath = sourcePath,
                ModelId = modelId,
                Backend = "auto",
                Precision = resolvedPrecision,
                TargetHeight = targetH,
                TargetWidth = targetW,
                StartSeconds = startSec,
                Codec = resolvedCodec,
                Cq = Math.Clamp(config.DefaultCq + 2, 14, 34),
                Preset = "p2",
                AudioPolicy = resolvedAudioPolicy,
                AudioStreamIndex = request.AudioStreamOrdinal,
                BurnSubtitleIndex = request.BurnSubtitleOrdinal,
                GpuIndex = gpuIndex,
                AllowCpuFallback = config.AllowCpuEncodeFallback,
                Deinterlace = resolvedDeinterlace,
                DedupMode = resolvedDedupMode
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
                Codec = resolvedCodec,
                Precision = resolvedPrecision,
                Deinterlace = resolvedDeinterlace,
                DedupMode = resolvedDedupMode,
                AudioPolicy = resolvedAudioPolicy,
                SourcePath = sourcePath,
                WorkerName = info.WorkerName,
                WorkerUrl = info.WorkerUrl,
                MediaSourceId = request.MediaSourceId,
                AudioStreamIndex = request.AudioStreamIndex,
                SubtitleStreamIndex = request.SubtitleStreamIndex,
                BurnedSubtitleStreamIndex = request.BurnedSubtitleStreamIndex,
                OutputWidth = info.OutputWidth,
                OutputHeight = info.OutputHeight,
                StartSeconds = info.StartSeconds,
                RunTimeTicks = Math.Max(0L, request.RunTimeTicks),
                ClientStartTimeTicks = Math.Max(0L, request.ClientStartTimeTicks),
                UsesInPlacePlayer = request.UsesInPlacePlayer,
                LastReportedAbsoluteTicks = (long)Math.Round(Math.Max(0.0, info.StartSeconds) * TimeSpan.TicksPerSecond),
                StreamToken = GenerateStreamToken(),
                SwitchGraceUntilUtc = request.UsesInPlacePlayer
                    ? DateTime.UtcNow
                    : DateTime.UtcNow.AddSeconds(15)
            };

            _sessions[record.SessionId] = record;
            _logger.LogInformation(
                "Started real-time AI upscale session {SessionId} for item {ItemId} ({W}x{H}, model={Model}, codec={Codec})",
                record.SessionId,
                itemId,
                record.OutputWidth,
                record.OutputHeight,
                record.ModelId,
                record.Codec);
            return record;
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<int> StopSessionsForItemAsync(
        Guid itemId,
        Guid userId,
        CancellationToken cancellationToken = default)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return 0;
        }

        List<string> matchingIds = _sessions.Values
            .Where(s => s.ItemId == itemId && s.UserId == userId)
            .Select(s => s.SessionId)
            .ToList();

        int stopped = 0;
        foreach (string sid in matchingIds)
        {
            if (await StopSessionAsync(sid, cancellationToken).ConfigureAwait(false))
            {
                stopped++;
            }
        }

        return stopped;
    }

    /// <summary>
    /// Stops active real-time sessions for an item when playback stops naturally,
    /// ignoring transitional stop events fired while switching streams during the grace window.
    /// </summary>
    public async Task<int> HandlePlaybackStoppedAsync(
        Guid itemId,
        Guid userId,
        CancellationToken cancellationToken = default)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return 0;
        }

        DateTime now = DateTime.UtcNow;
        List<string> expiredIds = _sessions.Values
            .Where(s =>
                s.ItemId == itemId &&
                s.UserId == userId &&
                now > s.SwitchGraceUntilUtc)
            .Select(s => s.SessionId)
            .ToList();

        int stopped = 0;
        foreach (string sid in expiredIds)
        {
            if (await StopSessionAsync(sid, cancellationToken).ConfigureAwait(false))
            {
                stopped++;
            }
        }

        return stopped;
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
        record.LastReportedRelativeTicks = 0;
        record.LastReportedAbsoluteTicks = record.StartPositionTicks;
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

    /// <summary>
    /// Seamlessly restarts a session-switched real-time stream (e.g. JMP / mpv) at its current absolute
    /// movie timestamp when the user changes audio language or bitmap subtitles via <c>PlaybackInfo</c>.
    /// </summary>
    public async Task<RealtimeSessionRecord> ReconfigureSessionTracksAsync(
        RealtimeSessionRecord existing,
        ContentMetadataSnapshot metadata,
        SourceVideoMetrics sourceMetrics,
        int? audioStreamIndex,
        int? audioStreamOrdinal,
        int? subtitleStreamIndex,
        int? burnSubtitleOrdinal,
        int? burnedSubtitleStreamIndex,
        long? overridePositionTicks = null,
        long? clientStartTimeTicks = null,
        string? overrideAudioPolicy = null,
        bool? overrideUsesInPlacePlayer = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(existing);
        if (string.IsNullOrWhiteSpace(existing.SourcePath))
        {
            throw new InvalidOperationException("Cannot reconfigure a real-time session without a source path.");
        }

        long resumeTicks = overridePositionTicks is > 0
            ? overridePositionTicks.Value
            : (existing.LastReportedAbsoluteTicks > 0
                ? existing.LastReportedAbsoluteTicks
                : existing.StartPositionTicks);

        await StopSessionAsync(existing.SessionId, cancellationToken).ConfigureAwait(false);

        return await StartSessionAsync(
            existing.ItemId,
            existing.SourcePath,
            existing.UserId,
            metadata,
            sourceMetrics,
            new StartRealtimeUpscaleRequest
            {
                ItemId = existing.ItemId,
                PositionTicks = resumeTicks,
                ClientStartTimeTicks = Math.Max(0L, clientStartTimeTicks ?? 0L),
                TargetWidth = existing.OutputWidth,
                TargetHeight = existing.OutputHeight,
                ModelId = existing.ModelId,
                Codec = existing.Codec,
                Precision = existing.Precision,
                Deinterlace = existing.Deinterlace,
                DedupMode = existing.DedupMode,
                AudioPolicy = overrideAudioPolicy ?? existing.AudioPolicy,
                MediaSourceId = existing.MediaSourceId,
                AudioStreamIndex = audioStreamIndex,
                AudioStreamOrdinal = audioStreamOrdinal,
                SubtitleStreamIndex = subtitleStreamIndex,
                BurnSubtitleOrdinal = burnSubtitleOrdinal,
                BurnedSubtitleStreamIndex = burnedSubtitleStreamIndex,
                RunTimeTicks = existing.RunTimeTicks,
                UsesInPlacePlayer = overrideUsesInPlacePlayer ?? existing.UsesInPlacePlayer
            },
            cancellationToken).ConfigureAwait(false);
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

        RealtimeSessionRecord? record = null;
        if (_sessions.TryGetValue(sessionId, out record))
        {
            record.LastAccessUtc = DateTime.UtcNow;
        }

        WorkerStreamAsset? asset = await _worker
            .GetRealtimeStreamAssetAsync(sessionId, filename, cancellationToken)
            .ConfigureAwait(false);

        if (asset is not null &&
            record is not null &&
            !string.IsNullOrEmpty(record.StreamToken) &&
            filename.EndsWith(".m3u8", StringComparison.OrdinalIgnoreCase))
        {
            string rawPlaylist = Encoding.UTF8.GetString(asset.Content);
            string rewritten = RewriteHlsPlaylistWithToken(rawPlaylist, record.StreamToken);
            return new WorkerStreamAsset
            {
                Content = Encoding.UTF8.GetBytes(rewritten),
                ContentType = asset.ContentType
            };
        }

        return asset;
    }

    /// <summary>
    /// Opens an HLS playlist (token-rewritten) or streams a media segment (<c>init.mp4</c>, <c>.m4s</c>)
    /// directly from the worker without buffering large video segments into byte arrays.
    /// </summary>
    public async Task<WorkerStreamResponse?> OpenStreamAssetAsync(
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

        RealtimeSessionRecord? record = null;
        if (_sessions.TryGetValue(sessionId, out record))
        {
            record.LastAccessUtc = DateTime.UtcNow;
        }

        if (filename.EndsWith(".m3u8", StringComparison.OrdinalIgnoreCase))
        {
            WorkerStreamAsset? playlistAsset = await GetStreamAssetAsync(sessionId, filename, cancellationToken)
                .ConfigureAwait(false);
            return playlistAsset is null
                ? null
                : new WorkerStreamResponse(
                    new MemoryStream(playlistAsset.Content, writable: false),
                    playlistAsset.ContentType,
                    playlistAsset.Content.Length);
        }

        return await _worker
            .OpenRealtimeStreamAssetAsync(sessionId, filename, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Resolves the worker <c>dedup_mode</c> from an explicit per-stream request or the configured
    /// animation frame-upscaling cadence (automatically applied only to animation content).
    /// </summary>
    public static string ResolveRealtimeDedupMode(
        string? requestedMode,
        string? configuredAnimationMode,
        bool isAnimation)
    {
        static string? Normalize(string? raw)
        {
            if (string.IsNullOrWhiteSpace(raw))
            {
                return null;
            }

            string normalized = raw.Trim().ToLowerInvariant();
            return normalized is "auto" or "anime" or "anime_aggressive" or "every_2nd" or "every_3rd" or "strict" or "off"
                ? normalized
                : null;
        }

        string? explicitReq = Normalize(requestedMode);
        if (!string.IsNullOrEmpty(explicitReq) && !string.Equals(explicitReq, "auto", StringComparison.Ordinal))
        {
            return explicitReq;
        }

        if (isAnimation)
        {
            string? animCfg = Normalize(configuredAnimationMode);
            if (!string.IsNullOrEmpty(animCfg))
            {
                return animCfg;
            }
        }

        return "auto";
    }

    private static string GenerateStreamToken()
    {
        byte[] bytes = RandomNumberGenerator.GetBytes(24);
        return Convert.ToBase64String(bytes)
            .TrimEnd('=')
            .Replace('+', '-')
            .Replace('/', '_');
    }
}
