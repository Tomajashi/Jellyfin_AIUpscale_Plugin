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
/// How a real-time AI upscaling session is delivered to its client player.
/// </summary>
public enum RealtimeSessionMode
{
    /// <summary>
    /// Synchronized video-only MSE overlay on Jellyfin Web (original stream untouched).
    /// </summary>
    WebOverlay,

    /// <summary>
    /// Full-VOD HLS session delivered via <c>PlaybackInfo</c> rewrite (JMP / native players).
    /// </summary>
    SessionSwitch,

    /// <summary>
    /// Opened directly via Jellyfin's <c>IMediaSourceProvider</c> version selector.
    /// </summary>
    LiveStream
}

/// <summary>
/// Deterministic lifecycle states for a real-time AI upscaling session.
/// </summary>
public enum RealtimeSessionState
{
    Provisioning,
    AwaitingSwitchAttach,
    Active,
    Reconfiguring,
    StopConfirmPending,
    Stopped
}

/// <summary>
/// Per-(user, device, item) ownership key isolating devices from cross-hijacking each other.
/// </summary>
public readonly record struct PlaybackOwnerKey(Guid UserId, string DeviceId, Guid ItemId)
{
    public static PlaybackOwnerKey Create(Guid userId, string? deviceId, Guid itemId)
        => new(userId, (deviceId ?? string.Empty).Trim().ToLowerInvariant(), itemId);
}

/// <summary>
/// Per-owner serialization and generation fence preventing warmup/stop races.
/// </summary>
public sealed class OwnerSlot
{
    private long _generation;
    private CancellationTokenSource? _activeCts;

    public SemaphoreSlim Gate { get; } = new(1, 1);

    public long CurrentGeneration => Interlocked.Read(ref _generation);

    public CancellationTokenSource? ProvisioningCts => Volatile.Read(ref _activeCts);

    public long NextGeneration() => Interlocked.Increment(ref _generation);

    public void CancelProvisioning()
    {
        Interlocked.Increment(ref _generation);
        CancellationTokenSource? cts = Interlocked.Exchange(ref _activeCts, null);
        if (cts is not null)
        {
            try
            {
                cts.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
        }
    }

    public CancellationTokenSource BeginProvisioningCts(CancellationToken externalToken)
    {
        CancellationTokenSource? prev = Interlocked.Exchange(ref _activeCts, null);
        if (prev is not null)
        {
            try
            {
                prev.Cancel();
                prev.Dispose();
            }
            catch (ObjectDisposedException)
            {
            }
        }

        var linked = CancellationTokenSource.CreateLinkedTokenSource(externalToken);
        _activeCts = linked;
        return linked;
    }

    public void EndProvisioningCts(CancellationTokenSource cts)
    {
        Interlocked.CompareExchange(ref _activeCts, null, cts);
        cts.Dispose();
    }
}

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

    public string? PreferredWorker { get; set; }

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

    public string? DeviceId { get; set; }

    public string? JellyfinSessionId { get; set; }

    public string? ClientInstanceId { get; set; }

    public string? SupersededPlaySessionId { get; set; }

    public string? BoundPlaySessionId { get; set; }

    public RealtimeSessionMode? Mode { get; set; }

    public long Generation { get; set; }

    public int LookaheadSegments { get; set; } = 1;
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

    public string? PreferredWorker { get; init; }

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

    public string DeviceId { get; init; } = string.Empty;

    public string? JellyfinSessionId { get; set; }

    public string? ClientInstanceId { get; init; }

    public RealtimeSessionMode Mode { get; set; } = RealtimeSessionMode.SessionSwitch;

    public RealtimeSessionState State { get; set; } = RealtimeSessionState.Active;

    public long Generation { get; init; }

    public string? SupersededPlaySessionId { get; set; }

    public string? BoundPlaySessionId { get; set; }

    public bool UsesVodTimeline { get; init; }

    public double SegmentSeconds { get; init; } = 2.0;

    public int TotalSegments { get; init; }

    public bool IsPaused { get; set; }

    public DateTime LastHeartbeatUtc { get; set; } = DateTime.UtcNow;

    public DateTime? TrackSwitchPendingUntilUtc { get; set; }

    public DateTime? AttachDeadlineUtc { get; set; }

    [JsonIgnore]
    public long StopConfirmGeneration;

    [JsonIgnore]
    public CancellationTokenSource SessionCts { get; } = new();

    [JsonIgnore]
    public bool IsStopped => State == RealtimeSessionState.Stopped || SessionCts.IsCancellationRequested;

    public string ModelId { get; init; } = string.Empty;

    public string ModelExplanation { get; init; } = string.Empty;

    public string Codec { get; init; } = "h264_nvenc";

    public string Precision { get; init; } = "auto";

    public string Deinterlace { get; init; } = "auto";

    public string DedupMode { get; init; } = "auto";

    public string AudioPolicy { get; init; } = "copy";

    [JsonIgnore]
    public string SourcePath { get; init; } = string.Empty;

    private readonly string? _workerId;

    public string? WorkerName { get; init; }

    public string? WorkerUrl { get; init; }

    public string? WorkerId
    {
        get => !string.IsNullOrWhiteSpace(_workerId)
            ? _workerId
            : (string.IsNullOrWhiteSpace(WorkerUrl) ? null : WorkerNodeConfig.ComputeWorkerId(WorkerUrl));
        init => _workerId = value;
    }

    public double SourceFps { get; set; }

    public double ServiceFps { get; set; }

    public double AvgFps { get; set; }

    public int FramesProcessed { get; set; }

    public int FramesReused { get; set; }

    public string? ActiveBackend { get; set; }

    public string? WorkerState { get; set; }

    [JsonIgnore]
    public DateTime LastTelemetryUtc { get; set; } = DateTime.MinValue;

    /// <summary>
    /// Applies live service FPS and worker processing telemetry from a worker session or heartbeat snapshot.
    /// </summary>
    public void ApplyWorkerTelemetry(WorkerRealtimeSessionInfo? info)
    {
        if (info is null)
        {
            return;
        }

        if (info.Fps > 0)
        {
            SourceFps = Math.Round(info.Fps, 2);
        }

        if (info.AvgFps > 0)
        {
            AvgFps = Math.Round(info.AvgFps, 2);
        }

        double effectiveFps = info.LiveFps > 0 ? info.LiveFps : info.AvgFps;
        if (effectiveFps > 0)
        {
            ServiceFps = Math.Round(effectiveFps, 2);
        }

        if (info.FramesProcessed > 0)
        {
            FramesProcessed = info.FramesProcessed;
        }

        if (info.FramesReused > 0)
        {
            FramesReused = info.FramesReused;
        }

        if (!string.IsNullOrWhiteSpace(info.Backend))
        {
            ActiveBackend = info.Backend;
        }

        if (!string.IsNullOrWhiteSpace(info.State))
        {
            WorkerState = info.State;
        }

        LastTelemetryUtc = DateTime.UtcNow;
    }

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
    public long ServerOnlyOffsetTicks => UsesVodTimeline ? 0L : Math.Max(0L, StartPositionTicks - Math.Max(0L, ClientStartTimeTicks));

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
        long resolved = (UsesVodTimeline || UsesInPlacePlayer || positionIsAbsolute)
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

    [JsonIgnore]
    public string StopUrl => string.IsNullOrEmpty(StreamToken)
        ? $"/AIUpscale/Sessions/{SessionId}/Stop"
        : $"/AIUpscale/Sessions/{SessionId}/Stop?st={Uri.EscapeDataString(StreamToken)}";

    [JsonIgnore]
    public string HeartbeatUrl => string.IsNullOrEmpty(StreamToken)
        ? $"/AIUpscale/Sessions/{SessionId}/Heartbeat"
        : $"/AIUpscale/Sessions/{SessionId}/Heartbeat?st={Uri.EscapeDataString(StreamToken)}";

    /// <summary>
    /// Returns <see cref="PlaylistUrl"/> annotated with <c>StartTimeTicks</c> (non-VOD legacy mode)
    /// and correlation identifiers (<c>PlaySessionId</c>, <c>DeviceId</c>) when available.
    /// </summary>
    public string GetTranscodingUrl(string? playSessionId = null, string? deviceId = null)
    {
        string url = PlaylistUrl;
        void AppendParam(string key, string value)
        {
            if (string.IsNullOrWhiteSpace(value))
            {
                return;
            }

            string sep = url.Contains('?', StringComparison.Ordinal) ? "&" : "?";
            url = $"{url}{sep}{key}={Uri.EscapeDataString(value)}";
        }

        if (!UsesVodTimeline && ClientStartTimeTicks > 0)
        {
            AppendParam("StartTimeTicks", ClientStartTimeTicks.ToString());
        }

        if (!string.IsNullOrWhiteSpace(playSessionId))
        {
            AppendParam("PlaySessionId", playSessionId);
        }

        if (!string.IsNullOrWhiteSpace(deviceId))
        {
            AppendParam("DeviceId", deviceId);
        }

        return url;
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
    private readonly ConcurrentDictionary<PlaybackOwnerKey, OwnerSlot> _ownerSlots = new();
    private readonly ConcurrentDictionary<(Guid UserId, string DeviceId, Guid ItemId), string> _livePlaySessionIds = new();
    private readonly ConcurrentDictionary<Guid, PendingRealtimePlaybackOptions> _pendingOptions = new();
    private readonly ConcurrentDictionary<(Guid UserId, Guid ItemId), string> _originalMediaSources = new();
    private readonly ConcurrentDictionary<(Guid UserId, string DeviceId, Guid ItemId), string> _originalMediaSourcesByDevice = new();
    private readonly object _capacityLock = new();
    private int _reservedProvisioningSlots;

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

    private static string NormalizeDeviceId(string? deviceId)
        => (deviceId ?? string.Empty).Trim().ToLowerInvariant();

    public OwnerSlot GetOrCreateOwnerSlot(PlaybackOwnerKey key)
        => _ownerSlots.GetOrAdd(key, _ => new OwnerSlot());

    public bool IsGenerationCurrent(PlaybackOwnerKey key, long generation)
        => _ownerSlots.TryGetValue(key, out OwnerSlot? slot) && slot.CurrentGeneration == generation;

    public void CancelProvisioning(Guid userId, string? deviceId, Guid itemId)
    {
        if (userId == Guid.Empty || itemId == Guid.Empty)
        {
            return;
        }

        string normDev = NormalizeDeviceId(deviceId);
        foreach (KeyValuePair<PlaybackOwnerKey, OwnerSlot> kv in _ownerSlots)
        {
            if (kv.Key.UserId == userId && kv.Key.ItemId == itemId &&
                (string.IsNullOrEmpty(normDev) || string.Equals(kv.Key.DeviceId, normDev, StringComparison.Ordinal)))
            {
                kv.Value.CancelProvisioning();
            }
        }
    }

    public void RecordLivePlaySession(Guid userId, string? deviceId, Guid itemId, string? playSessionId)
    {
        if (userId == Guid.Empty || itemId == Guid.Empty || string.IsNullOrWhiteSpace(playSessionId))
        {
            return;
        }

        _livePlaySessionIds[(userId, NormalizeDeviceId(deviceId), itemId)] = playSessionId;
    }

    public string? GetLivePlaySessionId(Guid userId, string? deviceId, Guid itemId)
    {
        if (userId == Guid.Empty || itemId == Guid.Empty)
        {
            return null;
        }

        if (_livePlaySessionIds.TryGetValue((userId, NormalizeDeviceId(deviceId), itemId), out string? psid))
        {
            return psid;
        }

        return null;
    }

    public void ClearLivePlaySession(Guid userId, string? deviceId, Guid itemId)
    {
        if (userId == Guid.Empty || itemId == Guid.Empty)
        {
            return;
        }

        _livePlaySessionIds.TryRemove((userId, NormalizeDeviceId(deviceId), itemId), out _);
    }

    public IReadOnlyList<RealtimeSessionRecord> GetActiveSessions()
        => [.. _sessions.Values.Where(s => !s.IsStopped)];

    public RealtimeSessionRecord? GetSession(string sessionId)
        => _sessions.TryGetValue(sessionId, out RealtimeSessionRecord? rec) && !rec.IsStopped ? rec : null;

    public RealtimeSessionRecord? GetActiveSessionForItem(Guid itemId, Guid userId, string? deviceId = null)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return null;
        }

        string normDev = NormalizeDeviceId(deviceId);
        List<RealtimeSessionRecord> matches = _sessions.Values
            .Where(s => !s.IsStopped && s.ItemId == itemId && s.UserId == userId)
            .OrderByDescending(s => s.StartedAtUtc)
            .ToList();

        if (!string.IsNullOrEmpty(normDev))
        {
            RealtimeSessionRecord? exact = matches.FirstOrDefault(s =>
                string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal));
            if (exact is not null)
            {
                return exact;
            }

            return matches.FirstOrDefault(s => string.IsNullOrEmpty(NormalizeDeviceId(s.DeviceId)));
        }

        return matches.FirstOrDefault();
    }

    /// <summary>
    /// Returns an active session eligible for <c>PlaybackInfo</c> URL rewriting (strictly
    /// <see cref="RealtimeSessionMode.SessionSwitch"/> scoped to the calling device).
    /// </summary>
    public RealtimeSessionRecord? GetSessionForPlaybackInfo(Guid itemId, Guid userId, string? deviceId)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return null;
        }

        string normDev = NormalizeDeviceId(deviceId);
        return _sessions.Values
            .Where(s =>
                !s.IsStopped &&
                s.ItemId == itemId &&
                s.UserId == userId &&
                s.Mode == RealtimeSessionMode.SessionSwitch &&
                !s.UsesInPlacePlayer &&
                (string.IsNullOrEmpty(normDev) ||
                 string.IsNullOrEmpty(NormalizeDeviceId(s.DeviceId)) ||
                 string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal)))
            .OrderByDescending(s => s.StartedAtUtc)
            .FirstOrDefault();
    }

    /// <summary>
    /// Returns active <see cref="RealtimeSessionMode.WebOverlay"/> sessions belonging to a user+device.
    /// </summary>
    public IReadOnlyList<RealtimeSessionRecord> GetActiveWebOverlaySessions(Guid userId, string? deviceId)
    {
        string normDev = NormalizeDeviceId(deviceId);
        return _sessions.Values
            .Where(s =>
                !s.IsStopped &&
                s.UserId == userId &&
                s.Mode == RealtimeSessionMode.WebOverlay &&
                (string.IsNullOrEmpty(normDev) ||
                 string.IsNullOrEmpty(NormalizeDeviceId(s.DeviceId)) ||
                 string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal)))
            .ToList();
    }

    /// <summary>
    /// Marks same-item Web overlay sessions as anticipating a transient <c>changeStream()</c>
    /// stop/restart pair caused by an inbound <c>PlaybackInfo</c> request.
    /// </summary>
    public void MarkTrackSwitchPending(Guid userId, string? deviceId, Guid itemId, TimeSpan window)
    {
        DateTime until = DateTime.UtcNow.Add(window);
        string normDev = NormalizeDeviceId(deviceId);
        foreach (RealtimeSessionRecord rec in _sessions.Values)
        {
            if (!rec.IsStopped &&
                rec.UserId == userId &&
                rec.ItemId == itemId &&
                rec.Mode == RealtimeSessionMode.WebOverlay &&
                (string.IsNullOrEmpty(normDev) ||
                 string.IsNullOrEmpty(NormalizeDeviceId(rec.DeviceId)) ||
                 string.Equals(NormalizeDeviceId(rec.DeviceId), normDev, StringComparison.Ordinal)))
            {
                rec.TrackSwitchPendingUntilUtc = until;
            }
        }
    }

    /// <summary>
    /// Binds a newly minted Jellyfin <c>PlaySessionId</c> onto a session record and completes
    /// <see cref="RealtimeSessionState.AwaitingSwitchAttach"/> transitions.
    /// </summary>
    public void BindPlaySessionId(string sessionId, string? playSessionId)
    {
        if (string.IsNullOrWhiteSpace(sessionId) || string.IsNullOrWhiteSpace(playSessionId))
        {
            return;
        }

        if (_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? rec) && !rec.IsStopped)
        {
            rec.BoundPlaySessionId = playSessionId;
            if (rec.State == RealtimeSessionState.AwaitingSwitchAttach)
            {
                rec.State = RealtimeSessionState.Active;
                rec.AttachDeadlineUtc = null;
            }

            RecordLivePlaySession(rec.UserId, rec.DeviceId, rec.ItemId, playSessionId);
        }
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

    public void RememberOriginalMediaSource(Guid userId, Guid itemId, string? mediaSourceId, string? deviceId = null)
    {
        if (string.IsNullOrWhiteSpace(mediaSourceId) ||
            mediaSourceId.StartsWith(MediaSources.UpscaleMediaSourceProvider.MediaSourceIdPrefix, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        _originalMediaSources[(userId, itemId)] = mediaSourceId;
        string normDev = NormalizeDeviceId(deviceId);
        if (!string.IsNullOrEmpty(normDev))
        {
            _originalMediaSourcesByDevice[(userId, normDev, itemId)] = mediaSourceId;
        }
    }

    public string? GetOriginalMediaSource(Guid userId, Guid itemId, string? deviceId = null)
    {
        string normDev = NormalizeDeviceId(deviceId);
        if (!string.IsNullOrEmpty(normDev) &&
            _originalMediaSourcesByDevice.TryGetValue((userId, normDev, itemId), out string? devId))
        {
            return devId;
        }

        return _originalMediaSources.TryGetValue((userId, itemId), out string? id) ? id : null;
    }

    /// <summary>
    /// Resolves a non-null audio stream index (preferring the requested index, else the default
    /// or first embedded audio stream) so initial <c>PlaybackInfo</c> does not trigger a spurious
    /// audio-change worker restart when <c>PlayState.AudioStreamIndex</c> is null.
    /// </summary>
    public static int? ResolveDefaultAudioStreamIndex(
        IReadOnlyList<MediaStream> streams,
        int? requestedAudioIndex)
    {
        if (requestedAudioIndex is >= 0)
        {
            return requestedAudioIndex;
        }

        MediaStream? defaultAudio = streams.FirstOrDefault(s =>
            s.Type == MediaStreamType.Audio && !s.IsExternal && s.IsDefault);
        if (defaultAudio is not null)
        {
            return defaultAudio.Index;
        }

        MediaStream? firstAudio = streams.FirstOrDefault(s =>
            s.Type == MediaStreamType.Audio && !s.IsExternal);
        return firstAudio?.Index;
    }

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
    /// Maps an FFmpeg encoder codec name (e.g. <c>hevc_nvenc</c>) to Jellyfin's short codec tag (<c>h264</c>, <c>hevc</c>, <c>av1</c>).
    /// </summary>
    public static string ResolveVideoCodecShortName(string? encoderCodec)
    {
        if (string.IsNullOrWhiteSpace(encoderCodec))
        {
            return "h264";
        }

        if (encoderCodec.Contains("av1", StringComparison.OrdinalIgnoreCase))
        {
            return "av1";
        }

        return encoderCodec.Contains("hevc", StringComparison.OrdinalIgnoreCase) ? "hevc" : "h264";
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

        int maxSessions = Math.Max(1, config.MaxRealtimeSessions);
        lock (_capacityLock)
        {
            if (_sessions.Count + _reservedProvisioningSlots >= maxSessions)
            {
                throw new InvalidOperationException(
                    $"Maximum concurrent real-time AI upscaling sessions ({maxSessions}) reached.");
            }

            _reservedProvisioningSlots++;
        }

        try
        {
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
                    models = await _worker.GetModelsAsync(request.PreferredWorker, cancellationToken).ConfigureAwait(false);
                    benchmarks = await _worker.GetBenchmarksAsync(request.PreferredWorker, cancellationToken).ConfigureAwait(false);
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

            double? durationSec = request.RunTimeTicks > 0
                ? request.RunTimeTicks / (double)TimeSpan.TicksPerSecond
                : null;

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
                DedupMode = resolvedDedupMode,
                DurationSeconds = durationSec,
                LookaheadSegments = Math.Clamp(request.LookaheadSegments, 1, 5)
            };

            WorkerRealtimeSessionInfo info = string.IsNullOrWhiteSpace(request.PreferredWorker)
                ? await _worker.StartRealtimeSessionAsync(workerReq, cancellationToken).ConfigureAwait(false)
                : await _worker.StartRealtimeSessionAsync(workerReq, request.PreferredWorker, cancellationToken).ConfigureAwait(false);

            RealtimeSessionMode mode = request.Mode
                ?? (request.UsesInPlacePlayer ? RealtimeSessionMode.WebOverlay : RealtimeSessionMode.SessionSwitch);
            DateTime now = DateTime.UtcNow;

            var record = new RealtimeSessionRecord
            {
                SessionId = info.SessionId,
                ItemId = itemId,
                UserId = userId,
                DeviceId = (request.DeviceId ?? string.Empty).Trim(),
                JellyfinSessionId = request.JellyfinSessionId,
                ClientInstanceId = request.ClientInstanceId,
                Mode = mode,
                State = RealtimeSessionState.Active,
                Generation = request.Generation,
                SupersededPlaySessionId = request.SupersededPlaySessionId,
                BoundPlaySessionId = request.BoundPlaySessionId,
                UsesVodTimeline = info.VodTimeline,
                SegmentSeconds = info.SegmentSeconds > 0 ? info.SegmentSeconds : 2.0,
                TotalSegments = info.TotalSegments,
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
                LastHeartbeatUtc = now,
                SourceFps = info.Fps > 0 ? Math.Round(info.Fps, 2) : Math.Round(sourceMetrics.Fps, 2),
                StreamToken = GenerateStreamToken(),
                SwitchGraceUntilUtc = request.UsesInPlacePlayer
                    ? now
                    : now.AddSeconds(15)
            };
            record.ApplyWorkerTelemetry(info);

            _sessions[record.SessionId] = record;
            _logger.LogInformation(
                "Started real-time AI upscale session {SessionId} for item {ItemId} (mode={Mode}, vod={Vod}, {W}x{H}, model={Model}, codec={Codec})",
                record.SessionId,
                itemId,
                record.Mode,
                record.UsesVodTimeline,
                record.OutputWidth,
                record.OutputHeight,
                record.ModelId,
                record.Codec);
            return record;
        }
        finally
        {
            lock (_capacityLock)
            {
                _reservedProvisioningSlots = Math.Max(0, _reservedProvisioningSlots - 1);
            }
        }
    }

    public Task<int> StopSessionsForItemAsync(
        Guid itemId,
        Guid userId,
        CancellationToken cancellationToken) =>
        StopSessionsForItemAsync(itemId, userId, deviceId: null, cancellationToken);

    public async Task<int> StopSessionsForItemAsync(
        Guid itemId,
        Guid userId,
        string? deviceId = null,
        CancellationToken cancellationToken = default)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return 0;
        }

        string normDev = NormalizeDeviceId(deviceId);
        List<string> matchingIds = _sessions.Values
            .Where(s =>
                s.ItemId == itemId &&
                s.UserId == userId &&
                (string.IsNullOrEmpty(normDev) ||
                 string.IsNullOrEmpty(NormalizeDeviceId(s.DeviceId)) ||
                 string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal)))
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

    public async Task<int> StopSessionsForDeviceAsync(
        string? deviceId,
        Guid? userId = null,
        CancellationToken cancellationToken = default)
    {
        string normDev = NormalizeDeviceId(deviceId);
        if (string.IsNullOrEmpty(normDev))
        {
            return 0;
        }

        List<string> matchingIds = _sessions.Values
            .Where(s =>
                string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal) &&
                (!userId.HasValue || userId.Value == Guid.Empty || s.UserId == userId.Value))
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
    /// Handles a client <c>PlaybackStart</c> event: records the live <c>PlaySessionId</c>,
    /// stops stale sessions on a different item for the same device, and cancels any pending
    /// track-switch stop confirmation on the same item.
    /// </summary>
    public async Task OnPlaybackStartedAsync(
        Guid userId,
        string? deviceId,
        Guid itemId,
        string? playSessionId,
        CancellationToken cancellationToken = default)
    {
        if (userId == Guid.Empty || itemId == Guid.Empty)
        {
            return;
        }

        RecordLivePlaySession(userId, deviceId, itemId, playSessionId);
        string normDev = NormalizeDeviceId(deviceId);

        List<string> differentItemIds = [];
        foreach (RealtimeSessionRecord rec in _sessions.Values)
        {
            if (rec.IsStopped || rec.UserId != userId)
            {
                continue;
            }

            if (!string.IsNullOrEmpty(normDev) &&
                !string.IsNullOrEmpty(NormalizeDeviceId(rec.DeviceId)) &&
                !string.Equals(NormalizeDeviceId(rec.DeviceId), normDev, StringComparison.Ordinal))
            {
                continue;
            }

            if (rec.ItemId == itemId)
            {
                if (!string.IsNullOrWhiteSpace(playSessionId) &&
                    !string.Equals(playSessionId, rec.SupersededPlaySessionId, StringComparison.Ordinal))
                {
                    rec.BoundPlaySessionId = playSessionId;
                    rec.SupersededPlaySessionId = null;
                    rec.TrackSwitchPendingUntilUtc = null;
                    rec.AttachDeadlineUtc = null;
                    Interlocked.Increment(ref rec.StopConfirmGeneration);
                    rec.State = RealtimeSessionState.Active;
                }
            }
            else if (!string.IsNullOrEmpty(normDev))
            {
                differentItemIds.Add(rec.SessionId);
            }
        }

        foreach (string sid in differentItemIds)
        {
            await StopSessionAsync(sid, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Stops active real-time sessions for an item when playback stops naturally.
    /// Uses exact <c>PlaySessionId</c> correlation when available (ignoring only a single stop
    /// for <see cref="RealtimeSessionRecord.SupersededPlaySessionId"/>), falling back to the
    /// transitional grace window only for legacy clients that omit <c>PlaySessionId</c>.
    /// </summary>
    public async Task<int> HandlePlaybackStoppedAsync(
        Guid itemId,
        Guid userId,
        CancellationToken cancellationToken = default)
        => await HandlePlaybackStoppedAsync(itemId, userId, deviceId: null, playSessionId: null, playedToCompletion: false, cancellationToken).ConfigureAwait(false);

    public async Task<int> HandlePlaybackStoppedAsync(
        Guid itemId,
        Guid userId,
        string? deviceId,
        string? playSessionId,
        bool playedToCompletion = false,
        CancellationToken cancellationToken = default)
    {
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return 0;
        }

        CancelProvisioning(userId, deviceId, itemId);
        string normDev = NormalizeDeviceId(deviceId);
        DateTime now = DateTime.UtcNow;

        List<string> toStop = [];
        foreach (RealtimeSessionRecord s in _sessions.Values)
        {
            if (s.IsStopped || s.ItemId != itemId || s.UserId != userId)
            {
                continue;
            }

            if (!string.IsNullOrEmpty(normDev) &&
                !string.IsNullOrEmpty(NormalizeDeviceId(s.DeviceId)) &&
                !string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal))
            {
                continue;
            }

            // Ignore exactly the one stop emitted by the superseded pre-switch stream.
            if (!string.IsNullOrEmpty(playSessionId) &&
                !string.IsNullOrEmpty(s.SupersededPlaySessionId) &&
                string.Equals(playSessionId, s.SupersededPlaySessionId, StringComparison.Ordinal))
            {
                s.SupersededPlaySessionId = null;
                continue;
            }

            // If we have an exact BoundPlaySessionId match, stop immediately (zero grace delay!).
            if (!string.IsNullOrEmpty(playSessionId) &&
                !string.IsNullOrEmpty(s.BoundPlaySessionId) &&
                string.Equals(playSessionId, s.BoundPlaySessionId, StringComparison.Ordinal))
            {
                toStop.Add(s.SessionId);
                continue;
            }

            // Legacy fallback only when PlaySessionId metadata is completely absent.
            if (string.IsNullOrEmpty(playSessionId) &&
                string.IsNullOrEmpty(s.BoundPlaySessionId) &&
                s.Mode != RealtimeSessionMode.WebOverlay &&
                now <= s.SwitchGraceUntilUtc)
            {
                continue;
            }

            if (!playedToCompletion &&
                s.Mode == RealtimeSessionMode.WebOverlay &&
                s.TrackSwitchPendingUntilUtc.HasValue &&
                now <= s.TrackSwitchPendingUntilUtc.Value)
            {
                continue;
            }

            toStop.Add(s.SessionId);
        }

        int stopped = 0;
        foreach (string sid in toStop)
        {
            if (await StopSessionAsync(sid, cancellationToken).ConfigureAwait(false))
            {
                stopped++;
            }
        }

        return stopped;
    }

    /// <summary>
    /// Handles Jellyfin's <c>DELETE /Videos/ActiveEncodings</c> transcode-stop signal.
    /// </summary>
    public async Task<int> HandleActiveEncodingsDeletedAsync(
        Guid? userId,
        string? deviceId,
        string? playSessionId,
        CancellationToken cancellationToken = default)
    {
        string normDev = NormalizeDeviceId(deviceId);
        if (string.IsNullOrEmpty(normDev) && string.IsNullOrWhiteSpace(playSessionId))
        {
            return 0;
        }

        DateTime now = DateTime.UtcNow;
        List<string> toStop = [];
        foreach (RealtimeSessionRecord s in _sessions.Values)
        {
            if (s.IsStopped)
            {
                continue;
            }

            if (userId.HasValue && userId.Value != Guid.Empty && s.UserId != userId.Value)
            {
                continue;
            }

            bool deviceMatches = !string.IsNullOrEmpty(normDev) &&
                string.Equals(NormalizeDeviceId(s.DeviceId), normDev, StringComparison.Ordinal);
            bool psidMatches = !string.IsNullOrWhiteSpace(playSessionId) &&
                !string.IsNullOrWhiteSpace(s.BoundPlaySessionId) &&
                string.Equals(playSessionId, s.BoundPlaySessionId, StringComparison.Ordinal);

            if (!psidMatches && !deviceMatches)
            {
                continue;
            }

            if (!string.IsNullOrWhiteSpace(playSessionId) &&
                !string.IsNullOrWhiteSpace(s.SupersededPlaySessionId) &&
                string.Equals(playSessionId, s.SupersededPlaySessionId, StringComparison.Ordinal))
            {
                s.SupersededPlaySessionId = null;
                continue;
            }

            if (s.Mode == RealtimeSessionMode.WebOverlay &&
                s.TrackSwitchPendingUntilUtc.HasValue &&
                now <= s.TrackSwitchPendingUntilUtc.Value)
            {
                continue;
            }

            if (psidMatches || (deviceMatches && s.State != RealtimeSessionState.AwaitingSwitchAttach))
            {
                toStop.Add(s.SessionId);
            }
        }

        int stopped = 0;
        foreach (string sid in toStop)
        {
            if (await StopSessionAsync(sid, cancellationToken).ConfigureAwait(false))
            {
                stopped++;
            }
        }

        return stopped;
    }

    public async Task RefreshSessionTelemetryAsync(
        RealtimeSessionRecord record,
        TimeSpan? maxAge = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);
        if (record.IsStopped)
        {
            return;
        }

        TimeSpan threshold = maxAge ?? TimeSpan.FromMilliseconds(1500);
        if (threshold > TimeSpan.Zero && (DateTime.UtcNow - record.LastTelemetryUtc) < threshold)
        {
            return;
        }

        try
        {
            WorkerRealtimeSessionInfo? info = await _worker
                .GetRealtimeSessionInfoAsync(record.SessionId, cancellationToken)
                .ConfigureAwait(false);
            if (info is not null)
            {
                record.ApplyWorkerTelemetry(info);
            }
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Could not refresh live telemetry for real-time session {SessionId}.", record.SessionId);
        }
    }

    public async Task<bool> HeartbeatSessionAsync(
        string sessionId,
        bool isPaused,
        CancellationToken cancellationToken = default)
    {
        if (!_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? rec) || rec.IsStopped)
        {
            return false;
        }

        rec.LastHeartbeatUtc = DateTime.UtcNow;
        rec.IsPaused = isPaused;
        try
        {
            (bool alive, WorkerRealtimeSessionInfo? telemetry) = await _worker
                .HeartbeatRealtimeSessionWithInfoAsync(sessionId, isPaused, cancellationToken)
                .ConfigureAwait(false);
            if (!alive)
            {
                MarkSessionStoppedAndRemove(sessionId);
                return false;
            }

            if (telemetry is not null)
            {
                rec.ApplyWorkerTelemetry(telemetry);
            }

            return true;
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker heartbeat failed for session {SessionId}.", sessionId);
            return true;
        }
    }

    /// <summary>
    /// Periodic server-side reaper removing orphaned, unattached, or dead real-time sessions.
    /// </summary>
    public async Task<int> ReapOrphanedSessionsAsync(
        IReadOnlyCollection<MediaBrowser.Controller.Session.SessionInfo> activeJellyfinSessions,
        CancellationToken cancellationToken = default)
    {
        DateTime now = DateTime.UtcNow;
        List<string> expiredIds = [];

        foreach (RealtimeSessionRecord s in _sessions.Values)
        {
            if (s.IsStopped)
            {
                expiredIds.Add(s.SessionId);
                continue;
            }

            if (s.State == RealtimeSessionState.AwaitingSwitchAttach &&
                s.AttachDeadlineUtc.HasValue &&
                now > s.AttachDeadlineUtc.Value)
            {
                expiredIds.Add(s.SessionId);
                continue;
            }

            string normDev = NormalizeDeviceId(s.DeviceId);
            bool hasActivePlayer = activeJellyfinSessions.Any(jf =>
                jf.UserId == s.UserId &&
                jf.NowPlayingItem is not null &&
                jf.NowPlayingItem.Id == s.ItemId &&
                (string.IsNullOrEmpty(normDev) ||
                 string.Equals(NormalizeDeviceId(jf.DeviceId), normDev, StringComparison.Ordinal)));

            double ageSec = (now - s.StartedAtUtc).TotalSeconds;
            double sinceHeartbeat = (now - s.LastHeartbeatUtc).TotalSeconds;
            double sinceAccess = (now - s.LastAccessUtc).TotalSeconds;

            if (!hasActivePlayer && ageSec > 12.0 && sinceHeartbeat > 12.0 && sinceAccess > 12.0)
            {
                expiredIds.Add(s.SessionId);
                continue;
            }

            double maxIdle = s.IsPaused ? 120.0 : 45.0;
            if (sinceHeartbeat > maxIdle && sinceAccess > maxIdle)
            {
                expiredIds.Add(s.SessionId);
            }
        }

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
        if (!_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? record) || record.IsStopped)
        {
            return null;
        }

        WorkerRealtimeSessionInfo? updated = await _worker
            .SeekRealtimeSessionAsync(sessionId, Math.Max(0.0, positionSeconds), cancellationToken)
            .ConfigureAwait(false);

        if (updated is null)
        {
            MarkSessionStoppedAndRemove(sessionId);
            return null;
        }

        record.StartSeconds = updated.StartSeconds;
        record.LastReportedRelativeTicks = 0;
        record.LastReportedAbsoluteTicks = record.StartPositionTicks;
        record.LastAccessUtc = DateTime.UtcNow;
        record.LastHeartbeatUtc = DateTime.UtcNow;
        return record;
    }

    private RealtimeSessionRecord? MarkSessionStoppedAndRemove(string sessionId)
    {
        if (_sessions.TryRemove(sessionId, out RealtimeSessionRecord? removed))
        {
            removed.State = RealtimeSessionState.Stopped;
            try
            {
                removed.SessionCts.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }

            return removed;
        }

        return null;
    }

    public async Task<bool> StopSessionAsync(string sessionId, CancellationToken cancellationToken = default)
    {
        RealtimeSessionRecord? removed = MarkSessionStoppedAndRemove(sessionId);
        bool existed = removed is not null;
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
    /// Atomically restarts a session-switched real-time stream (e.g. JMP / mpv) at its current absolute
    /// movie timestamp when the user changes audio language or bitmap subtitles via <c>PlaybackInfo</c>.
    /// Starts the replacement worker before releasing the old session so concurrent requests never snap back.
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

        PlaybackOwnerKey ownerKey = PlaybackOwnerKey.Create(existing.UserId, existing.DeviceId, existing.ItemId);
        OwnerSlot slot = GetOrCreateOwnerSlot(ownerKey);
        await slot.Gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            long resumeTicks = overridePositionTicks is > 0
                ? overridePositionTicks.Value
                : (existing.LastReportedAbsoluteTicks > 0
                    ? existing.LastReportedAbsoluteTicks
                    : existing.StartPositionTicks);

            existing.State = RealtimeSessionState.Reconfiguring;
            string? oldPlaySessionId = existing.BoundPlaySessionId;
            bool usesInPlace = overrideUsesInPlacePlayer ?? existing.UsesInPlacePlayer;

            // Stop existing first only if session limit is tight (1 slot); otherwise swap cleanly.
            PluginConfiguration config = _configProvider();
            bool needStopFirst = _sessions.Count >= Math.Max(1, config.MaxRealtimeSessions);
            if (needStopFirst)
            {
                await StopSessionAsync(existing.SessionId, cancellationToken).ConfigureAwait(false);
            }

            RealtimeSessionRecord replacement = await StartSessionAsync(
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
                    PreferredWorker = existing.WorkerUrl,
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
                    UsesInPlacePlayer = usesInPlace,
                    DeviceId = existing.DeviceId,
                    JellyfinSessionId = existing.JellyfinSessionId,
                    ClientInstanceId = existing.ClientInstanceId,
                    SupersededPlaySessionId = oldPlaySessionId,
                    Mode = usesInPlace ? RealtimeSessionMode.WebOverlay : RealtimeSessionMode.SessionSwitch,
                    Generation = slot.NextGeneration()
                },
                cancellationToken).ConfigureAwait(false);

            if (!needStopFirst)
            {
                await StopSessionAsync(existing.SessionId, cancellationToken).ConfigureAwait(false);
            }

            return replacement;
        }
        finally
        {
            slot.Gate.Release();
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

        if (!_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? record) || record.IsStopped)
        {
            return null;
        }

        record.LastAccessUtc = DateTime.UtcNow;

        WorkerStreamAsset? asset = await _worker
            .GetRealtimeStreamAssetAsync(sessionId, filename, cancellationToken)
            .ConfigureAwait(false);

        if (asset is null)
        {
            if (filename.EndsWith(".m3u8", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(filename, "init.mp4", StringComparison.OrdinalIgnoreCase))
            {
                MarkSessionStoppedAndRemove(sessionId);
            }

            return null;
        }

        if (!string.IsNullOrEmpty(record.StreamToken) &&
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

        if (!_sessions.TryGetValue(sessionId, out RealtimeSessionRecord? record) || record.IsStopped)
        {
            return null;
        }

        record.LastAccessUtc = DateTime.UtcNow;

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

        WorkerStreamResponse? response = await _worker
            .OpenRealtimeStreamAssetAsync(sessionId, filename, cancellationToken)
            .ConfigureAwait(false);
        if (response is null && string.Equals(filename, "init.mp4", StringComparison.OrdinalIgnoreCase))
        {
            MarkSessionStoppedAndRemove(sessionId);
        }

        return response;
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
