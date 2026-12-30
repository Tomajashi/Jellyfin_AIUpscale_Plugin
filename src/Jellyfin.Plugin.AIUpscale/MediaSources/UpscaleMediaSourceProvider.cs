using System.Security.Claims;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Dlna;
using MediaBrowser.Model.Dto;
using MediaBrowser.Model.Entities;
using MediaBrowser.Model.MediaInfo;
using Microsoft.AspNetCore.Http;

namespace Jellyfin.Plugin.AIUpscale.MediaSources;

/// <summary>
/// Registers a synthetic "AI Upscale (Real-time)" selectable version on video items so every Jellyfin client
/// (Web, Android, Android TV, Jellyfin Media Player / mpv) can activate server-side real-time upscaling natively.
/// </summary>
public sealed class UpscaleMediaSourceProvider : IMediaSourceProvider
{
    /// <summary>
    /// Prefix used for synthetic real-time AI upscale media source IDs.
    /// </summary>
    public const string MediaSourceIdPrefix = "aiupscale-rt-";

    private readonly ILibraryManager _libraryManager;
    private readonly IWorkerClient _worker;
    private readonly RealtimeSessionManager _sessionManager;
    private readonly IServerApplicationHost? _appHost;
    private readonly IHttpContextAccessor? _httpContextAccessor;
    private readonly Func<PluginConfiguration> _configProvider;

    public UpscaleMediaSourceProvider(
        ILibraryManager libraryManager,
        IWorkerClient worker,
        RealtimeSessionManager sessionManager,
        IServerApplicationHost appHost,
        IHttpContextAccessor httpContextAccessor)
        : this(
            libraryManager,
            worker,
            sessionManager,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            appHost,
            httpContextAccessor)
    {
    }

    internal UpscaleMediaSourceProvider(
        ILibraryManager libraryManager,
        IWorkerClient worker,
        RealtimeSessionManager sessionManager,
        Func<PluginConfiguration> configProvider,
        IServerApplicationHost? appHost = null,
        IHttpContextAccessor? httpContextAccessor = null)
    {
        _libraryManager = libraryManager;
        _worker = worker;
        _sessionManager = sessionManager;
        _configProvider = configProvider;
        _appHost = appHost;
        _httpContextAccessor = httpContextAccessor;
    }

    /// <inheritdoc />
    public async Task<IEnumerable<MediaSourceInfo>> GetMediaSources(BaseItem item, CancellationToken cancellationToken)
    {
        PluginConfiguration config = _configProvider();
        if (!config.RealtimeEnabled ||
            item is not Video video ||
            string.IsNullOrWhiteSpace(video.Path))
        {
            return [];
        }

        if (!await _worker.IsHealthyAsync(cancellationToken).ConfigureAwait(false))
        {
            return [];
        }

        IReadOnlyList<MediaStream> originalStreams = video.GetMediaStreams();
        PendingRealtimePlaybackOptions? pending = _sessionManager.PeekPendingPlaybackOptions(video.Id);
        return [BuildSyntheticMediaSource(video, originalStreams, config, pending)];
    }

    /// <summary>
    /// Builds the "AI Upscale (Real-time)" MediaSourceInfo with external subtitle passthrough.
    /// </summary>
    public static MediaSourceInfo BuildSyntheticMediaSource(
        BaseItem item,
        IReadOnlyList<MediaStream> originalStreams,
        PluginConfiguration config,
        PendingRealtimePlaybackOptions? pendingOptions = null)
    {
        MediaStream? origVideo = originalStreams.FirstOrDefault(s => s.Type == MediaStreamType.Video);
        (int targetW, int targetH) = RealtimeSessionManager.ResolveTargetResolution(
            origVideo?.Width ?? item.Width,
            origVideo?.Height ?? item.Height,
            requestedWidth: pendingOptions?.TargetWidth,
            requestedHeight: pendingOptions?.TargetHeight ?? config.DefaultTargetHeight,
            fallbackTargetHeight: config.DefaultTargetHeight);

        string effectiveCodec = !string.IsNullOrWhiteSpace(pendingOptions?.Codec)
            ? pendingOptions.Codec!
            : config.RealtimeCodec;

        string videoCodec = effectiveCodec.Contains("av1", StringComparison.OrdinalIgnoreCase)
            ? "av1"
            : (effectiveCodec.Contains("hevc", StringComparison.OrdinalIgnoreCase) ? "hevc" : "h264");

        var streams = new List<MediaStream>
        {
            new()
            {
                Index = 0,
                Type = MediaStreamType.Video,
                Codec = videoCodec,
                Width = targetW,
                Height = targetH,
                AverageFrameRate = origVideo?.AverageFrameRate ?? 24f,
                RealFrameRate = origVideo?.RealFrameRate ?? 24f,
                IsDefault = true
            }
        };

        int nextIdx = 1;
        List<MediaStream> audioStreams = originalStreams
            .Where(s => s.Type == MediaStreamType.Audio)
            .ToList();
        bool hasDefaultAudio = audioStreams.Any(s => s.IsDefault);
        for (int i = 0; i < audioStreams.Count; i++)
        {
            MediaStream audio = audioStreams[i];
            int channels = audio.Channels is > 0 ? Math.Min(audio.Channels.Value, 6) : 2;
            streams.Add(new MediaStream
            {
                Index = nextIdx++,
                Type = MediaStreamType.Audio,
                Codec = "aac",
                Language = audio.Language,
                Title = audio.Title,
                Channels = channels,
                IsDefault = audio.IsDefault || (!hasDefaultAudio && i == 0),
                IsForced = audio.IsForced
            });
        }

        // Preserve all subtitles from original source as external streams so Jellyfin serves them cleanly.
        foreach (MediaStream sub in originalStreams.Where(s => s.Type == MediaStreamType.Subtitle))
        {
            streams.Add(new MediaStream
            {
                Index = nextIdx++,
                Type = MediaStreamType.Subtitle,
                Codec = sub.Codec,
                Language = sub.Language,
                Title = sub.Title,
                IsDefault = sub.IsDefault,
                IsForced = sub.IsForced,
                IsExternal = true,
                DeliveryMethod = SubtitleDeliveryMethod.External
            });
        }

        return new MediaSourceInfo
        {
            Id = $"{MediaSourceIdPrefix}{item.Id:N}",
            Name = $"AI Upscale (Real-time {targetH}p)",
            Protocol = MediaProtocol.Http,
            RequiresOpening = true,
            RequiresClosing = true,
            OpenToken = item.Id.ToString("N"),
            SupportsDirectPlay = true,
            SupportsDirectStream = true,
            SupportsTranscoding = true,
            SupportsProbing = false,
            Container = "hls",
            RunTimeTicks = item.RunTimeTicks,
            MediaStreams = streams
        };
    }

    /// <inheritdoc />
    public async Task<ILiveStream> OpenMediaSource(
        string openToken,
        List<ILiveStream> currentLiveStreams,
        CancellationToken cancellationToken)
    {
        if (!Guid.TryParse(openToken, out Guid itemId))
        {
            throw new ArgumentException($"Invalid AI Upscale openToken: {openToken}", nameof(openToken));
        }

        BaseItem? item = _libraryManager.GetItemById(itemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path))
        {
            throw new FileNotFoundException($"Video item {itemId} not found.");
        }

        PluginConfiguration config = _configProvider();
        Guid authenticatedUserId = ResolveAuthenticatedUserId(_httpContextAccessor?.HttpContext?.User);
        PendingRealtimePlaybackOptions? pending = _sessionManager.ConsumePendingPlaybackOptions(itemId);
        if (pending is not null &&
            authenticatedUserId != Guid.Empty &&
            pending.UserId != Guid.Empty &&
            pending.UserId != authenticatedUserId)
        {
            // Never apply another user's pending playback options.
            pending = null;
        }

        Guid effectiveUserId = authenticatedUserId != Guid.Empty
            ? authenticatedUserId
            : (pending?.UserId ?? Guid.Empty);
        if (effectiveUserId == Guid.Empty)
        {
            throw new UnauthorizedAccessException(
                "An authenticated Jellyfin user context is required to open a real-time AI upscale stream.");
        }

        // Free any prior real-time session for this item and user so changing resolution/model stays within GPU session limits.
        await _sessionManager
            .StopSessionsForItemAsync(itemId, effectiveUserId, cancellationToken)
            .ConfigureAwait(false);

        IReadOnlyList<MediaStream> origStreams = item.GetMediaStreams();
        MediaStream? origVideo = origStreams.FirstOrDefault(s => s.Type == MediaStreamType.Video);
        var metrics = new SourceVideoMetrics
        {
            Width = origVideo?.Width ?? item.Width,
            Height = origVideo?.Height ?? item.Height,
            Fps = origVideo?.RealFrameRate ?? origVideo?.AverageFrameRate ?? 24.0,
            BitrateBps = origVideo?.BitRate ?? item.TotalBitrate ?? 0
        };

        RealtimeSessionRecord record = await _sessionManager.StartSessionAsync(
            item.Id,
            item.Path,
            effectiveUserId,
            ContentMetadataSnapshot.FromBaseItem(item),
            metrics,
            new StartRealtimeUpscaleRequest
            {
                ItemId = item.Id,
                PositionTicks = pending?.PositionTicks ?? 0,
                TargetWidth = pending?.TargetWidth,
                TargetHeight = pending?.TargetHeight ?? config.DefaultTargetHeight,
                ModelId = pending?.ModelId,
                Codec = pending?.Codec,
                Precision = pending?.Precision,
                RunTimeTicks = item.RunTimeTicks ?? 0,
                Mode = RealtimeSessionMode.LiveStream
            },
            cancellationToken).ConfigureAwait(false);

        MediaSourceInfo sourceInfo = BuildSyntheticMediaSource(item, origStreams, config, pending);
        string? baseUrl = ResolvePublicBaseUrl(pending?.PublicBaseUrl);
        sourceInfo.Path = string.IsNullOrWhiteSpace(baseUrl)
            ? record.PlaylistUrl
            : $"{baseUrl.TrimEnd('/')}{record.PlaylistUrl}";
        sourceInfo.LiveStreamId = record.SessionId;
        sourceInfo.RequiresOpening = false;

        return new UpscaleLiveStream(_sessionManager, record.SessionId, sourceInfo.Id, sourceInfo);
    }

    private string? ResolvePublicBaseUrl(string? preferredBaseUrl)
    {
        if (!string.IsNullOrWhiteSpace(preferredBaseUrl))
        {
            return preferredBaseUrl;
        }

        HttpRequest? req = _httpContextAccessor?.HttpContext?.Request;
        if (req is not null && _appHost is not null)
        {
            try
            {
                return _appHost.GetSmartApiUrl(req);
            }
            catch
            {
                return $"{req.Scheme}://{req.Host}{req.PathBase}";
            }
        }

        return null;
    }

    private static Guid ResolveAuthenticatedUserId(ClaimsPrincipal? principal)
    {
        if (principal?.Identity?.IsAuthenticated != true)
        {
            return Guid.Empty;
        }

        string? claimId = principal.FindFirstValue("Jellyfin-UserId")
            ?? principal.FindFirstValue(ClaimTypes.NameIdentifier);
        return Guid.TryParse(claimId, out Guid userId) ? userId : Guid.Empty;
    }
}
