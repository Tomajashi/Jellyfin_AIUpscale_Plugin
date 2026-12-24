using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Dlna;
using MediaBrowser.Model.Dto;
using MediaBrowser.Model.Entities;
using MediaBrowser.Model.MediaInfo;

namespace Jellyfin.Plugin.AIUpscale.MediaSources;

/// <summary>
/// Registers a synthetic "AI Upscale (Real-time)" selectable version on video items so every Jellyfin client
/// (Web, Android, Android TV, Jellyfin Media Player) can activate server-side real-time upscaling natively.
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
    private readonly Func<PluginConfiguration> _configProvider;

    public UpscaleMediaSourceProvider(
        ILibraryManager libraryManager,
        IWorkerClient worker,
        RealtimeSessionManager sessionManager)
        : this(
            libraryManager,
            worker,
            sessionManager,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration())
    {
    }

    internal UpscaleMediaSourceProvider(
        ILibraryManager libraryManager,
        IWorkerClient worker,
        RealtimeSessionManager sessionManager,
        Func<PluginConfiguration> configProvider)
    {
        _libraryManager = libraryManager;
        _worker = worker;
        _sessionManager = sessionManager;
        _configProvider = configProvider;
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
        return [BuildSyntheticMediaSource(video, originalStreams, config)];
    }

    /// <summary>
    /// Builds the "AI Upscale (Real-time)" MediaSourceInfo with external subtitle passthrough.
    /// </summary>
    public static MediaSourceInfo BuildSyntheticMediaSource(
        BaseItem item,
        IReadOnlyList<MediaStream> originalStreams,
        PluginConfiguration config)
    {
        MediaStream? origVideo = originalStreams.FirstOrDefault(s => s.Type == MediaStreamType.Video);
        (int targetW, int targetH) = RealtimeSessionManager.ResolveTargetResolution(
            origVideo?.Width ?? item.Width,
            origVideo?.Height ?? item.Height,
            requestedWidth: null,
            requestedHeight: config.DefaultTargetHeight,
            fallbackTargetHeight: config.DefaultTargetHeight);

        var streams = new List<MediaStream>
        {
            new()
            {
                Index = 0,
                Type = MediaStreamType.Video,
                Codec = config.RealtimeCodec.Contains("hevc", StringComparison.OrdinalIgnoreCase) ? "hevc" : "h264",
                Width = targetW,
                Height = targetH,
                AverageFrameRate = origVideo?.AverageFrameRate ?? 24f,
                RealFrameRate = origVideo?.RealFrameRate ?? 24f,
                IsDefault = true
            }
        };

        int nextIdx = 1;
        MediaStream? firstAudio = originalStreams.FirstOrDefault(s => s.Type == MediaStreamType.Audio);
        if (firstAudio is not null)
        {
            streams.Add(new MediaStream
            {
                Index = nextIdx++,
                Type = MediaStreamType.Audio,
                Codec = "aac",
                Language = firstAudio.Language,
                Channels = firstAudio.Channels ?? 2,
                IsDefault = true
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
            SupportsDirectPlay = false,
            SupportsDirectStream = true,
            SupportsTranscoding = false,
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
            Guid.Empty,
            ContentMetadataSnapshot.FromBaseItem(item),
            metrics,
            new StartRealtimeUpscaleRequest
            {
                ItemId = item.Id,
                TargetHeight = config.DefaultTargetHeight
            },
            cancellationToken).ConfigureAwait(false);

        MediaSourceInfo sourceInfo = BuildSyntheticMediaSource(item, origStreams, config);
        sourceInfo.Path = record.PlaylistUrl;
        sourceInfo.LiveStreamId = record.SessionId;
        sourceInfo.RequiresOpening = false;

        return new UpscaleLiveStream(_sessionManager, record.SessionId, sourceInfo.Id, sourceInfo);
    }
}
