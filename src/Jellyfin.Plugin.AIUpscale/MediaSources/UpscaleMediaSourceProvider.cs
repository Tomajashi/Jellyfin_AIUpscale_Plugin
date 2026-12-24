using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Dto;

namespace Jellyfin.Plugin.AIUpscale.MediaSources;

/// <summary>
/// M0 spike scaffold for <see cref="IMediaSourceProvider"/> verifying Jellyfin 10.11 interface contracts.
/// Full real-time HLS session streaming is implemented in Milestone 5.
/// </summary>
public sealed class UpscaleMediaSourceProvider : IMediaSourceProvider
{
    /// <summary>
    /// Prefix used for synthetic real-time AI upscale media source IDs.
    /// </summary>
    public const string MediaSourceIdPrefix = "aiupscale-rt-";

    /// <inheritdoc />
    public Task<IEnumerable<MediaSourceInfo>> GetMediaSources(BaseItem item, CancellationToken cancellationToken)
    {
        // Active real-time streaming sources are enabled in Milestone 5 once the worker HLS pipeline is wired.
        return Task.FromResult<IEnumerable<MediaSourceInfo>>(Array.Empty<MediaSourceInfo>());
    }

    /// <inheritdoc />
    public Task<ILiveStream> OpenMediaSource(
        string openToken,
        List<ILiveStream> currentLiveStreams,
        CancellationToken cancellationToken)
    {
        throw new NotSupportedException("Real-time AI upscaling sessions are implemented in Milestone 5.");
    }
}
