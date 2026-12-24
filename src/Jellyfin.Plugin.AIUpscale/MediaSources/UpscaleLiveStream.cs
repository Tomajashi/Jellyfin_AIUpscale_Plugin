using Jellyfin.Plugin.AIUpscale.Sessions;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Dto;

namespace Jellyfin.Plugin.AIUpscale.MediaSources;

/// <summary>
/// Wraps an active Docker worker real-time HLS upscaling session as a Jellyfin <see cref="ILiveStream"/>.
/// </summary>
public sealed class UpscaleLiveStream : ILiveStream
{
    private readonly RealtimeSessionManager _sessionManager;
    private readonly string _sessionId;
    private int _closed;

    public UpscaleLiveStream(
        RealtimeSessionManager sessionManager,
        string sessionId,
        string originalStreamId,
        MediaSourceInfo mediaSource)
    {
        _sessionManager = sessionManager;
        _sessionId = sessionId;
        OriginalStreamId = originalStreamId;
        MediaSource = mediaSource;
        UniqueId = sessionId;
        ConsumerCount = 1;
    }

    /// <inheritdoc />
    public int ConsumerCount { get; set; }

    /// <inheritdoc />
    public string OriginalStreamId { get; set; }

    /// <inheritdoc />
    public string TunerHostId => "aiupscale-worker";

    /// <inheritdoc />
    public bool EnableStreamSharing => false;

    /// <inheritdoc />
    public MediaSourceInfo MediaSource { get; set; }

    /// <inheritdoc />
    public string UniqueId { get; }

    /// <inheritdoc />
    public Task Open(CancellationToken openCancellationToken) => Task.CompletedTask;

    /// <inheritdoc />
    public async Task Close()
    {
        if (Interlocked.Exchange(ref _closed, 1) == 0)
        {
            await _sessionManager.StopSessionAsync(_sessionId).ConfigureAwait(false);
        }
    }

    /// <inheritdoc />
    public Stream GetStream()
        => throw new NotSupportedException("AI Upscale real-time streams are delivered over HTTP HLS.");

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _closed, 1) == 0)
        {
            _ = _sessionManager.StopSessionAsync(_sessionId);
        }
    }
}
