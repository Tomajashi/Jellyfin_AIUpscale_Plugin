using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.Session;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Sessions;

/// <summary>
/// Listens for Jellyfin <see cref="ISessionManager.PlaybackStopped"/> events so active real-time
/// AI upscaling worker sessions are released automatically when the user exits playback.
/// </summary>
public sealed class PlaybackLifecycleListener : IHostedService
{
    private readonly ISessionManager _jellyfinSessions;
    private readonly RealtimeSessionManager _realtimeSessions;
    private readonly ILogger<PlaybackLifecycleListener> _logger;

    public PlaybackLifecycleListener(
        ISessionManager jellyfinSessions,
        RealtimeSessionManager realtimeSessions,
        ILogger<PlaybackLifecycleListener> logger)
    {
        _jellyfinSessions = jellyfinSessions;
        _realtimeSessions = realtimeSessions;
        _logger = logger;
    }

    /// <inheritdoc />
    public Task StartAsync(CancellationToken cancellationToken)
    {
        _jellyfinSessions.PlaybackStopped += OnPlaybackStopped;
        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public Task StopAsync(CancellationToken cancellationToken)
    {
        _jellyfinSessions.PlaybackStopped -= OnPlaybackStopped;
        return Task.CompletedTask;
    }

    private void OnPlaybackStopped(object? sender, PlaybackStopEventArgs e)
    {
        Guid itemId = e.Item?.Id ?? Guid.Empty;
        if (itemId == Guid.Empty)
        {
            return;
        }

        Guid userId = e.Session?.UserId ?? Guid.Empty;
        if (userId == Guid.Empty)
        {
            return;
        }

        _ = Task.Run(async () =>
        {
            try
            {
                int stopped = await _realtimeSessions
                    .HandlePlaybackStoppedAsync(itemId, userId)
                    .ConfigureAwait(false);
                if (stopped > 0)
                {
                    _logger.LogInformation(
                        "Released {Count} real-time AI upscale session(s) after playback stopped for item {ItemId}.",
                        stopped,
                        itemId);
                }
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Error cleaning up real-time session after playback stop for item {ItemId}.", itemId);
            }
        });
    }
}
