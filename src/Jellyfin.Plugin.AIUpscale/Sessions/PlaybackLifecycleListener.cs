using Jellyfin.Database.Implementations.Entities;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.Session;
using MediaBrowser.Model.Entities;
using MediaBrowser.Model.Session;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Sessions;

/// <summary>
/// Listens for Jellyfin <see cref="ISessionManager.PlaybackProgress"/> and
/// <see cref="ISessionManager.PlaybackStopped"/> events so:
/// 1) Real-time AI upscaling worker sessions are released automatically when playback ends.
/// 2) Session-switched players (such as Jellyfin Media Player / mpv) whose HLS stream begins at
///    <c>t=0</c> relative to <see cref="RealtimeSessionRecord.StartSeconds"/> preserve the user's
///    true movie timestamp in Jellyfin session state and persisted watch progress instead of
///    resetting resume state back to <c>0:00</c>.
/// </summary>
public sealed class PlaybackLifecycleListener : IHostedService
{
    private static readonly TimeSpan ProgressPersistInterval = TimeSpan.FromSeconds(5);

    private readonly ISessionManager _jellyfinSessions;
    private readonly RealtimeSessionManager _realtimeSessions;
    private readonly IUserManager? _userManager;
    private readonly IUserDataManager? _userDataManager;
    private readonly ILogger<PlaybackLifecycleListener> _logger;

    public PlaybackLifecycleListener(
        ISessionManager jellyfinSessions,
        RealtimeSessionManager realtimeSessions,
        IUserManager? userManager,
        IUserDataManager? userDataManager,
        ILogger<PlaybackLifecycleListener> logger)
    {
        _jellyfinSessions = jellyfinSessions;
        _realtimeSessions = realtimeSessions;
        _userManager = userManager;
        _userDataManager = userDataManager;
        _logger = logger;
    }

    /// <inheritdoc />
    public Task StartAsync(CancellationToken cancellationToken)
    {
        _jellyfinSessions.PlaybackProgress += OnPlaybackProgress;
        _jellyfinSessions.PlaybackStopped += OnPlaybackStopped;
        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public Task StopAsync(CancellationToken cancellationToken)
    {
        _jellyfinSessions.PlaybackProgress -= OnPlaybackProgress;
        _jellyfinSessions.PlaybackStopped -= OnPlaybackStopped;
        return Task.CompletedTask;
    }

    internal void HandlePlaybackProgress(PlaybackProgressEventArgs e)
    {
        Guid itemId = e.Item?.Id ?? Guid.Empty;
        Guid userId = e.Session?.UserId ?? Guid.Empty;
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return;
        }

        RealtimeSessionRecord? session = _realtimeSessions.GetActiveSessionForItem(itemId, userId);
        if (session is null)
        {
            return;
        }

        SyncOffsetWatchProgress(
            session,
            e.Item,
            userId,
            e.PlaybackPositionTicks,
            e.Session?.PlayState,
            isFinalStop: false,
            DateTime.UtcNow);
    }

    /// <summary>
    /// Reconciles reported playback ticks onto the original item's timeline for an active AI upscale session.
    /// </summary>
    internal long? SyncOffsetWatchProgress(
        RealtimeSessionRecord session,
        BaseItem? item,
        Guid userId,
        long? reportedPositionTicks,
        PlayerStateInfo? playState,
        bool isFinalStop,
        DateTime utcNow)
    {
        long reportedTicks = Math.Max(0L, reportedPositionTicks ?? 0L);

        // In-place MSE players already align video.currentTime with the original movie timeline
        // via SourceBuffer.timestampOffset, so Jellyfin's native progress reporting is already accurate.
        if (session.UsesInPlacePlayer)
        {
            if (reportedTicks > 0)
            {
                session.LastReportedAbsoluteTicks = session.ComputeAbsolutePositionTicks(reportedTicks, positionIsAbsolute: true);
            }

            return session.LastReportedAbsoluteTicks;
        }

        if (session.ServerOnlyOffsetTicks <= 0)
        {
            if (reportedTicks > 0)
            {
                session.LastReportedRelativeTicks = reportedTicks;
                session.LastReportedAbsoluteTicks = reportedTicks;
            }

            return reportedTicks;
        }

        // Guard against a late progress/stop report emitted by the pre-switch stream during the grace window
        // (whose PositionTicks is already near StartSeconds rather than near 0 of the new HLS stream).
        if (!IsPlausibleRelativeStreamPosition(session, reportedTicks, utcNow))
        {
            return null;
        }

        long absoluteTicks = session.ComputeAbsolutePositionTicks(reportedTicks, positionIsAbsolute: false);
        session.LastReportedRelativeTicks = reportedTicks;
        session.LastReportedAbsoluteTicks = absoluteTicks;

        if (playState is not null)
        {
            playState.PositionTicks = absoluteTicks;
        }

        bool shouldPersist = isFinalStop ||
            (utcNow - session.LastUserDataSyncUtc) >= ProgressPersistInterval;
        if (shouldPersist && item is not null && _userManager is not null && _userDataManager is not null)
        {
            try
            {
                User? user = _userManager.GetUserById(userId);
                if (user is not null)
                {
                    UserItemData? userData = _userDataManager.GetUserData(user, item);
                    if (userData is not null)
                    {
                        _userDataManager.UpdatePlayState(item, userData, absoluteTicks);
                        UserDataSaveReason reason = isFinalStop
                            ? UserDataSaveReason.PlaybackFinished
                            : UserDataSaveReason.PlaybackProgress;
                        _userDataManager.SaveUserData(user, item, userData, reason, CancellationToken.None);
                        session.LastUserDataSyncUtc = utcNow;
                    }
                }
            }
            catch (Exception ex)
            {
                _logger.LogDebug(
                    ex,
                    "Could not persist offset-adjusted watch progress for item {ItemId} (session {SessionId}).",
                    session.ItemId,
                    session.SessionId);
            }
        }

        return absoluteTicks;
    }

    internal static bool IsPlausibleRelativeStreamPosition(
        RealtimeSessionRecord session,
        long reportedTicks,
        DateTime utcNow)
    {
        if (utcNow > session.SwitchGraceUntilUtc)
        {
            return true;
        }

        // During the transitional switch grace window, the newly started HLS stream starts at
        // ClientStartTimeTicks (0 on initial switch, or the client's StartTimeTicks on a track switch).
        double elapsedWallSec = Math.Max(0.0, (utcNow - session.StartedAtUtc).TotalSeconds);
        double clientBaseSec = Math.Max(0.0, session.ClientStartTimeTicks / (double)TimeSpan.TicksPerSecond);
        double maxRelativeSec = clientBaseSec + Math.Max(30.0, (elapsedWallSec * 4.0) + 20.0);
        double reportedSec = reportedTicks / (double)TimeSpan.TicksPerSecond;
        return reportedSec <= maxRelativeSec;
    }

    private void OnPlaybackProgress(object? sender, PlaybackProgressEventArgs e)
    {
        try
        {
            HandlePlaybackProgress(e);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Error synchronizing real-time AI upscale playback progress.");
        }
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

        DateTime utcNow = DateTime.UtcNow;
        RealtimeSessionRecord? activeSession = _realtimeSessions.GetActiveSessionForItem(itemId, userId);
        if (activeSession is not null && utcNow > activeSession.SwitchGraceUntilUtc)
        {
            long? finalRelativeTicks = e.PlaybackPositionTicks ?? activeSession.LastReportedRelativeTicks;
            SyncOffsetWatchProgress(
                activeSession,
                e.Item,
                userId,
                finalRelativeTicks,
                e.Session?.PlayState,
                isFinalStop: true,
                utcNow);
        }

        // For in-place Web overlays, Jellyfin Web's changeStream() (e.g. changing audio language)
        // emits a transient PlaybackStopped right before starting the new audio stream.
        // Wait briefly and keep the overlay worker alive if the user is still playing or fetching segments.
        if (activeSession is not null && activeSession.UsesInPlacePlayer)
        {
            string overlaySessionId = activeSession.SessionId;
            _ = Task.Run(async () =>
            {
                try
                {
                    await Task.Delay(TimeSpan.FromSeconds(4)).ConfigureAwait(false);
                    RealtimeSessionRecord? current = _realtimeSessions.GetSession(overlaySessionId);
                    if (current is null)
                    {
                        return;
                    }

                    bool stillPlayingSameItem = _jellyfinSessions.Sessions.Any(s =>
                        s.UserId == userId &&
                        s.NowPlayingItem is not null &&
                        s.NowPlayingItem.Id == itemId);
                    bool recentlyFetched = current.LastAccessUtc > utcNow.AddSeconds(1);

                    if (stillPlayingSameItem || recentlyFetched)
                    {
                        _logger.LogDebug(
                            "Kept in-place overlay session {SessionId} alive across transient PlaybackStopped (track switch) for item {ItemId}.",
                            overlaySessionId,
                            itemId);
                        return;
                    }

                    if (await _realtimeSessions.StopSessionAsync(overlaySessionId).ConfigureAwait(false))
                    {
                        _logger.LogInformation(
                            "Released idle in-place AI upscale session {SessionId} after playback stopped for item {ItemId}.",
                            overlaySessionId,
                            itemId);
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogDebug(ex, "Error cleaning up in-place overlay session {SessionId} after playback stop.", overlaySessionId);
                }
            });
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
