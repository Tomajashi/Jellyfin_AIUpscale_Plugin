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
    private static readonly TimeSpan HeartbeatInterval = TimeSpan.FromSeconds(10);
    private static readonly TimeSpan ReaperInterval = TimeSpan.FromSeconds(10);
    private static readonly TimeSpan TrackSwitchConfirmDelay = TimeSpan.FromSeconds(2);

    private readonly ISessionManager _jellyfinSessions;
    private readonly RealtimeSessionManager _realtimeSessions;
    private readonly IUserManager? _userManager;
    private readonly IUserDataManager? _userDataManager;
    private readonly ILogger<PlaybackLifecycleListener> _logger;
    private CancellationTokenSource? _reaperCts;
    private Task? _reaperTask;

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
        _jellyfinSessions.PlaybackStart += OnPlaybackStart;
        _jellyfinSessions.PlaybackProgress += OnPlaybackProgress;
        _jellyfinSessions.PlaybackStopped += OnPlaybackStopped;
        _jellyfinSessions.SessionEnded += OnSessionEnded;

        _reaperCts = new CancellationTokenSource();
        _reaperTask = RunReaperLoopAsync(_reaperCts.Token);
        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public async Task StopAsync(CancellationToken cancellationToken)
    {
        _jellyfinSessions.PlaybackStart -= OnPlaybackStart;
        _jellyfinSessions.PlaybackProgress -= OnPlaybackProgress;
        _jellyfinSessions.PlaybackStopped -= OnPlaybackStopped;
        _jellyfinSessions.SessionEnded -= OnSessionEnded;

        if (_reaperCts is not null)
        {
            await _reaperCts.CancelAsync().ConfigureAwait(false);
            if (_reaperTask is not null)
            {
                try
                {
                    await _reaperTask.WaitAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                }
            }

            _reaperCts.Dispose();
            _reaperCts = null;
            _reaperTask = null;
        }
    }

    private async Task RunReaperLoopAsync(CancellationToken cancellationToken)
    {
        using var timer = new PeriodicTimer(ReaperInterval);
        try
        {
            while (await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
            {
                try
                {
                    int reaped = await _realtimeSessions
                        .ReapOrphanedSessionsAsync(_jellyfinSessions.Sessions.ToList(), cancellationToken)
                        .ConfigureAwait(false);
                    if (reaped > 0)
                    {
                        _logger.LogInformation("Reaped {Count} orphaned real-time AI upscale session(s).", reaped);
                    }
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    _logger.LogDebug(ex, "Error in real-time session reaper loop.");
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    internal void HandlePlaybackProgress(PlaybackProgressEventArgs e)
    {
        Guid itemId = e.Item?.Id ?? Guid.Empty;
        Guid userId = e.Session?.UserId ?? Guid.Empty;
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return;
        }

        string? deviceId = e.DeviceId ?? e.Session?.DeviceId;
        if (!string.IsNullOrWhiteSpace(e.PlaySessionId))
        {
            _realtimeSessions.RecordLivePlaySession(userId, deviceId, itemId, e.PlaySessionId);
        }

        RealtimeSessionRecord? session = _realtimeSessions.GetActiveSessionForItem(itemId, userId, deviceId);
        if (session is null)
        {
            return;
        }

        DateTime utcNow = DateTime.UtcNow;
        bool pauseChanged = session.IsPaused != e.IsPaused;
        session.IsPaused = e.IsPaused;

        if (pauseChanged || (utcNow - session.LastHeartbeatUtc) >= HeartbeatInterval)
        {
            session.LastHeartbeatUtc = utcNow;
            string sid = session.SessionId;
            bool paused = e.IsPaused;
            _ = Task.Run(() => _realtimeSessions.HeartbeatSessionAsync(sid, paused));
        }

        SyncOffsetWatchProgress(
            session,
            e.Item,
            userId,
            e.PlaybackPositionTicks,
            e.Session?.PlayState,
            isFinalStop: false,
            utcNow);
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

        // Full-VOD and in-place MSE players already align with the original movie timeline,
        // so Jellyfin's native progress reporting is already accurate.
        if (session.UsesVodTimeline || session.UsesInPlacePlayer)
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

    private void OnPlaybackStart(object? sender, PlaybackProgressEventArgs e)
    {
        Guid itemId = e.Item?.Id ?? Guid.Empty;
        Guid userId = e.Session?.UserId ?? Guid.Empty;
        if (itemId == Guid.Empty || userId == Guid.Empty)
        {
            return;
        }

        string? deviceId = e.DeviceId ?? e.Session?.DeviceId;
        string? playSessionId = e.PlaySessionId;
        _ = Task.Run(async () =>
        {
            try
            {
                await _realtimeSessions
                    .OnPlaybackStartedAsync(userId, deviceId, itemId, playSessionId)
                    .ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Error handling PlaybackStart for item {ItemId}.", itemId);
            }
        });
    }

    private void OnSessionEnded(object? sender, SessionEventArgs e)
    {
        string? deviceId = e.SessionInfo?.DeviceId;
        Guid? userId = e.SessionInfo?.UserId;
        if (string.IsNullOrWhiteSpace(deviceId))
        {
            return;
        }

        _ = Task.Run(async () =>
        {
            try
            {
                int stopped = await _realtimeSessions
                    .StopSessionsForDeviceAsync(deviceId, userId)
                    .ConfigureAwait(false);
                if (stopped > 0)
                {
                    _logger.LogInformation(
                        "Released {Count} real-time AI upscale session(s) after client session ended for device {DeviceId}.",
                        stopped,
                        deviceId);
                }
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Error cleaning up real-time sessions after SessionEnded for device {DeviceId}.", deviceId);
            }
        });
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

        string? deviceId = e.DeviceId ?? e.Session?.DeviceId;
        string? playSessionId = e.PlaySessionId;
        bool playedToCompletion = e.PlayedToCompletion;
        DateTime utcNow = DateTime.UtcNow;

        _realtimeSessions.ClearLivePlaySession(userId, deviceId, itemId);
        // Cancel any in-flight GPU warmup synchronously so SendPlayCommand never fires after close.
        _realtimeSessions.CancelProvisioning(userId, deviceId, itemId);

        RealtimeSessionRecord? activeSession = _realtimeSessions.GetActiveSessionForItem(itemId, userId, deviceId);
        if (activeSession is not null &&
            !activeSession.UsesVodTimeline &&
            !activeSession.UsesInPlacePlayer &&
            utcNow > activeSession.SwitchGraceUntilUtc)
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

        // For WebOverlay sessions, keep alive across PlaybackStopped ONLY if an explicit same-item
        // PlaybackInfo track-switch was observed right before this stop — never inspect LastAccessUtc!
        if (activeSession is not null && activeSession.Mode == RealtimeSessionMode.WebOverlay)
        {
            bool trackSwitchPending = !playedToCompletion &&
                activeSession.TrackSwitchPendingUntilUtc.HasValue &&
                utcNow <= activeSession.TrackSwitchPendingUntilUtc.Value;

            string overlaySessionId = activeSession.SessionId;
            if (!trackSwitchPending)
            {
                _ = Task.Run(async () =>
                {
                    try
                    {
                        if (await _realtimeSessions.StopSessionAsync(overlaySessionId).ConfigureAwait(false))
                        {
                            _logger.LogInformation(
                                "Released in-place AI upscale session {SessionId} immediately after playback stopped for item {ItemId}.",
                                overlaySessionId,
                                itemId);
                        }
                    }
                    catch (Exception ex)
                    {
                        _logger.LogDebug(ex, "Error stopping in-place overlay session {SessionId}.", overlaySessionId);
                    }
                });
                return;
            }

            long confirmGen = Interlocked.Increment(ref activeSession.StopConfirmGeneration);
            activeSession.State = RealtimeSessionState.StopConfirmPending;
            _ = Task.Run(async () =>
            {
                try
                {
                    await Task.Delay(TrackSwitchConfirmDelay).ConfigureAwait(false);
                    RealtimeSessionRecord? current = _realtimeSessions.GetSession(overlaySessionId);
                    if (current is null)
                    {
                        return;
                    }

                    // Keep alive ONLY if PlaybackStart with a new PlaySessionId bumped StopConfirmGeneration.
                    if (Interlocked.Read(ref current.StopConfirmGeneration) != confirmGen ||
                        current.State != RealtimeSessionState.StopConfirmPending)
                    {
                        _logger.LogDebug(
                            "Kept in-place overlay session {SessionId} alive across confirmed track switch for item {ItemId}.",
                            overlaySessionId,
                            itemId);
                        return;
                    }

                    if (await _realtimeSessions.StopSessionAsync(overlaySessionId).ConfigureAwait(false))
                    {
                        _logger.LogInformation(
                            "Released unconfirmed in-place AI upscale session {SessionId} after stop confirmation timeout for item {ItemId}.",
                            overlaySessionId,
                            itemId);
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogDebug(ex, "Error cleaning up in-place overlay session {SessionId} after track-switch check.", overlaySessionId);
                }
            });
            return;
        }

        _ = Task.Run(async () =>
        {
            try
            {
                int stopped = await _realtimeSessions
                    .HandlePlaybackStoppedAsync(itemId, userId, deviceId, playSessionId, playedToCompletion)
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
