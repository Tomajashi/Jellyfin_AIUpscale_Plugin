using Jellyfin.Database.Implementations.Entities;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.MediaSources;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.Session;
using MediaBrowser.Model.Dlna;
using MediaBrowser.Model.Dto;
using MediaBrowser.Model.Entities;
using MediaBrowser.Model.Session;
using Microsoft.Extensions.Logging.Abstractions;
using System.Reflection;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class RealtimeSessionTests
{
    private sealed class StubRealtimeWorker : IWorkerClient
    {
        private int _counter;
        public List<WorkerStartSessionRequest> Started { get; } = [];
        public List<string> Stopped { get; } = [];
        public List<WorkerModelStatus> Models { get; init; } = [];
        public List<WorkerBenchmarkResult> Benchmarks { get; init; } = [];

        public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken ct = default)
            => Task.FromResult(new WorkerHealthResponse { Status = "ok" });

        public Task<bool> IsHealthyAsync(CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(bool probeEncoders = false, CancellationToken ct = default) => Task.FromResult(new WorkerGpuStatusResponse());
        public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken ct = default) => Task.FromResult(Models);
        public Task InstallModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task DeleteModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task BuildEngineAsync(string modelId, int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.CompletedTask;
        public Task<WorkerBenchmarkResult> BenchmarkModelAsync(string modelId, string inputProfile = "720p", int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.FromResult(new WorkerBenchmarkResult());
        public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken ct = default) => Task.FromResult(Benchmarks);
        public Task<WorkerJobManifest> SubmitBatchJobAsync(WorkerCreateJobRequest request, CancellationToken ct = default) => Task.FromResult(new WorkerJobManifest());
        public Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerJobManifest>());
        public Task<WorkerJobManifest?> GetBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> PauseBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> ResumeBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<bool> CancelBatchJobAsync(string jobId, bool deleteCache = false, CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(string videoPath, int numSamples = 8, CancellationToken ct = default) => Task.FromResult(new WorkerVisualClassificationResult());

        public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(WorkerStartSessionRequest request, CancellationToken ct = default)
        {
            Started.Add(request);
            string id = $"rt-{++_counter}";
            return Task.FromResult(new WorkerRealtimeSessionInfo
            {
                SessionId = id,
                ModelId = request.ModelId,
                OutputWidth = request.TargetWidth ?? 1920,
                OutputHeight = request.TargetHeight,
                StartSeconds = request.StartSeconds,
                State = "streaming"
            });
        }

        public Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(string sessionId, double positionSeconds, CancellationToken ct = default)
            => Task.FromResult<WorkerRealtimeSessionInfo?>(new WorkerRealtimeSessionInfo
            {
                SessionId = sessionId,
                StartSeconds = positionSeconds,
                State = "streaming"
            });

        public Task<bool> StopRealtimeSessionAsync(string sessionId, CancellationToken ct = default)
        {
            Stopped.Add(sessionId);
            return Task.FromResult(true);
        }

        public Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(string sessionId, string filename, CancellationToken ct = default)
            => Task.FromResult<WorkerStreamAsset?>(new WorkerStreamAsset { Content = "#EXTM3U"u8.ToArray(), ContentType = "application/vnd.apple.mpegurl" });
    }

    [Fact]
    public void ResolveTargetResolution_RespectsClientScreenAndNeverDownscales()
    {
        Assert.Equal((1920, 1080), RealtimeSessionManager.ResolveTargetResolution(854, 480, 1920, 1080, 1080));
        // 4K source requested on 1080p screen must not downscale
        Assert.Equal((3840, 2160), RealtimeSessionManager.ResolveTargetResolution(3840, 2160, 1920, 1080, 1080));
    }

    [Fact]
    public async Task RealtimeSessionManager_AutoSelectsAnimeModelEnforcesSessionCapAndRejectsTraversal()
    {
        var worker = new StubRealtimeWorker
        {
            Models =
            [
                new WorkerModelStatus
                {
                    Installed = true,
                    EngineReady = true,
                    Spec = new WorkerModelSpec
                    {
                        Id = "2x_animejanai_v2_span",
                        Name = "2x AnimeJaNai V2 (SPAN)",
                        ContentType = "animation",
                        SpeedTier = "realtime"
                    }
                }
            ],
            Benchmarks =
            [
                new WorkerBenchmarkResult { ModelId = "2x_animejanai_v2_span", InputLabel = "720p", Fps = 65.0 }
            ]
        };

        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 1 };
        var mgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        var animeMeta = new ContentMetadataSnapshot { Genres = ["Animation"], Studios = ["MAPPA"] };
        var source = new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0 };

        RealtimeSessionRecord s1 = await mgr.StartSessionAsync(
            Guid.NewGuid(),
            "/media/anime/ep1.mkv",
            Guid.NewGuid(),
            animeMeta,
            source,
            new StartRealtimeUpscaleRequest
            {
                TargetWidth = 2560,
                TargetHeight = 1440,
                PositionTicks = TimeSpan.FromSeconds(30).Ticks
            });

        Assert.Equal("2x_animejanai_v2_span", s1.ModelId);
        Assert.Equal(2560, s1.OutputWidth);
        Assert.Equal(1440, s1.OutputHeight);
        Assert.Equal(30.0, s1.StartSeconds);
        Assert.False(string.IsNullOrWhiteSpace(s1.StreamToken));
        Assert.Equal($"/AIUpscale/Stream/{s1.SessionId}/index.m3u8?st={Uri.EscapeDataString(s1.StreamToken)}", s1.PlaylistUrl);
        Assert.True(mgr.ValidateStreamToken(s1.SessionId, s1.StreamToken));
        Assert.False(mgr.ValidateStreamToken(s1.SessionId, "wrong-token"));

        // Session cap = 1 blocks concurrent second session
        await Assert.ThrowsAsync<InvalidOperationException>(() => mgr.StartSessionAsync(
            Guid.NewGuid(),
            "/media/anime/ep2.mkv",
            Guid.NewGuid(),
            animeMeta,
            source,
            new StartRealtimeUpscaleRequest()));

        // Path traversal rejected before reaching worker
        Assert.Null(await mgr.GetStreamAssetAsync(s1.SessionId, "../secret.txt"));
        Assert.NotNull(await mgr.GetStreamAssetAsync(s1.SessionId, "index.m3u8"));

        // Stop releases session slot and invalidates stream token
        Assert.True(await mgr.StopSessionAsync(s1.SessionId));
        Assert.False(mgr.ValidateStreamToken(s1.SessionId, s1.StreamToken));
        Assert.Contains(s1.SessionId, worker.Stopped);
        Assert.Empty(mgr.GetActiveSessions());
    }

    [Fact]
    public void RewriteHlsPlaylistWithToken_AppendsTokenToInitMapAndSegmentsIdempotently()
    {
        const string playlist = """
            #EXTM3U
            #EXT-X-VERSION:7
            #EXT-X-TARGETDURATION:2
            #EXT-X-MAP:URI="init.mp4"
            #EXTINF:2.000,
            seg_00000.m4s
            #EXTINF:2.000,
            seg_00001.m4s
            """;

        string rewritten = RealtimeSessionManager.RewriteHlsPlaylistWithToken(playlist, "tok123");
        Assert.Contains("URI=\"init.mp4?st=tok123\"", rewritten);
        Assert.Contains("\nseg_00000.m4s?st=tok123", rewritten);
        Assert.Contains("\nseg_00001.m4s?st=tok123", rewritten);

        // Second pass must not duplicate ?st=
        Assert.Equal(rewritten, RealtimeSessionManager.RewriteHlsPlaylistWithToken(rewritten, "tok123"));
    }

    [Fact]
    public async Task PendingPlaybackOptions_AndCodecPrecisionOverrides_PropagateToWorkerAndMediaSource()
    {
        var worker = new StubRealtimeWorker();
        var config = new PluginConfiguration { RealtimeEnabled = true, DefaultTargetHeight = 1080, RealtimeCodec = "h264_nvenc" };
        var mgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid userId = Guid.NewGuid();
        Guid itemId = Guid.NewGuid();
        mgr.RememberOriginalMediaSource(userId, itemId, "orig-source-123");
        mgr.RememberOriginalMediaSource(userId, itemId, $"{UpscaleMediaSourceProvider.MediaSourceIdPrefix}{itemId:N}"); // ignored
        Assert.Equal("orig-source-123", mgr.GetOriginalMediaSource(userId, itemId));

        var pending = new PendingRealtimePlaybackOptions
        {
            UserId = userId,
            ItemId = itemId,
            TargetWidth = 3840,
            TargetHeight = 2160,
            ModelId = "2x_liveaction_span",
            Codec = "hevc_nvenc",
            Precision = "fp16",
            PositionTicks = TimeSpan.FromSeconds(120).Ticks
        };
        mgr.SetPendingPlaybackOptions(pending);
        Assert.NotNull(mgr.PeekPendingPlaybackOptions(itemId));

        var movie = new Movie { Id = itemId, Name = "4K Test" };
        MediaSourceInfo ms = UpscaleMediaSourceProvider.BuildSyntheticMediaSource(
            movie,
            [new MediaStream { Type = MediaStreamType.Video, Width = 1280, Height = 720 }],
            config,
            mgr.PeekPendingPlaybackOptions(itemId));
        Assert.True(ms.SupportsDirectPlay);
        Assert.Equal("AI Upscale (Real-time 2160p)", ms.Name);
        MediaStream video = Assert.Single(ms.MediaStreams, s => s.Type == MediaStreamType.Video);
        Assert.Equal("hevc", video.Codec);
        Assert.Equal(2160, video.Height);

        PendingRealtimePlaybackOptions? consumed = mgr.ConsumePendingPlaybackOptions(itemId);
        Assert.NotNull(consumed);
        Assert.Null(mgr.PeekPendingPlaybackOptions(itemId));

        RealtimeSessionRecord rec = await mgr.StartSessionAsync(
            itemId,
            "/media/movie.mkv",
            userId,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                TargetWidth = consumed!.TargetWidth,
                TargetHeight = consumed.TargetHeight,
                ModelId = consumed.ModelId,
                Codec = consumed.Codec,
                Precision = consumed.Precision,
                PositionTicks = consumed.PositionTicks
            });

        Assert.Equal("hevc_nvenc", rec.Codec);
        Assert.Equal("fp16", rec.Precision);
        Assert.Single(worker.Started);
        Assert.Equal("hevc_nvenc", worker.Started[0].Codec);
        Assert.Equal("fp16", worker.Started[0].Precision);

        // Transitional PlaybackStopped during SwitchGraceUntilUtc must NOT kill the new session
        rec.SwitchGraceUntilUtc = DateTime.UtcNow.AddSeconds(15);
        Assert.Equal(0, await mgr.HandlePlaybackStoppedAsync(itemId, userId));
        Assert.NotNull(mgr.GetActiveSessionForItem(itemId, userId));

        // Natural PlaybackStopped after grace window releases the GPU session cleanly
        rec.SwitchGraceUntilUtc = DateTime.UtcNow.AddSeconds(-1);
        Assert.Equal(1, await mgr.HandlePlaybackStoppedAsync(itemId, userId));
        Assert.Null(mgr.GetActiveSessionForItem(itemId, userId));
    }

    [Theory]
    [InlineData("ass", "ass")]
    [InlineData("ssa", "ass")]
    [InlineData("subrip", "vtt")]
    [InlineData("srt", "vtt")]
    [InlineData("webvtt", "vtt")]
    [InlineData("pgssub", null)]
    [InlineData("dvdsub", null)]
    public void ResolveSubtitleDeliveryFormat_DistinguishesTextAndBitmapSubtitles(string codec, string? expected)
    {
        Assert.Equal(expected, RealtimeSessionManager.ResolveSubtitleDeliveryFormat(codec));
    }

    [Fact]
    public void BuildSyntheticMediaSource_ExposesHlsVersionWithExternalSubtitles()
    {
        var movie = new Movie { Id = Guid.NewGuid(), Name = "Test Movie", RunTimeTicks = TimeSpan.FromMinutes(90).Ticks };
        List<MediaStream> streams =
        [
            new() { Type = MediaStreamType.Video, Width = 854, Height = 480, AverageFrameRate = 24f },
            new() { Type = MediaStreamType.Audio, Codec = "dts", Language = "jpn", Title = "Japanese 5.1", Channels = 6, IsDefault = true },
            new() { Type = MediaStreamType.Audio, Codec = "ac3", Language = "eng", Title = "English 7.1", Channels = 8, IsDefault = false },
            new() { Type = MediaStreamType.Subtitle, Codec = "ass", Language = "eng", Title = "English", IsDefault = true }
        ];

        MediaSourceInfo ms = UpscaleMediaSourceProvider.BuildSyntheticMediaSource(
            movie,
            streams,
            new PluginConfiguration { DefaultTargetHeight = 1080, RealtimeCodec = "h264_nvenc" });

        Assert.StartsWith(UpscaleMediaSourceProvider.MediaSourceIdPrefix, ms.Id);
        Assert.True(ms.RequiresOpening);
        Assert.Equal("hls", ms.Container);
        MediaStream video = Assert.Single(ms.MediaStreams, s => s.Type == MediaStreamType.Video);
        Assert.Equal(1080, video.Height);
        List<MediaStream> audioTracks = ms.MediaStreams.Where(s => s.Type == MediaStreamType.Audio).ToList();
        Assert.Equal(2, audioTracks.Count);
        Assert.Equal("jpn", audioTracks[0].Language);
        Assert.Equal(6, audioTracks[0].Channels);
        Assert.True(audioTracks[0].IsDefault);
        Assert.Equal("eng", audioTracks[1].Language);
        Assert.Equal(6, audioTracks[1].Channels);
        MediaStream sub = Assert.Single(ms.MediaStreams, s => s.Type == MediaStreamType.Subtitle);
        Assert.True(sub.IsExternal);
        Assert.Equal(SubtitleDeliveryMethod.External, sub.DeliveryMethod);
    }

    [Fact]
    public async Task RealtimeSessionManager_StrictlyIsolatesSessionsPerUserAndRejectsEmptyUserId()
    {
        var worker = new StubRealtimeWorker();
        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 2 };
        var mgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid itemId = Guid.NewGuid();
        Guid userA = Guid.NewGuid();
        Guid userB = Guid.NewGuid();

        // Starting a session with Guid.Empty must be rejected
        await Assert.ThrowsAsync<ArgumentException>(() => mgr.StartSessionAsync(
            itemId,
            "/media/movie.mkv",
            Guid.Empty,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest { ItemId = itemId, ModelId = "lanczos_2x" }));

        RealtimeSessionRecord recA = await mgr.StartSessionAsync(
            itemId,
            "/media/movie.mkv",
            userA,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest { ItemId = itemId, ModelId = "lanczos_2x" });

        Assert.Equal(recA.SessionId, mgr.GetActiveSessionForItem(itemId, userA)?.SessionId);
        Assert.Null(mgr.GetActiveSessionForItem(itemId, userB));
        Assert.Null(mgr.GetActiveSessionForItem(itemId, Guid.Empty));

        // User B stopping or firing PlaybackStopped cannot stop User A's session
        recA.SwitchGraceUntilUtc = DateTime.UtcNow.AddSeconds(-1);
        Assert.Equal(0, await mgr.StopSessionsForItemAsync(itemId, userB));
        Assert.Equal(0, await mgr.HandlePlaybackStoppedAsync(itemId, userB));
        Assert.Equal(0, await mgr.StopSessionsForItemAsync(itemId, Guid.Empty));
        Assert.NotNull(mgr.GetActiveSessionForItem(itemId, userA));

        // User A stopping releases their own session
        Assert.Equal(1, await mgr.StopSessionsForItemAsync(itemId, userA));
        Assert.Null(mgr.GetActiveSessionForItem(itemId, userA));
    }

    private class ProxyStub : DispatchProxy
    {
        private Func<MethodInfo, object?[]?, object?> _handler = (_, _) => null;

        public static T Create<T>(Func<MethodInfo, object?[]?, object?> handler) where T : class
        {
            object proxy = Create<T, ProxyStub>();
            ((ProxyStub)proxy)._handler = handler;
            return (T)proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            ArgumentNullException.ThrowIfNull(targetMethod);
            return _handler(targetMethod, args);
        }
    }

    [Fact]
    public async Task TimelinePreservation_ComputesAbsoluteTicksAndSyncsOffsetWatchProgress()
    {
        var worker = new StubRealtimeWorker();
        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 2 };
        var mgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid itemId = Guid.NewGuid();
        var user = new User("viewer", "DefaultAuth", "DefaultReset");
        long runTimeTicks = TimeSpan.FromMinutes(24).Ticks;
        long startTicks = TimeSpan.FromMinutes(14).Ticks;

        // 1. Session-switched stream (JMP / mpv): HLS starts at t=0 relative to StartSeconds
        RealtimeSessionRecord jmpSession = await mgr.StartSessionAsync(
            itemId,
            "/media/anime/ep1.mkv",
            user.Id,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                ModelId = "lanczos_2x",
                PositionTicks = startTicks,
                RunTimeTicks = runTimeTicks,
                UsesInPlacePlayer = false
            });

        Assert.False(jmpSession.UsesInPlacePlayer);
        Assert.Equal(startTicks, jmpSession.StartPositionTicks);
        Assert.Equal(TimeSpan.FromMinutes(15).Ticks, jmpSession.ComputeAbsolutePositionTicks(TimeSpan.FromMinutes(1).Ticks));
        // Clamped to RunTimeTicks
        Assert.Equal(runTimeTicks, jmpSession.ComputeAbsolutePositionTicks(TimeSpan.FromMinutes(30).Ticks));

        var savedPositions = new List<(long PositionTicks, UserDataSaveReason Reason)>();
        var userData = new UserItemData { Key = itemId.ToString("N") };
        var movie = new Movie { Id = itemId, Name = "Ep 1", RunTimeTicks = runTimeTicks };

        ISessionManager sessionMgrProxy = ProxyStub.Create<ISessionManager>((_, _) => null);
        IUserManager userMgrProxy = ProxyStub.Create<IUserManager>((m, args) =>
            m.Name == nameof(IUserManager.GetUserById) && args?[0] is Guid g && g == user.Id ? user : null);
        IUserDataManager userDataMgrProxy = ProxyStub.Create<IUserDataManager>((m, args) =>
        {
            if (m.Name == nameof(IUserDataManager.GetUserData))
            {
                return userData;
            }

            if (m.Name == nameof(IUserDataManager.UpdatePlayState) && args?.Length == 3 && args[2] is long pos)
            {
                userData.PlaybackPositionTicks = pos;
                return false;
            }

            if (m.Name == nameof(IUserDataManager.SaveUserData) && args?.Length >= 4 && args[3] is UserDataSaveReason reason)
            {
                savedPositions.Add((userData.PlaybackPositionTicks, reason));
                return null;
            }

            return null;
        });

        var listener = new PlaybackLifecycleListener(
            sessionMgrProxy,
            mgr,
            userMgrProxy,
            userDataMgrProxy,
            NullLogger<PlaybackLifecycleListener>.Instance);

        var playState = new PlayerStateInfo { PositionTicks = 0 };
        DateTime now = jmpSession.StartedAtUtc.AddSeconds(2);

        // Late pre-switch progress tick (near 14:00) during SwitchGraceUntilUtc must be ignored (no 14m + 14m double-add!)
        long? ignored = listener.SyncOffsetWatchProgress(
            jmpSession,
            movie,
            user.Id,
            startTicks,
            playState,
            isFinalStop: false,
            now);
        Assert.Null(ignored);
        Assert.Empty(savedPositions);

        // Genuine relative progress from new HLS stream (0:20 elapsed) -> resolves to 14:20 and persists to UserData
        long? synced = listener.SyncOffsetWatchProgress(
            jmpSession,
            movie,
            user.Id,
            TimeSpan.FromSeconds(20).Ticks,
            playState,
            isFinalStop: false,
            now.AddSeconds(18));
        long expected1420 = startTicks + TimeSpan.FromSeconds(20).Ticks;
        Assert.Equal(expected1420, synced);
        Assert.Equal(expected1420, playState.PositionTicks);
        Assert.Equal(expected1420, jmpSession.LastReportedAbsoluteTicks);
        Assert.Single(savedPositions);
        Assert.Equal((expected1420, UserDataSaveReason.PlaybackProgress), savedPositions[0]);

        // Final stop at 2:00 elapsed -> resolves to 16:00 and persists immediately with PlaybackFinished
        long? finalPos = listener.SyncOffsetWatchProgress(
            jmpSession,
            movie,
            user.Id,
            TimeSpan.FromMinutes(2).Ticks,
            playState,
            isFinalStop: true,
            now.AddSeconds(120));
        long expected1600 = startTicks + TimeSpan.FromMinutes(2).Ticks;
        Assert.Equal(expected1600, finalPos);
        Assert.Equal(2, savedPositions.Count);
        Assert.Equal((expected1600, UserDataSaveReason.PlaybackFinished), savedPositions[1]);

        // 2. In-place MSE session (Jellyfin Web): video.currentTime is already timeline-aligned via timestampOffset
        RealtimeSessionRecord webSession = await mgr.StartSessionAsync(
            Guid.NewGuid(),
            "/media/anime/ep2.mkv",
            user.Id,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = Guid.NewGuid(),
                ModelId = "lanczos_2x",
                PositionTicks = startTicks,
                RunTimeTicks = runTimeTicks,
                UsesInPlacePlayer = true
            });

        Assert.True(webSession.UsesInPlacePlayer);
        // Must NOT add startTicks a second time for in-place sessions
        long webReported = TimeSpan.FromMinutes(15).Ticks;
        Assert.Equal(webReported, webSession.ComputeAbsolutePositionTicks(webReported));

        // Seeking updates StartSeconds and resets relative offset cleanly
        RealtimeSessionRecord? sought = await mgr.SeekSessionAsync(webSession.SessionId, 300.0);
        Assert.NotNull(sought);
        Assert.Equal(300.0, sought!.StartSeconds);
        Assert.Equal(TimeSpan.FromSeconds(300).Ticks, sought.LastReportedAbsoluteTicks);
        Assert.Equal(0, sought.LastReportedRelativeTicks);
    }

    [Fact]
    public async Task AnimationRealtimeFrameMode_AppliesOnlyToAnimationUnlessExplicitlyOverridden()
    {
        Assert.Equal("every_2nd", RealtimeSessionManager.ResolveRealtimeDedupMode(null, "every_2nd", isAnimation: true));
        Assert.Equal("auto", RealtimeSessionManager.ResolveRealtimeDedupMode(null, "every_2nd", isAnimation: false));
        Assert.Equal("every_3rd", RealtimeSessionManager.ResolveRealtimeDedupMode("every_3rd", "every_2nd", isAnimation: false));
        Assert.Equal("auto", RealtimeSessionManager.ResolveRealtimeDedupMode("bogus_mode", "invalid", isAnimation: true));

        var worker = new StubRealtimeWorker();
        var config = new PluginConfiguration
        {
            RealtimeEnabled = true,
            MaxRealtimeSessions = 4,
            AnimationRealtimeFrameMode = "every_2nd"
        };
        var mgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        var animeMeta = new ContentMetadataSnapshot { Genres = ["Animation"], Studios = ["Wit Studio"] };
        var liveMeta = new ContentMetadataSnapshot { Genres = ["Documentary"] };
        var source = new SourceVideoMetrics { Width = 1920, Height = 1080, Fps = 24.0 };

        RealtimeSessionRecord animeRec = await mgr.StartSessionAsync(
            Guid.NewGuid(),
            "/media/anime/ep1.mkv",
            Guid.NewGuid(),
            animeMeta,
            source,
            new StartRealtimeUpscaleRequest { ModelId = "lanczos_2x" });

        RealtimeSessionRecord liveRec = await mgr.StartSessionAsync(
            Guid.NewGuid(),
            "/media/movies/doc.mkv",
            Guid.NewGuid(),
            liveMeta,
            source,
            new StartRealtimeUpscaleRequest { ModelId = "lanczos_2x" });

        RealtimeSessionRecord overrideRec = await mgr.StartSessionAsync(
            Guid.NewGuid(),
            "/media/anime/ep2.mkv",
            Guid.NewGuid(),
            animeMeta,
            source,
            new StartRealtimeUpscaleRequest { ModelId = "lanczos_2x", DedupMode = "every_3rd" });

        Assert.Equal("every_2nd", animeRec.DedupMode);
        Assert.Equal("every_2nd", worker.Started[0].DedupMode);
        Assert.Equal("auto", liveRec.DedupMode);
        Assert.Equal("auto", worker.Started[1].DedupMode);
        Assert.Equal("every_3rd", overrideRec.DedupMode);
        Assert.Equal("every_3rd", worker.Started[2].DedupMode);
    }

    [Fact]
    public void ResolvePreferredCodec_AndStreamMappings_SupportSeamlessWebOverlayAndTrackSwitching()
    {
        // Browser supporting only H.264 MSE automatically receives h264_nvenc even when server default is hevc_nvenc
        Assert.Equal(
            "h264_nvenc",
            RealtimeSessionManager.ResolvePreferredCodec(null, "hevc_nvenc", ["h264_nvenc"]));
        // Browser supporting HEVC keeps hevc_nvenc
        Assert.Equal(
            "hevc_nvenc",
            RealtimeSessionManager.ResolvePreferredCodec(null, "hevc_nvenc", ["h264_nvenc", "hevc_nvenc"]));
        // Non-overlay / native clients (no SupportedCodecs filter) keep configured/requested codec
        Assert.Equal(
            "av1_nvenc",
            RealtimeSessionManager.ResolvePreferredCodec("av1_nvenc", "hevc_nvenc", null));

        List<MediaStream> streams =
        [
            new() { Index = 0, Type = MediaStreamType.Video, Codec = "h264" },
            new() { Index = 1, Type = MediaStreamType.Audio, Codec = "aac", Language = "jpn" },
            new() { Index = 2, Type = MediaStreamType.Audio, Codec = "aac", Language = "eng" },
            new() { Index = 3, Type = MediaStreamType.Subtitle, Codec = "ass", Language = "eng" },
            new() { Index = 4, Type = MediaStreamType.Subtitle, Codec = "pgssub", Language = "eng" },
            new() { Index = 5, Type = MediaStreamType.Subtitle, Codec = "dvdsub", Language = "deu" }
        ];

        var (audioOrd, burnOrd, burnedIdx, bitmapList) =
            RealtimeSessionManager.ResolveStreamMappings(streams, audioStreamIndex: 2, subtitleStreamIndex: 3);
        Assert.Equal(1, audioOrd);
        Assert.Null(burnOrd);
        Assert.Null(burnedIdx);
        Assert.Equal([4, 5], bitmapList);

        var (audioOrd2, burnOrd2, burnedIdx2, _) =
            RealtimeSessionManager.ResolveStreamMappings(streams, audioStreamIndex: 1, subtitleStreamIndex: 5);
        Assert.Equal(0, audioOrd2);
        Assert.Equal(2, burnOrd2); // 0=ass(idx3), 1=pgssub(idx4), 2=dvdsub(idx5)
        Assert.Equal(5, burnedIdx2);
    }

    [Fact]
    public void LanguageSwitchTimeline_PreventsSubtitleDoubleShiftAndProgressDoubleCount()
    {
        // Case 1: Stream started at 5:00 (300s), user switched language after 45s (client sent StartTimeTicks=45s)
        var rec = new RealtimeSessionRecord
        {
            SessionId = "rt-lang-1",
            StartSeconds = 345.0,
            ClientStartTimeTicks = TimeSpan.FromSeconds(45).Ticks,
            RunTimeTicks = TimeSpan.FromMinutes(24).Ticks,
            StreamToken = "tok"
        };

        // Server-only offset is 300s (NOT 345s), so GetRealtimeSubtitles shifts by 300s and client shifts by 45s -> exact 345s sync!
        Assert.Equal(TimeSpan.FromSeconds(300).Ticks, rec.ServerOnlyOffsetTicks);
        Assert.Contains("StartTimeTicks=450000000", rec.GetTranscodingUrl(), StringComparison.Ordinal);
        // Client progress reporting 55s (45s client offset + 10s elapsed) resolves to 355s (NOT 345 + 55 = 400s!)
        Assert.Equal(
            TimeSpan.FromSeconds(355).Ticks,
            rec.ComputeAbsolutePositionTicks(TimeSpan.FromSeconds(55).Ticks));

        // Case 2: Stream started at 0:00, language switched at 2:00 (120s) -> ServerOnlyOffsetTicks = 0 (unshifted subs!)
        var recFromZero = new RealtimeSessionRecord
        {
            SessionId = "rt-lang-2",
            StartSeconds = 120.0,
            ClientStartTimeTicks = TimeSpan.FromSeconds(120).Ticks,
            RunTimeTicks = TimeSpan.FromMinutes(24).Ticks,
            StreamToken = "tok"
        };
        Assert.Equal(0L, recFromZero.ServerOnlyOffsetTicks);
        Assert.Equal(
            TimeSpan.FromSeconds(135).Ticks,
            recFromZero.ComputeAbsolutePositionTicks(TimeSpan.FromSeconds(135).Ticks));

        // Case 3: Virtual-VOD session always has ServerOnlyOffsetTicks == 0 and reports absolute position directly
        var recVod = new RealtimeSessionRecord
        {
            SessionId = "rt-vod-1",
            StartSeconds = 600.0,
            UsesVodTimeline = true,
            RunTimeTicks = TimeSpan.FromMinutes(24).Ticks,
            StreamToken = "tok"
        };
        Assert.Equal(0L, recVod.ServerOnlyOffsetTicks);
        Assert.Equal(
            TimeSpan.FromSeconds(615).Ticks,
            recVod.ComputeAbsolutePositionTicks(TimeSpan.FromSeconds(615).Ticks));
        Assert.DoesNotContain("StartTimeTicks=", recVod.GetTranscodingUrl("ps-1", "dev-1"), StringComparison.OrdinalIgnoreCase);
        Assert.Contains("PlaySessionId=ps-1", recVod.GetTranscodingUrl("ps-1", "dev-1"), StringComparison.Ordinal);
        Assert.Contains("DeviceId=dev-1", recVod.GetTranscodingUrl("ps-1", "dev-1"), StringComparison.Ordinal);
    }

    [Fact]
    public async Task PlaySessionCorrelation_DeviceIsolation_TrackSwitchSurvival_AndOrphanReaping()
    {
        var worker = new StubRealtimeWorker();
        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 4 };
        var mgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid userId = Guid.NewGuid();
        Guid itemId = Guid.NewGuid();
        var source = new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0 };

        // Start session for Device A with superseded pre-switch PlaySessionId
        RealtimeSessionRecord recA = await mgr.StartSessionAsync(
            itemId,
            "/media/show/ep1.mkv",
            userId,
            new ContentMetadataSnapshot(),
            source,
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                ModelId = "lanczos_2x",
                DeviceId = "dev-a",
                Mode = RealtimeSessionMode.SessionSwitch,
                SupersededPlaySessionId = "ps-old"
            });

        // Start independent session for Device B on same item
        RealtimeSessionRecord recB = await mgr.StartSessionAsync(
            itemId,
            "/media/show/ep1.mkv",
            userId,
            new ContentMetadataSnapshot(),
            source,
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                ModelId = "lanczos_2x",
                DeviceId = "dev-b",
                Mode = RealtimeSessionMode.WebOverlay,
                UsesInPlacePlayer = true
            });

        // Device B is isolated from Device A lookup
        Assert.Equal(recA.SessionId, mgr.GetActiveSessionForItem(itemId, userId, "dev-a")?.SessionId);
        Assert.Equal(recB.SessionId, mgr.GetActiveSessionForItem(itemId, userId, "dev-b")?.SessionId);

        // Superseded PlaySessionId stop is ignored exactly once; new PlaySessionId binds and stops immediately
        int ignored = await mgr.HandlePlaybackStoppedAsync(itemId, userId, "dev-a", "ps-old", playedToCompletion: false);
        Assert.Equal(0, ignored);
        Assert.NotNull(mgr.GetSession(recA.SessionId));

        await mgr.OnPlaybackStartedAsync(userId, "dev-a", itemId, "ps-new");
        Assert.Equal("ps-new", mgr.GetSession(recA.SessionId)?.BoundPlaySessionId);
        int stoppedA = await mgr.HandlePlaybackStoppedAsync(itemId, userId, "dev-a", "ps-new", playedToCompletion: false);
        Assert.Equal(1, stoppedA);
        Assert.Null(mgr.GetSession(recA.SessionId));
        Assert.NotNull(mgr.GetSession(recB.SessionId));

        // WebOverlay survives stop ONLY during explicit MarkTrackSwitchPending window and confirms via OnPlaybackStarted
        mgr.MarkTrackSwitchPending(userId, "dev-b", itemId, TimeSpan.FromSeconds(5));
        int keptB = await mgr.HandlePlaybackStoppedAsync(itemId, userId, "dev-b", "ps-b1", playedToCompletion: false);
        Assert.Equal(0, keptB);
        await mgr.OnPlaybackStartedAsync(userId, "dev-b", itemId, "ps-b2");
        Assert.Equal(RealtimeSessionState.Active, mgr.GetSession(recB.SessionId)?.State);
        // Without pending window, WebOverlay stops immediately (no LastAccessUtc veto!)
        recB.LastAccessUtc = DateTime.UtcNow;
        int stoppedB = await mgr.HandlePlaybackStoppedAsync(itemId, userId, "dev-b", "ps-b2", playedToCompletion: false);
        Assert.Equal(1, stoppedB);
        Assert.Null(mgr.GetSession(recB.SessionId));

        // CancelProvisioning increments owner slot generation and cancels linked token
        OwnerSlot slot = mgr.GetOrCreateOwnerSlot(new PlaybackOwnerKey(userId, "dev-c", itemId));
        long genBefore = slot.CurrentGeneration;
        using CancellationTokenSource provCts = slot.BeginProvisioningCts(CancellationToken.None);
        mgr.CancelProvisioning(userId, "dev-c", itemId);
        Assert.True(provCts.IsCancellationRequested);
        Assert.True(slot.CurrentGeneration > genBefore);
        slot.EndProvisioningCts(provCts);

        // ResolveDefaultAudioStreamIndex prefers IsDefault audio, falling back to first audio stream
        List<MediaStream> streams =
        [
            new() { Index = 0, Type = MediaStreamType.Video, Codec = "h264" },
            new() { Index = 1, Type = MediaStreamType.Audio, Codec = "aac", IsDefault = false },
            new() { Index = 2, Type = MediaStreamType.Audio, Codec = "aac", IsDefault = true }
        ];
        Assert.Equal(2, RealtimeSessionManager.ResolveDefaultAudioStreamIndex(streams, requestedAudioIndex: null));
        Assert.Equal(1, RealtimeSessionManager.ResolveDefaultAudioStreamIndex(streams, requestedAudioIndex: 1));

        // ReapOrphanedSessionsAsync reaps sessions whose attach deadline expired or heartbeat went stale
        RealtimeSessionRecord orphan = await mgr.StartSessionAsync(
            itemId,
            "/media/show/ep2.mkv",
            userId,
            new ContentMetadataSnapshot(),
            source,
            new StartRealtimeUpscaleRequest { ItemId = itemId, ModelId = "lanczos_2x", DeviceId = "dev-orphan" });
        orphan.State = RealtimeSessionState.AwaitingSwitchAttach;
        orphan.AttachDeadlineUtc = DateTime.UtcNow.AddSeconds(-10);
        int reaped = await mgr.ReapOrphanedSessionsAsync([]);
        Assert.Equal(1, reaped);
        Assert.Null(mgr.GetSession(orphan.SessionId));
    }
}
