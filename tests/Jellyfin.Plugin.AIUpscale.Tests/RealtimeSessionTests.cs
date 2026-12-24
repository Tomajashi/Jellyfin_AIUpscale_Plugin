using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.MediaSources;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Model.Dlna;
using MediaBrowser.Model.Dto;
using MediaBrowser.Model.Entities;
using Microsoft.Extensions.Logging.Abstractions;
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
        Assert.Equal($"/AIUpscale/Stream/{s1.SessionId}/index.m3u8", s1.PlaylistUrl);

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

        // Stop releases session slot
        Assert.True(await mgr.StopSessionAsync(s1.SessionId));
        Assert.Contains(s1.SessionId, worker.Stopped);
        Assert.Empty(mgr.GetActiveSessions());
    }

    [Fact]
    public void BuildSyntheticMediaSource_ExposesHlsVersionWithExternalSubtitles()
    {
        var movie = new Movie { Id = Guid.NewGuid(), Name = "Test Movie", RunTimeTicks = TimeSpan.FromMinutes(90).Ticks };
        List<MediaStream> streams =
        [
            new() { Type = MediaStreamType.Video, Width = 854, Height = 480, AverageFrameRate = 24f },
            new() { Type = MediaStreamType.Audio, Codec = "dts", Language = "jpn", Channels = 6 },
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
        MediaStream sub = Assert.Single(ms.MediaStreams, s => s.Type == MediaStreamType.Subtitle);
        Assert.True(sub.IsExternal);
        Assert.Equal(SubtitleDeliveryMethod.External, sub.DeliveryMethod);
    }
}
