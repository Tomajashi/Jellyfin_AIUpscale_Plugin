using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.Worker;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class LibraryWatchServiceTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"aiupscale_watch_{Guid.NewGuid():N}");

    private sealed class NoopWorker : IWorkerClient
    {
        public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken ct = default) => Task.FromResult(new WorkerHealthResponse { Status = "ok" });
        public Task<bool> IsHealthyAsync(CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(bool probeEncoders = false, CancellationToken ct = default) => Task.FromResult(new WorkerGpuStatusResponse());
        public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerModelStatus>());
        public Task InstallModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task DeleteModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task BuildEngineAsync(string modelId, int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.CompletedTask;
        public Task<WorkerBenchmarkResult> BenchmarkModelAsync(string modelId, string inputProfile = "720p", int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.FromResult(new WorkerBenchmarkResult());
        public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerBenchmarkResult>());
        public Task<WorkerJobManifest> SubmitBatchJobAsync(WorkerCreateJobRequest request, CancellationToken ct = default) => Task.FromResult(new WorkerJobManifest { JobId = request.JobId });
        public Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerJobManifest>());
        public Task<WorkerJobManifest?> GetBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> PauseBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> ResumeBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<bool> CancelBatchJobAsync(string jobId, bool deleteCache = false, CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(string videoPath, int numSamples = 8, CancellationToken ct = default) => Task.FromResult(new WorkerVisualClassificationResult());
        public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(WorkerStartSessionRequest request, CancellationToken ct = default) => Task.FromResult(new WorkerRealtimeSessionInfo());
        public Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(string sessionId, double positionSeconds, CancellationToken ct = default) => Task.FromResult<WorkerRealtimeSessionInfo?>(null);
        public Task<bool> StopRealtimeSessionAsync(string sessionId, CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(string sessionId, string filename, CancellationToken ct = default) => Task.FromResult<WorkerStreamAsset?>(null);
    }

    [Fact]
    public void EvaluateItemAdded_QueuesMatchingLowResVideoAndSkipsAiOutputsAndHighRes()
    {
        var config = new PluginConfiguration
        {
            LibraryWatchRules =
            [
                new LibraryWatchRule
                {
                    LibraryName = "Anime",
                    Enabled = true,
                    MaxSourceHeight = 720,
                    TargetHeight = 1080,
                    ModelId = "lanczos_2x"
                }
            ]
        };

        var store = new JobStore(Path.Combine(_tempDir, "watch.db"));
        var jobManager = new JobManager(
            store,
            new NoopWorker(),
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        var watchService = new LibraryWatchService(
            libraryManager: null,
            jobManager,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<LibraryWatchService>.Instance);

        Guid ep1Id = Guid.NewGuid();
        UpscaleJob? queued = watchService.EvaluateItemAdded(new MediaScanCandidate
        {
            ItemId = ep1Id,
            Name = "Episode 1",
            LibraryName = "Anime",
            Path = "/media/anime/Show/S01E01.mkv",
            Width = 1280,
            Height = 720
        });
        Assert.NotNull(queued);
        Assert.Equal(1080, queued!.TargetHeight);
        Assert.False(queued.BypassScheduleWindow);

        // Duplicate item is skipped
        Assert.Null(watchService.EvaluateItemAdded(new MediaScanCandidate
        {
            ItemId = ep1Id,
            Name = "Episode 1",
            LibraryName = "Anime",
            Path = "/media/anime/Show/S01E01.mkv",
            Width = 1280,
            Height = 720
        }));

        // Existing AI upscaled output is skipped
        Assert.Null(watchService.EvaluateItemAdded(new MediaScanCandidate
        {
            ItemId = Guid.NewGuid(),
            Name = "Episode 1 - AI 1080p",
            LibraryName = "Anime",
            Path = "/media/anime/Show/S01E01 - AI 1080p.mkv",
            Width = 1280,
            Height = 720
        }));

        // High-res 1080p item exceeds MaxSourceHeight (720) and is skipped
        Assert.Null(watchService.EvaluateItemAdded(new MediaScanCandidate
        {
            ItemId = Guid.NewGuid(),
            Name = "Episode 2",
            LibraryName = "Anime",
            Path = "/media/anime/Show/S01E02.mkv",
            Width = 1920,
            Height = 1080
        }));

        // Unmatched library is skipped
        Assert.Null(watchService.EvaluateItemAdded(new MediaScanCandidate
        {
            ItemId = Guid.NewGuid(),
            Name = "Movie",
            LibraryName = "Movies",
            Path = "/media/movies/Classic.mkv",
            Width = 720,
            Height = 480
        }));
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
            {
                Directory.Delete(_tempDir, recursive: true);
            }
        }
        catch
        {
            // Ignore temp cleanup locks
        }
    }
}
