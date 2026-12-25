using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Worker;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class JobStoreTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"aiupscale_tests_{Guid.NewGuid():N}");

    [Fact]
    public void JobStore_PersistsAndUpdatesJobsAcrossInstances()
    {
        string dbPath = Path.Combine(_tempDir, "jobs.db");
        var store1 = new JobStore(dbPath);

        var job = new UpscaleJob
        {
            Id = "job-persist-1",
            ItemId = Guid.NewGuid(),
            ItemName = "Spirited Away",
            RequestedByUserId = Guid.NewGuid(),
            SourcePath = "/media/Spirited Away.mkv",
            OutputPath = "/media/Spirited Away - AI 2160p.mkv",
            ModelId = "2x_animejanai_v2_span",
            TargetHeight = 2160,
            State = UpscaleJobState.Processing,
            ProgressPercent = 42.5,
            CompletedChunks = 3,
            TotalChunks = 7
        };

        store1.Upsert(job);

        // New JobStore pointing to same SQLite file simulates a Jellyfin server restart
        var store2 = new JobStore(dbPath);
        UpscaleJob? loaded = store2.GetById("job-persist-1");
        Assert.NotNull(loaded);
        Assert.Equal("Spirited Away", loaded!.ItemName);
        Assert.Equal(UpscaleJobState.Processing, loaded.State);
        Assert.Equal(42.5, loaded.ProgressPercent);
        Assert.Equal(3, loaded.CompletedChunks);

        loaded.State = UpscaleJobState.Completed;
        loaded.ProgressPercent = 100.0;
        loaded.LibraryRefreshed = true;
        store2.Upsert(loaded);

        UpscaleJob? reloaded = store2.GetById("job-persist-1");
        Assert.Equal(UpscaleJobState.Completed, reloaded!.State);
        Assert.True(reloaded.LibraryRefreshed);
    }

    private sealed class CleanupSpyWorker : IWorkerClient
    {
        public List<string> DeletedCacheJobIds { get; } = [];

        public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken ct = default) => Task.FromResult(new WorkerHealthResponse());
        public Task<bool> IsHealthyAsync(CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(bool probeEncoders = false, CancellationToken ct = default) => Task.FromResult(new WorkerGpuStatusResponse());
        public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerModelStatus>());
        public Task InstallModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task DeleteModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task BuildEngineAsync(string modelId, int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.CompletedTask;
        public Task<WorkerBenchmarkResult> BenchmarkModelAsync(string modelId, string inputProfile = "720p", int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.FromResult(new WorkerBenchmarkResult());
        public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerBenchmarkResult>());
        public Task<WorkerJobManifest> SubmitBatchJobAsync(WorkerCreateJobRequest request, CancellationToken ct = default) => Task.FromResult(new WorkerJobManifest());
        public Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerJobManifest>());
        public Task<WorkerJobManifest?> GetBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> PauseBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> ResumeBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);

        public Task<bool> CancelBatchJobAsync(string jobId, bool deleteCache = false, CancellationToken ct = default)
        {
            if (deleteCache)
            {
                DeletedCacheJobIds.Add(jobId);
            }

            return Task.FromResult(true);
        }

        public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(string videoPath, int numSamples = 8, CancellationToken ct = default) => Task.FromResult(new WorkerVisualClassificationResult());
        public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(WorkerStartSessionRequest request, CancellationToken ct = default) => Task.FromResult(new WorkerRealtimeSessionInfo());
        public Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(string sessionId, double positionSeconds, CancellationToken ct = default) => Task.FromResult<WorkerRealtimeSessionInfo?>(null);
        public Task<bool> StopRealtimeSessionAsync(string sessionId, CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(string sessionId, string filename, CancellationToken ct = default) => Task.FromResult<WorkerStreamAsset?>(null);
    }

    [Fact]
    public async Task JobStore_MigratesLegacyTableAndCacheCleanupTaskDeletesEachJobOnceAndPrunesOldRows()
    {
        Directory.CreateDirectory(_tempDir);
        string dbPath = Path.Combine(_tempDir, "legacy_migrate.db");

        // Create legacy schema WITHOUT cache_cleaned column to verify ALTER TABLE migration.
        using (var conn = new SqliteConnection($"Data Source={dbPath}"))
        {
            conn.Open();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = """
                CREATE TABLE upscale_jobs (
                    id TEXT PRIMARY KEY,
                    item_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    requested_by_user_id TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    output_path TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    precision TEXT NOT NULL,
                    target_height INTEGER NOT NULL,
                    target_width INTEGER NULL,
                    codec TEXT NOT NULL,
                    cq INTEGER NOT NULL,
                    preset TEXT NOT NULL,
                    chunk_seconds INTEGER NOT NULL,
                    gpu_index INTEGER NOT NULL,
                    state INTEGER NOT NULL,
                    progress_percent REAL NOT NULL,
                    completed_chunks INTEGER NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    avg_fps REAL NOT NULL,
                    eta_seconds REAL NULL,
                    error TEXT NULL,
                    library_refreshed INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT NULL
                );
                """;
            cmd.ExecuteNonQuery();
        }

        var store = new JobStore(dbPath);
        store.Upsert(new UpscaleJob
        {
            Id = "expired-recent",
            ItemId = Guid.NewGuid(),
            ItemName = "Recent Expired",
            RequestedByUserId = Guid.NewGuid(),
            SourcePath = "/media/a.mkv",
            OutputPath = "/media/a_ai.mkv",
            State = UpscaleJobState.Completed,
            CompletedAtUtc = DateTime.UtcNow.AddDays(-10)
        });
        store.Upsert(new UpscaleJob
        {
            Id = "expired-ancient",
            ItemId = Guid.NewGuid(),
            ItemName = "Ancient Expired",
            RequestedByUserId = Guid.NewGuid(),
            SourcePath = "/media/b.mkv",
            OutputPath = "/media/b_ai.mkv",
            State = UpscaleJobState.Completed,
            CompletedAtUtc = DateTime.UtcNow.AddDays(-60)
        });

        var worker = new CleanupSpyWorker();
        var config = new PluginConfiguration { CacheRetentionDays = 7 };
        var task = new CacheCleanupTask(store, worker, () => config, NullLogger<CacheCleanupTask>.Instance);

        await task.ExecuteAsync(new Progress<double>(), CancellationToken.None);

        Assert.Equal(2, worker.DeletedCacheJobIds.Count);
        Assert.True(store.GetById("expired-recent")!.CacheCleaned);
        // Ancient (> 30 days) terminal job row pruned after cache cleanup
        Assert.Null(store.GetById("expired-ancient"));

        // Second daily execution must NOT re-delete already cleaned job!
        await task.ExecuteAsync(new Progress<double>(), CancellationToken.None);
        Assert.Equal(2, worker.DeletedCacheJobIds.Count);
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
            // Ignore locked SQLite handles on Windows temp cleanup
        }
    }
}
