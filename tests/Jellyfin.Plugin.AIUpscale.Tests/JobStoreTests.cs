using Jellyfin.Plugin.AIUpscale.Jobs;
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
