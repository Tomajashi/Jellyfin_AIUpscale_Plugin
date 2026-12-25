using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Model.Tasks;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Jellyfin scheduled task pruning expired chunk cache directories for completed or cancelled jobs.
/// </summary>
public sealed class CacheCleanupTask : IScheduledTask
{
    private readonly JobStore _store;
    private readonly IWorkerClient _worker;
    private readonly ILogger<CacheCleanupTask> _logger;

    public CacheCleanupTask(
        JobStore store,
        IWorkerClient worker,
        ILogger<CacheCleanupTask> logger)
    {
        _store = store;
        _worker = worker;
        _logger = logger;
    }

    /// <inheritdoc />
    public string Name => "Clean AI Upscale Cache";

    /// <inheritdoc />
    public string Key => "AIUpscaleCacheCleanup";

    /// <inheritdoc />
    public string Description =>
        "Removes expired chunk cache directories for completed or cancelled pre-upscaling jobs beyond the configured retention period.";

    /// <inheritdoc />
    public string Category => "AI Upscale";

    /// <inheritdoc />
    public async Task ExecuteAsync(IProgress<double> progress, CancellationToken cancellationToken)
    {
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        int retentionDays = Math.Max(0, config.CacheRetentionDays);
        DateTime cutoff = DateTime.UtcNow.AddDays(-retentionDays);

        List<UpscaleJob> expired = _store.GetAll()
            .Where(j => j.IsTerminal && (j.CompletedAtUtc ?? j.UpdatedAtUtc) <= cutoff)
            .ToList();

        if (expired.Count == 0)
        {
            progress.Report(100);
            return;
        }

        for (int i = 0; i < expired.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            UpscaleJob job = expired[i];
            try
            {
                if (!JobManager.IsValidJobId(job.Id))
                {
                    _logger.LogWarning("Skipping cache cleanup for job with invalid ID '{JobId}'.", job.Id);
                    continue;
                }

                await _worker.CancelBatchJobAsync(job.Id, deleteCache: true, cancellationToken).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(config.CacheFolder))
                {
                    string cacheRoot = Path.GetFullPath(config.CacheFolder)
                        .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                    string localJobCache = Path.GetFullPath(Path.Combine(cacheRoot, job.Id));
                    string expectedPrefix = cacheRoot + Path.DirectorySeparatorChar;
                    if (!localJobCache.StartsWith(expectedPrefix, StringComparison.OrdinalIgnoreCase))
                    {
                        _logger.LogWarning(
                            "Refusing to delete cache path '{Path}' outside configured CacheFolder '{Root}'.",
                            localJobCache,
                            cacheRoot);
                        continue;
                    }

                    if (Directory.Exists(localJobCache))
                    {
                        Directory.Delete(localJobCache, recursive: true);
                    }
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to clean cache for expired upscale job {JobId}.", job.Id);
            }

            progress.Report(((i + 1) * 100.0) / expired.Count);
        }
    }

    /// <inheritdoc />
    public IEnumerable<TaskTriggerInfo> GetDefaultTriggers() =>
    [
        new TaskTriggerInfo
        {
            Type = TaskTriggerInfoType.DailyTrigger,
            TimeOfDayTicks = TimeSpan.FromHours(4).Ticks
        }
    ];
}
