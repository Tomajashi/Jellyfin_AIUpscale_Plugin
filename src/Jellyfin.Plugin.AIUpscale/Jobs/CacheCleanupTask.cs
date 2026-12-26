using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Model.Tasks;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Jellyfin scheduled task pruning expired chunk cache directories on the worker once per job
/// and pruning stale terminal job rows from SQLite.
/// </summary>
public sealed class CacheCleanupTask : IScheduledTask
{
    private readonly JobStore _store;
    private readonly IWorkerClient _worker;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<CacheCleanupTask> _logger;

    public CacheCleanupTask(
        JobStore store,
        IWorkerClient worker,
        ILogger<CacheCleanupTask> logger)
        : this(
            store,
            worker,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger)
    {
    }

    internal CacheCleanupTask(
        JobStore store,
        IWorkerClient worker,
        Func<PluginConfiguration> configProvider,
        ILogger<CacheCleanupTask> logger)
    {
        _store = store;
        _worker = worker;
        _configProvider = configProvider;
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
        PluginConfiguration config = _configProvider();
        int retentionDays = Math.Max(0, config.CacheRetentionDays);
        DateTime now = DateTime.UtcNow;
        DateTime cutoff = now.AddDays(-retentionDays);

        List<UpscaleJob> expired = _store.GetAll()
            .Where(j => j.IsTerminal && !j.CacheCleaned && (j.CompletedAtUtc ?? j.UpdatedAtUtc) <= cutoff)
            .ToList();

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

                await _worker.CancelBatchJobAsync(job.Id, deleteCache: true, job.WorkerUrl, cancellationToken).ConfigureAwait(false);
                _store.MarkCacheCleaned(job.Id);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to clean cache for expired upscale job {JobId}.", job.Id);
            }

            progress.Report(((i + 1) * 95.0) / Math.Max(1, expired.Count));
        }

        int pruneDays = Math.Max(30, retentionDays * 4);
        int pruned = _store.PruneTerminalJobsOlderThan(now.AddDays(-pruneDays));
        if (pruned > 0)
        {
            _logger.LogInformation("Pruned {Count} terminal AI upscale job record(s) older than {Days} days.", pruned, pruneDays);
        }

        progress.Report(100);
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
