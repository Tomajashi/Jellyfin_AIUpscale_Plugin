using MediaBrowser.Model.Tasks;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Jellyfin scheduled task that reconciles pre-upscaling jobs with the Docker worker,
/// resumes interrupted work after server restarts, and refreshes libraries on completion.
/// </summary>
public sealed class ProcessQueueTask : IScheduledTask
{
    private readonly JobManager _jobManager;

    public ProcessQueueTask(JobManager jobManager)
    {
        _jobManager = jobManager;
    }

    /// <inheritdoc />
    public string Name => "Process AI Upscale Queue";

    /// <inheritdoc />
    public string Key => "AIUpscaleProcessQueue";

    /// <inheritdoc />
    public string Description =>
        "Synchronizes active pre-upscaling jobs with the Docker GPU worker, resumes interrupted jobs after restarts, and refreshes Jellyfin versions on completion.";

    /// <inheritdoc />
    public string Category => "AI Upscale";

    /// <inheritdoc />
    public async Task ExecuteAsync(IProgress<double> progress, CancellationToken cancellationToken)
    {
        progress.Report(10);
        await _jobManager.ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
        progress.Report(100);
    }

    /// <inheritdoc />
    public IEnumerable<TaskTriggerInfo> GetDefaultTriggers() =>
    [
        new TaskTriggerInfo
        {
            Type = TaskTriggerInfoType.StartupTrigger
        },
        new TaskTriggerInfo
        {
            Type = TaskTriggerInfoType.IntervalTrigger,
            IntervalTicks = TimeSpan.FromMinutes(1).Ticks
        }
    ];
}
