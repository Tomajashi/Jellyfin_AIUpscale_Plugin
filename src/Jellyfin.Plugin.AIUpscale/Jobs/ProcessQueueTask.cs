using MediaBrowser.Model.Tasks;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Jellyfin scheduled task that reconciles pre-upscaling jobs with the Docker worker,
/// resumes interrupted work after server restarts, and refreshes libraries on completion.
/// </summary>
public sealed class ProcessQueueTask : AIUpscaleScheduledTaskBase
{
    private readonly JobManager _jobManager;

    public ProcessQueueTask(JobManager jobManager)
    {
        _jobManager = jobManager;
    }

    /// <inheritdoc />
    public override string Name => "Process AI Upscale Queue";

    /// <inheritdoc />
    public override string Key => "AIUpscaleProcessQueue";

    /// <inheritdoc />
    public override string Description =>
        "Synchronizes active pre-upscaling jobs with the Docker GPU worker, resumes interrupted jobs after restarts, and refreshes Jellyfin versions on completion.";

    /// <inheritdoc />
    protected override async Task ExecuteTaskAsync(IProgress<double> progress, CancellationToken cancellationToken)
    {
        progress.Report(10);
        await _jobManager.ReconcileAndDispatchAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public override IEnumerable<TaskTriggerInfo> GetDefaultTriggers() =>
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
