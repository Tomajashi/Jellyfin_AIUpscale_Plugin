using MediaBrowser.Model.Tasks;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Shared abstract base class for AI Upscale Jellyfin scheduled tasks.
/// </summary>
public abstract class AIUpscaleScheduledTaskBase : IScheduledTask
{
    /// <inheritdoc />
    public abstract string Name { get; }

    /// <inheritdoc />
    public abstract string Key { get; }

    /// <inheritdoc />
    public abstract string Description { get; }

    /// <inheritdoc />
    public string Category => "AI Upscale";

    /// <inheritdoc />
    public async Task ExecuteAsync(IProgress<double> progress, CancellationToken cancellationToken)
    {
        await ExecuteTaskAsync(progress, cancellationToken).ConfigureAwait(false);
        progress.Report(100);
    }

    /// <inheritdoc />
    public abstract IEnumerable<TaskTriggerInfo> GetDefaultTriggers();

    /// <summary>
    /// Executes the task work; final 100% progress is reported automatically on completion.
    /// </summary>
    protected abstract Task ExecuteTaskAsync(IProgress<double> progress, CancellationToken cancellationToken);
}
