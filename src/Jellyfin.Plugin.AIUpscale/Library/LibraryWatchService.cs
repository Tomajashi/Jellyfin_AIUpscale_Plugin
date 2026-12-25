using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Entities.TV;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Entities;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Library;

/// <summary>
/// Hosted service that subscribes to <see cref="ILibraryManager.ItemAdded"/> and automatically
/// enqueues matching low-resolution videos according to configured <see cref="LibraryWatchRule"/>s.
/// Automated jobs default to <see cref="UpscaleJob.BypassScheduleWindow"/> = <c>false</c> so they
/// honor <see cref="BatchScheduleWindow"/> when enabled.
/// </summary>
public sealed class LibraryWatchService : IHostedService
{
    private readonly ILibraryManager? _libraryManager;
    private readonly JobManager _jobManager;
    private readonly ContentClassifier _classifier;
    private readonly ModelRecommender _recommender;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<LibraryWatchService> _logger;

    /// <summary>
    /// Initializes a new instance of the <see cref="LibraryWatchService"/> class for Jellyfin DI.
    /// </summary>
    public LibraryWatchService(
        ILibraryManager libraryManager,
        JobManager jobManager,
        ContentClassifier classifier,
        ModelRecommender recommender,
        ILogger<LibraryWatchService> logger)
        : this(
            libraryManager,
            jobManager,
            classifier,
            recommender,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger)
    {
    }

    internal LibraryWatchService(
        ILibraryManager? libraryManager,
        JobManager jobManager,
        ContentClassifier classifier,
        ModelRecommender recommender,
        Func<PluginConfiguration> configProvider,
        ILogger<LibraryWatchService> logger)
    {
        _libraryManager = libraryManager;
        _jobManager = jobManager;
        _classifier = classifier;
        _recommender = recommender;
        _configProvider = configProvider;
        _logger = logger;
    }

    /// <inheritdoc />
    public Task StartAsync(CancellationToken cancellationToken)
    {
        if (_libraryManager is not null)
        {
            _libraryManager.ItemAdded += OnItemAdded;
        }

        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public Task StopAsync(CancellationToken cancellationToken)
    {
        if (_libraryManager is not null)
        {
            _libraryManager.ItemAdded -= OnItemAdded;
        }

        return Task.CompletedTask;
    }

    private void OnItemAdded(object? sender, ItemChangeEventArgs e)
    {
        try
        {
            if (e.Item is not (Movie or Episode or Video))
            {
                return;
            }

            if (string.IsNullOrWhiteSpace(e.Item.Path))
            {
                return;
            }

            string libraryName = ResolveLibraryName(e.Item.Path);
            MediaStream? videoStream = e.Item.GetMediaStreams()
                .FirstOrDefault(s => s.Type == MediaStreamType.Video);

            var candidate = new MediaScanCandidate
            {
                ItemId = e.Item.Id,
                Name = e.Item.Name ?? Path.GetFileNameWithoutExtension(e.Item.Path),
                ItemType = e.Item is Movie ? "Movie" : (e.Item is Episode ? "Episode" : "Video"),
                LibraryName = libraryName,
                Path = e.Item.Path,
                Width = videoStream?.Width ?? e.Item.Width,
                Height = videoStream?.Height ?? e.Item.Height,
                Codec = videoStream?.Codec ?? string.Empty,
                Fps = videoStream?.RealFrameRate ?? videoStream?.AverageFrameRate ?? 24.0,
                BitrateBps = videoStream?.BitRate ?? e.Item.TotalBitrate ?? 0,
                Metadata = ContentMetadataSnapshot.FromBaseItem(e.Item)
            };

            UpscaleJob? job = EvaluateItemAdded(candidate);
            if (job is not null)
            {
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await _jobManager.ReconcileAndDispatchAsync(CancellationToken.None).ConfigureAwait(false);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogDebug(ex, "Deferred dispatch for watch-rule job {JobId}.", job.Id);
                    }
                });
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Error evaluating library watch rules for added item.");
        }
    }

    /// <summary>
    /// Evaluates configured <see cref="PluginConfiguration.LibraryWatchRules"/> against a newly added video
    /// and enqueues a scheduled pre-upscale job when matched.
    /// </summary>
    internal UpscaleJob? EvaluateItemAdded(MediaScanCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        if (candidate.ItemId == Guid.Empty || string.IsNullOrWhiteSpace(candidate.Path))
        {
            return null;
        }

        PluginConfiguration config = _configProvider();
        if (config.LibraryWatchRules is null || config.LibraryWatchRules.Count == 0)
        {
            return null;
        }

        LibraryWatchRule? rule = config.LibraryWatchRules.FirstOrDefault(r =>
            r.Enabled &&
            !string.IsNullOrWhiteSpace(r.LibraryName) &&
            (string.Equals(r.LibraryName.Trim(), "*", StringComparison.Ordinal) ||
             string.Equals(r.LibraryName.Trim(), candidate.LibraryName, StringComparison.OrdinalIgnoreCase)));

        if (rule is null)
        {
            return null;
        }

        List<UpscaleJob> existingJobs = _jobManager.GetJobs();
        HashSet<string> knownOutputs = existingJobs
            .Where(j => !string.IsNullOrWhiteSpace(j.OutputPath))
            .Select(j => NormalizePath(j.OutputPath))
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        if (MediaScanner.IsAiOutputPath(candidate.Path, knownOutputs))
        {
            return null;
        }

        int effectiveHeight = MediaScanner.ComputeEffectiveHeight(candidate.Width, candidate.Height);
        int targetHeight = rule.TargetHeight > 0 ? rule.TargetHeight : config.DefaultTargetHeight;
        int maxSourceHeight = rule.MaxSourceHeight > 0 ? rule.MaxSourceHeight : 720;

        if (effectiveHeight <= 0 || effectiveHeight > maxSourceHeight || effectiveHeight >= targetHeight)
        {
            return null;
        }

        bool alreadyTracked = existingJobs.Any(j =>
            j.ItemId == candidate.ItemId &&
            (!j.IsTerminal || j.State == UpscaleJobState.Completed));
        if (alreadyTracked)
        {
            return null;
        }

        string resolvedModelId = rule.ModelId;
        if (string.IsNullOrWhiteSpace(resolvedModelId) ||
            string.Equals(resolvedModelId, "auto", StringComparison.OrdinalIgnoreCase))
        {
            ContentClassificationResult cls = _classifier.Classify(candidate.Metadata);
            ModelRecommendationResult rec = _recommender.Recommend(
                cls,
                new SourceVideoMetrics
                {
                    Width = candidate.Width,
                    Height = candidate.Height,
                    Fps = candidate.Fps,
                    BitrateBps = candidate.BitrateBps
                },
                UpscaleMode.PreUpscale,
                catalog: [],
                benchmarks: [],
                config);
            resolvedModelId = rec.RecommendedModelId;
        }

        UpscaleJob job = _jobManager.EnqueueJob(
            candidate.ItemId,
            candidate.Name,
            candidate.Path,
            Guid.Empty,
            new EnqueueJobRequest
            {
                ItemId = candidate.ItemId,
                ModelId = resolvedModelId,
                TargetHeight = targetHeight,
                Codec = rule.Codec,
                OutputMode = rule.OutputMode,
                BypassScheduleWindow = false
            });

        _logger.LogInformation(
            "Library watch rule for '{Library}' automatically queued job {JobId} for '{ItemName}' ({Width}x{Height} -> {TargetHeight}p, model={Model}).",
            candidate.LibraryName,
            job.Id,
            candidate.Name,
            candidate.Width,
            candidate.Height,
            targetHeight,
            resolvedModelId);
        return job;
    }

    private string ResolveLibraryName(string path)
    {
        if (_libraryManager is null)
        {
            return "Library";
        }

        string normalized = NormalizePath(path);
        try
        {
            foreach (VirtualFolderInfo folder in _libraryManager.GetVirtualFolders()
                .OrderByDescending(f => f.Locations?.Max(l => l?.Length ?? 0) ?? 0))
            {
                if (string.IsNullOrWhiteSpace(folder.Name) || folder.Locations is null)
                {
                    continue;
                }

                foreach (string loc in folder.Locations)
                {
                    if (!string.IsNullOrWhiteSpace(loc) &&
                        normalized.StartsWith(NormalizePath(loc), StringComparison.OrdinalIgnoreCase))
                    {
                        return folder.Name;
                    }
                }
            }
        }
        catch
        {
            // Ignore virtual folder lookup issues.
        }

        return "Library";
    }

    private static string NormalizePath(string path) =>
        path.Replace('\\', '/').TrimEnd('/');
}
