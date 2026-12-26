using Jellyfin.Data.Enums;
using Jellyfin.Database.Implementations.Entities;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Entities.TV;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Entities;

namespace Jellyfin.Plugin.AIUpscale.Library;

/// <summary>
/// Query parameters for scanning and filtering Jellyfin library video items.
/// </summary>
public sealed class MediaScanQuery
{
    public string? Library { get; set; }

    public string? ItemType { get; set; }

    public int? MaxResolution { get; set; }

    public string? ContentClass { get; set; }

    public string? Status { get; set; }

    public string? Search { get; set; }

    public string SortBy { get; set; } = "resolution_asc";

    public int? TargetHeight { get; set; }

    public int? PreferredModelScale { get; set; }

    public bool IncludeAiOutputs { get; set; }

    public int Offset { get; set; }

    public int Limit { get; set; } = 100;
}

/// <summary>
/// Resolution distribution bucket for dashboard charts and quick filtering.
/// </summary>
public sealed class ResolutionBucketDto
{
    public string Key { get; set; } = string.Empty;

    public string Label { get; set; } = string.Empty;

    public int MaxHeight { get; set; }

    public int Count { get; set; }

    public double Percentage { get; set; }
}

/// <summary>
/// Scanned media item summary returned to the Dashboard Media Scanner UI.
/// </summary>
public sealed class ScannedMediaItemDto
{
    public Guid ItemId { get; set; }

    public string Name { get; set; } = string.Empty;

    public string DisplayTitle { get; set; } = string.Empty;

    public string ItemType { get; set; } = "Video";

    public string? SeriesName { get; set; }

    public int? SeasonNumber { get; set; }

    public int? EpisodeNumber { get; set; }

    public int? ProductionYear { get; set; }

    public string LibraryName { get; set; } = string.Empty;

    public string Path { get; set; } = string.Empty;

    public int Width { get; set; }

    public int Height { get; set; }

    public int EffectiveHeight { get; set; }

    public string ResolutionBucket { get; set; } = "unknown";

    public string ResolutionLabel { get; set; } = "Unknown";

    public string Codec { get; set; } = string.Empty;

    public double Fps { get; set; }

    public int BitrateKbps { get; set; }

    public int DurationMinutes { get; set; }

    public string VideoRange { get; set; } = "SDR";

    public string ContentClass { get; set; } = "LiveAction";

    public string RecommendedModelId { get; set; } = "lanczos_2x";

    public string RecommendedModelName { get; set; } = string.Empty;

    public bool IsAiOutput { get; set; }

    public bool HasUpscaledVersion { get; set; }

    public bool NeedsUpscale { get; set; }

    public string? ActiveJobId { get; set; }

    public string? ActiveJobState { get; set; }

    public double? ActiveJobProgress { get; set; }
}

/// <summary>
/// Aggregated scan report including resolution distribution, filter facets, and paged items.
/// </summary>
public sealed class MediaScanResultDto
{
    public int TotalScanned { get; set; }

    public int TotalFiltered { get; set; }

    public int EligibleCount { get; set; }

    public int AlreadyUpscaledCount { get; set; }

    public int QueuedOrActiveCount { get; set; }

    public int TargetHeight { get; set; } = 1080;

    public DateTime ScannedAtUtc { get; set; } = DateTime.UtcNow;

    public List<string> Libraries { get; set; } = [];

    public List<ResolutionBucketDto> ResolutionBreakdown { get; set; } = [];

    public int Offset { get; set; }

    public int Limit { get; set; } = 100;

    public List<ScannedMediaItemDto> Items { get; set; } = [];
}

/// <summary>
/// Bulk enqueue payload submitted from the Media Scanner tab.
/// </summary>
public sealed class BulkEnqueueRequest
{
    public List<Guid> ItemIds { get; set; } = [];

    public int? TargetHeight { get; set; }

    public int? PreferredModelScale { get; set; }

    public string? ModelId { get; set; }

    public string? Codec { get; set; }

    public int? Cq { get; set; }

    public OutputMode? OutputMode { get; set; }

    public string? Deinterlace { get; set; }

    public string? BitDepth { get; set; }

    public bool? BypassScheduleWindow { get; set; }

    public string? PreferredWorkerUrl { get; set; }
}

/// <summary>
/// Item skipped during a bulk enqueue request with a user-facing reason.
/// </summary>
public sealed class SkippedScanItemDto
{
    public Guid ItemId { get; set; }

    public string ItemName { get; set; } = string.Empty;

    public string Reason { get; set; } = string.Empty;
}

/// <summary>
/// Response payload returned by <c>POST /AIUpscale/Scanner/Enqueue</c>.
/// </summary>
public sealed class BulkEnqueueResultDto
{
    public List<UpscaleJob> Queued { get; set; } = [];

    public List<SkippedScanItemDto> Skipped { get; set; } = [];
}

/// <summary>
/// Pure projection of a Jellyfin library video item so scanning, bucketing, and filtering
/// can be unit-tested cleanly without a live Jellyfin database.
/// </summary>
public sealed class MediaScanCandidate
{
    public Guid ItemId { get; init; }

    public string Name { get; init; } = string.Empty;

    public string ItemType { get; init; } = "Video";

    public string? SeriesName { get; init; }

    public int? SeasonNumber { get; init; }

    public int? EpisodeNumber { get; init; }

    public int? ProductionYear { get; init; }

    public string LibraryName { get; init; } = string.Empty;

    public string Path { get; init; } = string.Empty;

    public int Width { get; init; }

    public int Height { get; init; }

    public string Codec { get; init; } = string.Empty;

    public double Fps { get; init; } = 24.0;

    public long BitrateBps { get; init; }

    public long? RunTimeTicks { get; init; }

    public string VideoRange { get; init; } = "SDR";

    public ContentMetadataSnapshot Metadata { get; init; } = new();
}

/// <summary>
/// Scans Jellyfin video libraries to inspect present media, classify resolutions and content types,
/// detect already-upscaled versions or active queue items, and support batch pre-upscale queueing.
/// </summary>
public sealed class MediaScanner
{
    private static readonly (string Key, string Label, int MaxHeight)[] BucketOrder =
    [
        ("sd", "SD (<480p)", 480),
        ("480p", "480p", 480),
        ("576p", "576p", 576),
        ("720p", "720p", 720),
        ("1080p", "1080p", 1080),
        ("1440p", "1440p", 1440),
        ("2160p", "4K (2160p)", 2160),
        ("4320p", "8K+", 4320),
        ("unknown", "Unknown", 0)
    ];

    private readonly ILibraryManager? _libraryManager;
    private readonly ContentClassifier _classifier;
    private readonly ModelRecommender _recommender;

    /// <summary>
    /// Initializes a new instance of the <see cref="MediaScanner"/> class for Jellyfin DI.
    /// </summary>
    public MediaScanner(
        ILibraryManager libraryManager,
        ContentClassifier classifier,
        ModelRecommender recommender)
    {
        _libraryManager = libraryManager;
        _classifier = classifier;
        _recommender = recommender;
    }

    internal MediaScanner(ContentClassifier classifier, ModelRecommender recommender)
    {
        _libraryManager = null;
        _classifier = classifier;
        _recommender = recommender;
    }

    /// <summary>
    /// Scans all movies, episodes, and video items indexed by Jellyfin's <see cref="ILibraryManager"/>.
    /// </summary>
    public MediaScanResultDto ScanLibrary(
        MediaScanQuery query,
        IReadOnlyList<UpscaleJob> existingJobs,
        IReadOnlyList<WorkerModelStatus> catalog,
        IReadOnlyList<WorkerBenchmarkResult> benchmarks,
        PluginConfiguration config,
        User? user = null)
    {
        if (_libraryManager is null)
        {
            return ScanCandidates([], query, existingJobs, catalog, benchmarks, config);
        }

        List<(string LibraryName, string RootPath)> folderMap = BuildVirtualFolderMap(_libraryManager);

        IReadOnlyList<BaseItem> rawItems = _libraryManager.GetItemList(new InternalItemsQuery(user)
        {
            IncludeItemTypes = [BaseItemKind.Movie, BaseItemKind.Episode, BaseItemKind.Video],
            Recursive = true,
            IsVirtualItem = false
        });

        var candidates = new List<MediaScanCandidate>(rawItems.Count);
        foreach (BaseItem item in rawItems)
        {
            if (string.IsNullOrWhiteSpace(item.Path))
            {
                continue;
            }

            candidates.Add(ProjectBaseItem(item, folderMap));
        }

        return ScanCandidates(candidates, query, existingJobs, catalog, benchmarks, config);
    }

    /// <summary>
    /// Evaluates, classifies, filters, sorts, and pages a collection of video candidates.
    /// </summary>
    public MediaScanResultDto ScanCandidates(
        IEnumerable<MediaScanCandidate> candidates,
        MediaScanQuery query,
        IReadOnlyList<UpscaleJob> existingJobs,
        IReadOnlyList<WorkerModelStatus> catalog,
        IReadOnlyList<WorkerBenchmarkResult> benchmarks,
        PluginConfiguration config)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        query ??= new MediaScanQuery();

        int targetHeight = query.TargetHeight is > 0 ? query.TargetHeight.Value : config.DefaultTargetHeight;
        if (targetHeight <= 0)
        {
            targetHeight = 1080;
        }

        PluginConfiguration effectiveConfig = BuildEffectiveConfigForScale(config, query.PreferredModelScale);

        int limit = Math.Clamp(query.Limit <= 0 ? 100 : query.Limit, 1, 500);
        int offset = Math.Max(0, query.Offset);

        List<MediaScanCandidate> allCandidates = candidates.ToList();

        // Index known AI job outputs and latest job per ItemId.
        var knownJobOutputs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var completedItemIds = new HashSet<Guid>();
        var latestJobByItem = new Dictionary<Guid, UpscaleJob>();

        foreach (UpscaleJob job in existingJobs.OrderByDescending(j => j.UpdatedAtUtc))
        {
            if (!string.IsNullOrWhiteSpace(job.OutputPath))
            {
                knownJobOutputs.Add(NormalizePath(job.OutputPath));
            }

            if (job.State == UpscaleJobState.Completed)
            {
                completedItemIds.Add(job.ItemId);
            }

            if (!latestJobByItem.ContainsKey(job.ItemId))
            {
                latestJobByItem[job.ItemId] = job;
            }
        }

        // Index AI output stems by directory so sibling AI versions are detected in O(1) without disk walks.
        var aiStemsByDir = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (MediaScanCandidate c in allCandidates)
        {
            if (IsAiOutputPath(c.Path, knownJobOutputs))
            {
                string dir = Path.GetDirectoryName(c.Path) ?? string.Empty;
                string stem = Path.GetFileNameWithoutExtension(c.Path);
                if (!aiStemsByDir.TryGetValue(dir, out List<string>? list))
                {
                    list = [];
                    aiStemsByDir[dir] = list;
                }

                list.Add(stem);
            }
        }

        var evaluated = new List<ScannedMediaItemDto>(allCandidates.Count);
        var libraries = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (MediaScanCandidate c in allCandidates)
        {
            bool isAiOutput = IsAiOutputPath(c.Path, knownJobOutputs);
            if (isAiOutput && !query.IncludeAiOutputs)
            {
                continue;
            }

            if (!string.IsNullOrWhiteSpace(c.LibraryName))
            {
                libraries.Add(c.LibraryName);
            }

            int effectiveHeight = ComputeEffectiveHeight(c.Width, c.Height);
            (string bucketKey, string bucketLabel, _) = ClassifyResolutionBucket(effectiveHeight);

            ContentClassificationResult classification = _classifier.Classify(c.Metadata);
            var metrics = new SourceVideoMetrics
            {
                Width = c.Width,
                Height = c.Height,
                Fps = c.Fps > 0 ? c.Fps : 24.0,
                BitrateBps = c.BitrateBps
            };
            ModelRecommendationResult rec = _recommender.Recommend(
                classification,
                metrics,
                UpscaleMode.PreUpscale,
                catalog,
                benchmarks,
                effectiveConfig);

            bool hasUpscaledVersion = isAiOutput
                || completedItemIds.Contains(c.ItemId)
                || HasSiblingAiOutput(c.Path, aiStemsByDir);

            latestJobByItem.TryGetValue(c.ItemId, out UpscaleJob? latestJob);
            bool hasActiveJob = latestJob is not null && !latestJob.IsTerminal;

            bool needsUpscale = !isAiOutput
                && !hasUpscaledVersion
                && effectiveHeight > 0
                && effectiveHeight < targetHeight;

            evaluated.Add(new ScannedMediaItemDto
            {
                ItemId = c.ItemId,
                Name = c.Name,
                DisplayTitle = BuildDisplayTitle(c),
                ItemType = c.ItemType,
                SeriesName = c.SeriesName,
                SeasonNumber = c.SeasonNumber,
                EpisodeNumber = c.EpisodeNumber,
                ProductionYear = c.ProductionYear,
                LibraryName = c.LibraryName,
                Path = c.Path,
                Width = c.Width,
                Height = c.Height,
                EffectiveHeight = effectiveHeight,
                ResolutionBucket = bucketKey,
                ResolutionLabel = bucketLabel,
                Codec = c.Codec,
                Fps = Math.Round(c.Fps, 2),
                BitrateKbps = c.BitrateBps > 0 ? (int)Math.Round(c.BitrateBps / 1000.0) : 0,
                DurationMinutes = c.RunTimeTicks.HasValue && c.RunTimeTicks.Value > 0
                    ? (int)Math.Round(c.RunTimeTicks.Value / (double)TimeSpan.TicksPerMinute)
                    : 0,
                VideoRange = string.IsNullOrWhiteSpace(c.VideoRange) ? "SDR" : c.VideoRange,
                ContentClass = classification.ContentClass.ToString(),
                RecommendedModelId = rec.RecommendedModelId,
                RecommendedModelName = rec.RecommendedModelName,
                IsAiOutput = isAiOutput,
                HasUpscaledVersion = hasUpscaledVersion,
                NeedsUpscale = needsUpscale,
                ActiveJobId = latestJob?.Id,
                ActiveJobState = latestJob?.State.ToString(),
                ActiveJobProgress = latestJob is not null ? Math.Round(latestJob.ProgressPercent, 1) : null
            });
        }

        // Compute library-wide summary metrics before user filter narrowing.
        int totalScanned = evaluated.Count;
        int eligibleCount = evaluated.Count(i => i.NeedsUpscale && !IsActiveJobState(i.ActiveJobState));
        int alreadyUpscaledCount = evaluated.Count(i => i.HasUpscaledVersion);
        int queuedOrActiveCount = evaluated.Count(i => IsActiveJobState(i.ActiveJobState));

        List<ResolutionBucketDto> breakdown = BuildResolutionBreakdown(evaluated);

        // Apply filters.
        IEnumerable<ScannedMediaItemDto> filtered = evaluated;

        if (!string.IsNullOrWhiteSpace(query.Library) &&
            !string.Equals(query.Library, "all", StringComparison.OrdinalIgnoreCase))
        {
            filtered = filtered.Where(i =>
                string.Equals(i.LibraryName, query.Library, StringComparison.OrdinalIgnoreCase));
        }

        if (!string.IsNullOrWhiteSpace(query.ItemType) &&
            !string.Equals(query.ItemType, "all", StringComparison.OrdinalIgnoreCase))
        {
            filtered = filtered.Where(i =>
                string.Equals(i.ItemType, query.ItemType, StringComparison.OrdinalIgnoreCase));
        }

        if (query.MaxResolution is > 0)
        {
            int maxRes = query.MaxResolution.Value;
            filtered = filtered.Where(i => i.EffectiveHeight > 0 && i.EffectiveHeight <= maxRes);
        }

        if (!string.IsNullOrWhiteSpace(query.ContentClass) &&
            !string.Equals(query.ContentClass, "all", StringComparison.OrdinalIgnoreCase))
        {
            filtered = filtered.Where(i =>
                string.Equals(i.ContentClass, query.ContentClass, StringComparison.OrdinalIgnoreCase));
        }

        if (!string.IsNullOrWhiteSpace(query.Status) &&
            !string.Equals(query.Status, "all", StringComparison.OrdinalIgnoreCase))
        {
            filtered = query.Status.ToLowerInvariant() switch
            {
                "eligible" => filtered.Where(i => i.NeedsUpscale && !IsActiveJobState(i.ActiveJobState)),
                "upscaled" => filtered.Where(i => i.HasUpscaledVersion),
                "queued" => filtered.Where(i => IsActiveJobState(i.ActiveJobState)),
                "below_target" => filtered.Where(i => i.EffectiveHeight > 0 && i.EffectiveHeight < targetHeight),
                _ => filtered
            };
        }

        if (!string.IsNullOrWhiteSpace(query.Search))
        {
            string needle = query.Search.Trim();
            filtered = filtered.Where(i =>
                i.DisplayTitle.Contains(needle, StringComparison.OrdinalIgnoreCase) ||
                i.Name.Contains(needle, StringComparison.OrdinalIgnoreCase) ||
                (i.SeriesName?.Contains(needle, StringComparison.OrdinalIgnoreCase) ?? false) ||
                i.Path.Contains(needle, StringComparison.OrdinalIgnoreCase) ||
                i.LibraryName.Contains(needle, StringComparison.OrdinalIgnoreCase));
        }

        // Apply sorting.
        filtered = (query.SortBy ?? "resolution_asc").ToLowerInvariant() switch
        {
            "resolution_desc" => filtered
                .OrderByDescending(i => i.EffectiveHeight)
                .ThenBy(i => i.DisplayTitle, StringComparer.OrdinalIgnoreCase),
            "name_asc" => filtered
                .OrderBy(i => i.DisplayTitle, StringComparer.OrdinalIgnoreCase),
            "bitrate_asc" => filtered
                .OrderBy(i => i.BitrateKbps <= 0 ? int.MaxValue : i.BitrateKbps)
                .ThenBy(i => i.EffectiveHeight),
            _ => filtered
                .OrderBy(i => i.EffectiveHeight <= 0 ? int.MaxValue : i.EffectiveHeight)
                .ThenBy(i => i.DisplayTitle, StringComparer.OrdinalIgnoreCase)
        };

        List<ScannedMediaItemDto> filteredList = filtered.ToList();
        List<ScannedMediaItemDto> pageItems = filteredList.Skip(offset).Take(limit).ToList();

        return new MediaScanResultDto
        {
            TotalScanned = totalScanned,
            TotalFiltered = filteredList.Count,
            EligibleCount = eligibleCount,
            AlreadyUpscaledCount = alreadyUpscaledCount,
            QueuedOrActiveCount = queuedOrActiveCount,
            TargetHeight = targetHeight,
            ScannedAtUtc = DateTime.UtcNow,
            Libraries = libraries.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToList(),
            ResolutionBreakdown = breakdown,
            Offset = offset,
            Limit = limit,
            Items = pageItems
        };
    }

    /// <summary>
    /// Computes an aspect-ratio-aware effective vertical resolution so ultrawide 2.39:1 encodes
    /// (e.g. 1920x800 or 3840x1600) are categorized as 1080p / 4K rather than downgraded to 720p.
    /// </summary>
    /// <summary>
    /// Returns a configuration view applying an optional Scanner scale multiplier override (2x/3x/4x)
    /// without mutating the saved plugin configuration.
    /// </summary>
    public static PluginConfiguration BuildEffectiveConfigForScale(
        PluginConfiguration config,
        int? preferredModelScale)
    {
        if (preferredModelScale is not (2 or 3 or 4))
        {
            return config;
        }

        return new PluginConfiguration
        {
            DefaultTargetHeight = config.DefaultTargetHeight,
            PreferredModelScale = preferredModelScale.Value,
            AnimationModelId = "auto",
            LiveActionModelId = "auto"
        };
    }

    public static int ComputeEffectiveHeight(int width, int height)
    {
        if (width <= 0 && height <= 0)
        {
            return 0;
        }

        int widthEquivHeight = width > 0 ? (int)Math.Round(width * 9.0 / 16.0) : 0;
        return Math.Max(height, widthEquivHeight);
    }

    /// <summary>
    /// Maps an effective pixel height into a human-friendly resolution bucket.
    /// </summary>
    public static (string Key, string Label, int MaxHeight) ClassifyResolutionBucket(int effectiveHeight) =>
        effectiveHeight switch
        {
            <= 0 => ("unknown", "Unknown", 0),
            <= 420 => ("sd", "SD (<480p)", 480),
            <= 520 => ("480p", "480p", 480),
            <= 620 => ("576p", "576p", 576),
            <= 800 => ("720p", "720p", 720),
            <= 1160 => ("1080p", "1080p", 1080),
            <= 1560 => ("1440p", "1440p", 1440),
            <= 2300 => ("2160p", "4K (2160p)", 2160),
            _ => ("4320p", "8K+", 4320)
        };

    /// <summary>
    /// Determines whether a file path represents a previously generated AI upscaled output.
    /// </summary>
    public static bool IsAiOutputPath(string path, IReadOnlySet<string>? knownJobOutputs = null)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return false;
        }

        if (knownJobOutputs is not null && knownJobOutputs.Contains(NormalizePath(path)))
        {
            return true;
        }

        string stem = Path.GetFileNameWithoutExtension(path);
        return stem.Contains(" - AI ", StringComparison.OrdinalIgnoreCase);
    }

    private static bool HasSiblingAiOutput(string sourcePath, Dictionary<string, List<string>> aiStemsByDir)
    {
        string dir = Path.GetDirectoryName(sourcePath) ?? string.Empty;
        if (!aiStemsByDir.TryGetValue(dir, out List<string>? aiStems))
        {
            return false;
        }

        string prefix = Path.GetFileNameWithoutExtension(sourcePath) + " - AI ";
        return aiStems.Any(stem => stem.StartsWith(prefix, StringComparison.OrdinalIgnoreCase));
    }

    private static bool IsActiveJobState(string? state) =>
        !string.IsNullOrWhiteSpace(state) &&
        !string.Equals(state, nameof(UpscaleJobState.Completed), StringComparison.OrdinalIgnoreCase) &&
        !string.Equals(state, nameof(UpscaleJobState.Failed), StringComparison.OrdinalIgnoreCase) &&
        !string.Equals(state, nameof(UpscaleJobState.Cancelled), StringComparison.OrdinalIgnoreCase);

    private static List<ResolutionBucketDto> BuildResolutionBreakdown(List<ScannedMediaItemDto> items)
    {
        int total = items.Count;
        var counts = items
            .GroupBy(i => i.ResolutionBucket, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        var result = new List<ResolutionBucketDto>();
        foreach ((string key, string label, int maxHeight) in BucketOrder)
        {
            if (!counts.TryGetValue(key, out int count) || count <= 0)
            {
                continue;
            }

            result.Add(new ResolutionBucketDto
            {
                Key = key,
                Label = label,
                MaxHeight = maxHeight,
                Count = count,
                Percentage = total > 0 ? Math.Round(count * 100.0 / total, 1) : 0.0
            });
        }

        return result;
    }

    private static string BuildDisplayTitle(MediaScanCandidate c)
    {
        if (string.Equals(c.ItemType, "Episode", StringComparison.OrdinalIgnoreCase) &&
            !string.IsNullOrWhiteSpace(c.SeriesName))
        {
            string code = c.SeasonNumber.HasValue && c.EpisodeNumber.HasValue
                ? $"S{c.SeasonNumber.Value:00}E{c.EpisodeNumber.Value:00}"
                : (c.EpisodeNumber.HasValue ? $"E{c.EpisodeNumber.Value:00}" : string.Empty);

            return string.IsNullOrEmpty(code)
                ? $"{c.SeriesName} — {c.Name}"
                : $"{c.SeriesName} {code} — {c.Name}";
        }

        if (c.ProductionYear.HasValue && c.ProductionYear.Value > 1800)
        {
            return $"{c.Name} ({c.ProductionYear.Value})";
        }

        return c.Name;
    }

    private static List<(string LibraryName, string RootPath)> BuildVirtualFolderMap(ILibraryManager libraryManager)
    {
        var map = new List<(string LibraryName, string RootPath)>();
        try
        {
            foreach (VirtualFolderInfo folder in libraryManager.GetVirtualFolders())
            {
                if (string.IsNullOrWhiteSpace(folder.Name) || folder.Locations is null)
                {
                    continue;
                }

                foreach (string loc in folder.Locations)
                {
                    if (!string.IsNullOrWhiteSpace(loc))
                    {
                        map.Add((folder.Name, NormalizePath(loc)));
                    }
                }
            }
        }
        catch
        {
            // Ignore virtual folder lookup issues in mock/partial environments.
        }

        return map
            .OrderByDescending(x => x.RootPath.Length)
            .ToList();
    }

    private static string ResolveLibraryName(string path, List<(string LibraryName, string RootPath)> folderMap)
    {
        string normalized = NormalizePath(path);
        foreach ((string libraryName, string rootPath) in folderMap)
        {
            if (normalized.StartsWith(rootPath, StringComparison.OrdinalIgnoreCase))
            {
                return libraryName;
            }
        }

        return "Library";
    }

    private static MediaScanCandidate ProjectBaseItem(
        BaseItem item,
        List<(string LibraryName, string RootPath)> folderMap)
    {
        MediaStream? videoStream = item.GetMediaStreams()
            .FirstOrDefault(s => s.Type == MediaStreamType.Video);

        string itemType = item switch
        {
            Movie => "Movie",
            Episode => "Episode",
            _ => "Video"
        };

        Episode? episode = item as Episode;
        string libraryName = ResolveLibraryName(item.Path ?? string.Empty, folderMap);

        ContentMetadataSnapshot baseSnapshot = ContentMetadataSnapshot.FromBaseItem(item);
        var snapshot = new ContentMetadataSnapshot
        {
            Genres = baseSnapshot.Genres,
            Tags = baseSnapshot.Tags,
            Studios = baseSnapshot.Studios,
            ProviderIds = baseSnapshot.ProviderIds,
            MediaPath = baseSnapshot.MediaPath,
            LibraryName = libraryName,
            OriginalLanguage = baseSnapshot.OriginalLanguage
        };

        return new MediaScanCandidate
        {
            ItemId = item.Id,
            Name = item.Name ?? Path.GetFileNameWithoutExtension(item.Path ?? string.Empty),
            ItemType = itemType,
            SeriesName = episode?.Series?.Name ?? episode?.SeriesName,
            SeasonNumber = episode?.ParentIndexNumber,
            EpisodeNumber = episode?.IndexNumber,
            ProductionYear = item.ProductionYear,
            LibraryName = libraryName,
            Path = item.Path ?? string.Empty,
            Width = videoStream?.Width ?? item.Width,
            Height = videoStream?.Height ?? item.Height,
            Codec = videoStream?.Codec ?? string.Empty,
            Fps = videoStream?.RealFrameRate ?? videoStream?.AverageFrameRate ?? 24.0,
            BitrateBps = videoStream?.BitRate ?? item.TotalBitrate ?? 0,
            RunTimeTicks = item.RunTimeTicks,
            VideoRange = videoStream?.VideoRange.ToString() ?? "SDR",
            Metadata = snapshot
        };
    }

    private static string NormalizePath(string path) =>
        path.Replace('\\', '/').TrimEnd('/');
}
