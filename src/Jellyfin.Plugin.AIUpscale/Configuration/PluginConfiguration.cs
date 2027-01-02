using System.Security.Cryptography;
using System.Text;
using MediaBrowser.Model.Plugins;

namespace Jellyfin.Plugin.AIUpscale.Configuration;

/// <summary>
/// Persistent configuration for the Jellyfin AI Upscale plugin.
/// </summary>
public class PluginConfiguration : BasePluginConfiguration
{
    /// <summary>
    /// Default port used by the Dockerized aiupscale-worker service (within 1000-7999).
    /// </summary>
    public const int DefaultWorkerPort = 7865;

    /// <summary>
    /// Gets or sets the base URL of the Dockerized aiupscale-worker service.
    /// </summary>
    public string WorkerUrl { get; set; } = $"http://aiupscale-worker:{DefaultWorkerPort}";

    /// <summary>
    /// Gets or sets the shared API key used to authenticate plugin requests to the worker.
    /// </summary>
    public string WorkerApiKey { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the HTTP request timeout in seconds for control calls to the worker.
    /// </summary>
    public int WorkerTimeoutSeconds { get; set; } = 30;

    /// <summary>
    /// Gets or sets a value indicating whether real-time upscaling is enabled.
    /// </summary>
    public bool RealtimeEnabled { get; set; } = true;

    /// <summary>
    /// Gets or sets the maximum number of concurrent real-time upscaling sessions.
    /// </summary>
    public int MaxRealtimeSessions { get; set; } = 1;

    /// <summary>
    /// Gets or sets the preferred video encoder for real-time HLS streams.
    /// </summary>
    public string RealtimeCodec { get; set; } = "h264_nvenc";

    /// <summary>
    /// Gets or sets an optional preferred worker host URL for real-time playback upscaling
    /// (empty means automatic lowest-latency selection across RT-capable hosts).
    /// </summary>
    public string PreferredRealtimeWorkerUrl { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the real-time frame-upscaling cadence for animation content
    /// ("auto", "anime", "anime_aggressive", "every_2nd", "every_3rd", or "off")
    /// to reduce GPU load and buffering on animation while keeping full FPS and audio sync.
    /// </summary>
    public string AnimationRealtimeFrameMode { get; set; } = "auto";

    /// <summary>
    /// Gets or sets the default target vertical resolution (in pixels) for pre-upscaling jobs.
    /// </summary>
    public int DefaultTargetHeight { get; set; } = 1080;

    /// <summary>
    /// Gets or sets the default video encoder for pre-upscaling jobs.
    /// </summary>
    public string DefaultCodec { get; set; } = "hevc_nvenc";

    /// <summary>
    /// Gets or sets the default constant quality (CQ) level for NVENC encoding.
    /// </summary>
    public int DefaultCq { get; set; } = 20;

    /// <summary>
    /// Gets or sets the preferred model ID for animation content, or "auto" for automatic recommendation.
    /// </summary>
    public string AnimationModelId { get; set; } = "auto";

    /// <summary>
    /// Gets or sets the preferred model ID for live-action content, or "auto" for automatic recommendation.
    /// </summary>
    public string LiveActionModelId { get; set; } = "auto";

    /// <summary>
    /// Gets or sets the preferred AI model scale multiplier (0 = Auto, 2 = 2x, 3 = 3x, 4 = 4x)
    /// used by automatic model recommendation when no explicit model override is configured.
    /// </summary>
    public int PreferredModelScale { get; set; }

    /// <summary>
    /// Gets or sets where pre-upscaled files are stored.
    /// </summary>
    public OutputMode OutputMode { get; set; } = OutputMode.AlongsideAsVersion;

    /// <summary>
    /// Gets or sets the target output folder when <see cref="OutputMode"/> is <see cref="OutputMode.SeparateFolder"/>.
    /// </summary>
    public string OutputFolder { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the filename template for pre-upscaled outputs.
    /// </summary>
    public string NamingTemplate { get; set; } = "{name} - AI {height}p";

    /// <summary>
    /// Gets or sets the shared chunk cache folder path accessible to the worker container.
    /// </summary>
    public string CacheFolder { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets how many days completed/abandoned chunk caches are retained before cleanup.
    /// </summary>
    public int CacheRetentionDays { get; set; } = 7;

    /// <summary>
    /// Gets or sets the target chunk duration in seconds for crash-safe resumable pre-upscaling.
    /// </summary>
    public int ChunkSeconds { get; set; } = 45;

    /// <summary>
    /// Gets or sets the maximum number of concurrent pre-upscaling jobs.
    /// </summary>
    public int MaxConcurrentJobs { get; set; } = 1;

    /// <summary>
    /// Gets or sets a value indicating whether workers pre-stage the next batch of queued jobs
    /// locally (pulling up to 2x each worker's batch size) so GPU upscaling starts immediately
    /// when a running job moves into muxing without colliding on the source NAS/storage.
    /// </summary>
    public bool PrefetchNextBatchJobs { get; set; } = true;

    /// <summary>
    /// Gets or sets the inference precision mode ("auto", "fp16", or "fp32").
    /// </summary>
    public string Precision { get; set; } = "auto";

    /// <summary>
    /// Gets or sets the CUDA GPU indices enabled for upscaling (empty means all detected GPUs).
    /// </summary>
    public int[] GpuIndices { get; set; } = [];

    /// <summary>
    /// Gets or sets the dedicated GPU index for real-time playback (-1 means automatic selection).
    /// </summary>
    public int RealtimeGpuIndex { get; set; } = -1;

    /// <summary>
    /// Gets or sets a value indicating whether CPU encoding fallback is allowed on GPUs without NVENC (e.g., H100).
    /// </summary>
    public bool AllowCpuEncodeFallback { get; set; } = true;

    /// <summary>
    /// Gets or sets a value indicating whether only administrators (and allowed users) may enqueue pre-upscale jobs.
    /// </summary>
    public bool PreUpscaleAdminsOnly { get; set; } = true;

    /// <summary>
    /// Gets or sets user IDs explicitly permitted to start pre-upscale jobs when <see cref="PreUpscaleAdminsOnly"/> is true.
    /// </summary>
    public Guid[] AllowedUserIds { get; set; } = [];

    /// <summary>
    /// Gets or sets the default deinterlacing mode ("auto", "off", "bwdif", or "ivtc").
    /// </summary>
    public string DeinterlaceMode { get; set; } = "auto";

    /// <summary>
    /// Gets or sets the target encoding bit depth ("auto", "8", or "10" for Main10/HDR10).
    /// </summary>
    public string OutputBitDepth { get; set; } = "auto";

    /// <summary>
    /// Gets or sets the subfolder name used to hold replaced originals when <see cref="OutputMode.ReplaceOriginalWithTrash"/> is active.
    /// </summary>
    public string TrashFolderName { get; set; } = ".aiupscale-trash";

    /// <summary>
    /// Gets or sets how many days replaced originals are retained in the trash folder before automatic deletion.
    /// </summary>
    public int TrashRetentionDays { get; set; } = 7;

    /// <summary>
    /// Gets or sets the optional off-peak maintenance window for automated batch pre-upscaling.
    /// </summary>
    public BatchScheduleWindow BatchScheduleWindow { get; set; } = new();

    /// <summary>
    /// Gets or sets automated per-library watch rules that enqueue newly added low-resolution items.
    /// </summary>
    public List<LibraryWatchRule> LibraryWatchRules { get; set; } = [];

    /// <summary>
    /// Gets or sets optional multi-worker GPU pool entries (when empty, <see cref="WorkerUrl"/> is used).
    /// </summary>
    public List<WorkerNodeConfig> Workers { get; set; } = [];

    /// <summary>
    /// Gets or sets how queued batch pre-upscaling jobs are distributed across multiple batch-capable workers:
    /// <c>"split_balanced"</c> (split evenly by load/capacity), <c>"split_round_robin"</c> (strict alternating),
    /// <c>"split_weighted"</c> (proportional to each host's MaxConcurrentJobs), <c>"priority_fill"</c> (fill highest-priority host first),
    /// or <c>"single_worker"</c> (use only the highest-priority online batch host).
    /// </summary>
    public string QueueDistributionMode { get; set; } = "split_balanced";
}

/// <summary>
/// Optional off-peak maintenance window (local server hours 0..23) constraining automated batch jobs.
/// </summary>
public sealed class BatchScheduleWindow
{
    public bool Enabled { get; set; }

    public int StartHour { get; set; } = 1;

    public int EndHour { get; set; } = 7;

    /// <summary>
    /// Returns <c>true</c> if scheduling is disabled or <paramref name="localTime"/> falls inside [StartHour, EndHour).
    /// </summary>
    public bool IsWithinWindow(DateTime localTime)
    {
        if (!Enabled)
        {
            return true;
        }

        int start = Math.Clamp(StartHour, 0, 23);
        int end = Math.Clamp(EndHour, 0, 23);
        if (start == end)
        {
            return true;
        }

        int hour = localTime.Hour;
        return start < end
            ? (hour >= start && hour < end)
            : (hour >= start || hour < end);
    }
}

/// <summary>
/// Automated rule matching newly added videos in a specific Jellyfin library.
/// </summary>
public sealed class LibraryWatchRule
{
    public string LibraryName { get; set; } = string.Empty;

    public bool Enabled { get; set; } = true;

    public int MaxSourceHeight { get; set; } = 720;

    public int TargetHeight { get; set; } = 1080;

    public string ModelId { get; set; } = "auto";

    public string? Codec { get; set; }

    public OutputMode? OutputMode { get; set; }
}

/// <summary>
/// Maps a Jellyfin filesystem path prefix to the corresponding path prefix mounted on a remote worker host
/// (for example <c>/media</c> -&gt; <c>/mnt/nas/media</c> or <c>Z:\Media</c>).
/// </summary>
public sealed class WorkerPathMapping
{
    public string FromPrefix { get; set; } = string.Empty;

    public string ToPrefix { get; set; } = string.Empty;

    /// <summary>
    /// Translates <paramref name="sourcePath"/> using the longest matching mapping in <paramref name="mappings"/>.
    /// Returns <paramref name="sourcePath"/> unchanged when no mapping applies.
    /// </summary>
    public static string TranslatePath(string sourcePath, IEnumerable<WorkerPathMapping>? mappings)
    {
        if (string.IsNullOrWhiteSpace(sourcePath) || mappings is null)
        {
            return sourcePath;
        }

        string normalizedSource = sourcePath.Replace('\\', '/');
        WorkerPathMapping? bestMatch = null;
        string bestNormalizedFrom = string.Empty;

        foreach (WorkerPathMapping mapping in mappings)
        {
            if (string.IsNullOrWhiteSpace(mapping.FromPrefix) || string.IsNullOrWhiteSpace(mapping.ToPrefix))
            {
                continue;
            }

            string normFrom = mapping.FromPrefix.Trim().Replace('\\', '/').TrimEnd('/');
            if (string.IsNullOrEmpty(normFrom))
            {
                continue;
            }

            bool exact = string.Equals(normalizedSource, normFrom, StringComparison.OrdinalIgnoreCase);
            bool prefixWithBoundary = normalizedSource.StartsWith(normFrom + "/", StringComparison.OrdinalIgnoreCase);
            if ((exact || prefixWithBoundary) && normFrom.Length > bestNormalizedFrom.Length)
            {
                bestMatch = mapping;
                bestNormalizedFrom = normFrom;
            }
        }

        if (bestMatch is null)
        {
            return sourcePath;
        }

        string rawTo = bestMatch.ToPrefix.Trim();
        bool useBackslash = rawTo.Contains('\\', StringComparison.Ordinal) ||
            (rawTo.Length >= 2 && rawTo[1] == ':');
        char targetSep = useBackslash ? '\\' : '/';
        string cleanTo = rawTo.TrimEnd('/', '\\');

        string remainder = normalizedSource.Length > bestNormalizedFrom.Length
            ? normalizedSource[bestNormalizedFrom.Length..]
            : string.Empty;

        if (string.IsNullOrEmpty(remainder))
        {
            return cleanTo;
        }

        string formattedRemainder = useBackslash
            ? remainder.Replace('/', '\\')
            : remainder;

        return cleanTo + (formattedRemainder.StartsWith(targetSep) ? formattedRemainder : targetSep + formattedRemainder);
    }

    /// <summary>
    /// Reverse-translates a worker-side <paramref name="workerPath"/> back to its Jellyfin path
    /// using the longest matching <see cref="ToPrefix"/> in <paramref name="mappings"/>.
    /// </summary>
    public static string ReverseTranslatePath(string workerPath, IEnumerable<WorkerPathMapping>? mappings)
    {
        if (string.IsNullOrWhiteSpace(workerPath) || mappings is null)
        {
            return workerPath;
        }

        List<WorkerPathMapping> reversed = mappings
            .Where(m => !string.IsNullOrWhiteSpace(m.FromPrefix) && !string.IsNullOrWhiteSpace(m.ToPrefix))
            .Select(m => new WorkerPathMapping { FromPrefix = m.ToPrefix, ToPrefix = m.FromPrefix })
            .ToList();
        return reversed.Count == 0 ? workerPath : TranslatePath(workerPath, reversed);
    }
}

/// <summary>
/// Configuration for a single GPU worker node in a multi-worker pool (local or remote host),
/// including flexible per-host concurrency, resolution limits, and hardware/encoding overrides.
/// </summary>
public sealed class WorkerNodeConfig
{
    public string Name { get; set; } = "Primary Worker";

    public string Url { get; set; } = $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}";

    public string ApiKey { get; set; } = string.Empty;

    public int Priority { get; set; }

    /// <summary>
    /// Gets or sets the maximum number of simultaneous batch pre-upscaling jobs on this host (1-16).
    /// </summary>
    public int MaxConcurrentJobs { get; set; } = 1;

    /// <summary>
    /// Gets or sets the maximum concurrent real-time sessions on this host (0 = inherit global setting).
    /// </summary>
    public int MaxRealtimeSessions { get; set; }

    /// <summary>
    /// Gets or sets the maximum batch target height (e.g. 1080 or 2160) this host accepts (0 = unlimited).
    /// Jobs targeting a higher resolution are automatically routed to more capable hosts.
    /// </summary>
    public int MaxTargetHeight { get; set; }

    /// <summary>
    /// Gets or sets an optional GPU index override for this host (-1 = auto / inherit global setting).
    /// </summary>
    public int GpuIndex { get; set; } = -1;

    /// <summary>
    /// Gets or sets an optional precision override ("", "auto", "fp16", or "fp32"; empty = inherit global).
    /// </summary>
    public string Precision { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets an optional batch video encoder codec override ("", "hevc_nvenc", "av1_nvenc", "h264_nvenc"; empty = inherit).
    /// </summary>
    public string PreferredCodec { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets an optional NVENC preset override ("", "p1".."p7"; empty = inherit).
    /// </summary>
    public string PreferredPreset { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets an optional chunk duration override in seconds (0 = inherit global ChunkSeconds).
    /// </summary>
    public int ChunkSeconds { get; set; }

    /// <summary>
    /// Gets or sets an optional CPU encoding fallback override (null = inherit global AllowCpuEncodeFallback).
    /// </summary>
    public bool? AllowCpuEncodeFallback { get; set; }

    /// <summary>
    /// Gets or sets optional administrator notes/tags displayed in the Dashboard UI.
    /// </summary>
    public string Notes { get; set; } = string.Empty;

    public bool AllowRealtime { get; set; } = true;

    public bool AllowBatch { get; set; } = true;

    public bool Enabled { get; set; } = true;

    public List<WorkerPathMapping> PathMappings { get; set; } = [];

    /// <summary>
    /// Gets a value indicating whether this worker is locked exclusively to real-time playback (batch queue blocked).
    /// </summary>
    public bool IsRealtimeOnly => AllowRealtime && !AllowBatch;

    /// <summary>
    /// Returns <c>true</c> if this worker is enabled, allows batch jobs, and satisfies <paramref name="targetHeight"/>.
    /// </summary>
    public bool CanHandleBatchJob(int targetHeight)
        => Enabled && AllowBatch && (MaxTargetHeight <= 0 || targetHeight <= 0 || targetHeight <= MaxTargetHeight);

    /// <summary>
    /// Returns the normalized base URL without trailing slash.
    /// </summary>
    public string GetEffectiveUrl() => (Url ?? string.Empty).Trim().TrimEnd('/');

    /// <summary>
    /// Returns a deterministic opaque identifier derived from the normalized URL
    /// so non-admin playback clients can select a worker without exposing internal host URLs.
    /// </summary>
    public string GetWorkerId() => ComputeWorkerId(GetEffectiveUrl());

    /// <summary>
    /// Computes the deterministic opaque worker identifier for a worker URL.
    /// </summary>
    public static string ComputeWorkerId(string? workerUrl)
    {
        string normalized = (workerUrl ?? string.Empty).Trim().TrimEnd('/').ToLowerInvariant();
        if (string.IsNullOrEmpty(normalized))
        {
            return string.Empty;
        }

        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(normalized));
        return "w_" + Convert.ToHexString(hash)[..12].ToLowerInvariant();
    }

    /// <summary>
    /// Builds a single legacy primary worker node from top-level <see cref="PluginConfiguration"/> fields.
    /// </summary>
    public static WorkerNodeConfig CreateLegacyPrimary(PluginConfiguration config)
    {
        string fallbackUrl = string.IsNullOrWhiteSpace(config.WorkerUrl)
            ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
            : config.WorkerUrl.Trim().TrimEnd('/');
        return new WorkerNodeConfig
        {
            Name = "Primary Worker",
            Url = fallbackUrl,
            ApiKey = config.WorkerApiKey,
            Priority = 0,
            MaxConcurrentJobs = Math.Max(1, config.MaxConcurrentJobs),
            MaxRealtimeSessions = config.MaxRealtimeSessions,
            AllowRealtime = true,
            AllowBatch = true,
            Enabled = true
        };
    }
}
