using Jellyfin.Plugin.AIUpscale.Configuration;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Lifecycle state of a pre-upscaling job tracked by the Jellyfin plugin.
/// </summary>
public enum UpscaleJobState
{
    Queued = 0,
    Analyzing = 1,
    Processing = 2,
    Paused = 3,
    Interrupted = 4,
    Muxing = 5,
    Finalizing = 6,
    Completed = 7,
    Failed = 8,
    Cancelled = 9,
    Staging = 10,
    Staged = 11
}

/// <summary>
/// Persistent representation of a pre-upscaling job stored in SQLite.
/// </summary>
public sealed class UpscaleJob
{
    public string Id { get; set; } = Guid.NewGuid().ToString("N");

    public Guid ItemId { get; set; }

    public string ItemName { get; set; } = string.Empty;

    public Guid RequestedByUserId { get; set; }

    public string SourcePath { get; set; } = string.Empty;

    public string OutputPath { get; set; } = string.Empty;

    public string ModelId { get; set; } = "lanczos_2x";

    public string Backend { get; set; } = "auto";

    public string Precision { get; set; } = "auto";

    public int TargetHeight { get; set; } = 1080;

    public int? TargetWidth { get; set; }

    public string Codec { get; set; } = "hevc_nvenc";

    public int Cq { get; set; } = 20;

    public string Preset { get; set; } = "p4";

    public int ChunkSeconds { get; set; } = 45;

    public int GpuIndex { get; set; }

    public string Deinterlace { get; set; } = "auto";

    public string BitDepth { get; set; } = "auto";

    public bool AllowCpuFallback { get; set; } = true;

    public OutputMode OutputMode { get; set; } = OutputMode.AlongsideAsVersion;

    public bool ReplaceOriginal { get; set; }

    public string TrashFolderName { get; set; } = ".aiupscale-trash";

    public int TrashRetentionDays { get; set; } = 7;

    public bool BypassScheduleWindow { get; set; } = true;

    public UpscaleJobState State { get; set; } = UpscaleJobState.Queued;

    public double ProgressPercent { get; set; }

    public int CompletedChunks { get; set; }

    public int TotalChunks { get; set; }

    public double AvgFps { get; set; }

    public double? EtaSeconds { get; set; }

    public string? ActiveBackend { get; set; }

    public string? ActiveDevice { get; set; }

    public string? ActivePrecision { get; set; }

    public string? ActiveEncoder { get; set; }

    public string? BackendWarning { get; set; }

    public string? Error { get; set; }

    public string? WorkerName { get; set; }

    public string? WorkerUrl { get; set; }

    public string? PreferredWorkerName { get; set; }

    public string? PreferredWorkerUrl { get; set; }

    public bool LibraryRefreshed { get; set; }

    public bool CacheCleaned { get; set; }

    public DateTime CreatedAtUtc { get; set; } = DateTime.UtcNow;

    public DateTime UpdatedAtUtc { get; set; } = DateTime.UtcNow;

    public DateTime? CompletedAtUtc { get; set; }

    public bool IsTerminal => State is UpscaleJobState.Completed or UpscaleJobState.Failed or UpscaleJobState.Cancelled;

    public bool IsActiveOnWorker => State is UpscaleJobState.Analyzing or UpscaleJobState.Processing or UpscaleJobState.Muxing or UpscaleJobState.Finalizing;

    /// <summary>
    /// Gets a value indicating whether this job currently occupies a GPU upscaling slot.
    /// Muxing and Finalizing release the GPU so the next job can start immediately.
    /// </summary>
    public bool ConsumesGpuSlot => State is UpscaleJobState.Analyzing or UpscaleJobState.Processing;

    /// <summary>
    /// Gets a value indicating whether this job is being pre-staged or is already staged on a worker's local cache.
    /// </summary>
    public bool IsPrefetchingOrStaged => State is UpscaleJobState.Staging or UpscaleJobState.Staged;

    public static UpscaleJobState ParseWorkerState(string? state) => (state ?? string.Empty).ToLowerInvariant() switch
    {
        "queued" => UpscaleJobState.Queued,
        "staging" => UpscaleJobState.Staging,
        "staged" => UpscaleJobState.Staged,
        "analyzing" => UpscaleJobState.Analyzing,
        "processing" => UpscaleJobState.Processing,
        "paused" => UpscaleJobState.Paused,
        "interrupted" => UpscaleJobState.Interrupted,
        "muxing" => UpscaleJobState.Muxing,
        "finalizing" => UpscaleJobState.Finalizing,
        "completed" => UpscaleJobState.Completed,
        "failed" => UpscaleJobState.Failed,
        "cancelled" => UpscaleJobState.Cancelled,
        _ => UpscaleJobState.Queued
    };
}
