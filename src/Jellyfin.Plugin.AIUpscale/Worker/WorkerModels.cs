using System.Text.Json.Serialization;

namespace Jellyfin.Plugin.AIUpscale.Worker;

public sealed class WorkerHealthResponse
{
    [JsonPropertyName("status")]
    public string Status { get; set; } = string.Empty;

    [JsonPropertyName("version")]
    public string Version { get; set; } = string.Empty;

    [JsonPropertyName("runtime_tier")]
    public string RuntimeTier { get; set; } = string.Empty;

    [JsonPropertyName("port")]
    public int Port { get; set; }

    [JsonPropertyName("python")]
    public string Python { get; set; } = string.Empty;

    [JsonPropertyName("tensorrt_version")]
    public string? TensorRtVersion { get; set; }

    [JsonPropertyName("ffmpeg_available")]
    public bool FfmpegAvailable { get; set; }

    [JsonPropertyName("ffprobe_available")]
    public bool FfprobeAvailable { get; set; }

    [JsonPropertyName("min_free_gb")]
    public double? MinFreeGb { get; set; }

    [JsonPropertyName("cache_free_gb")]
    public double? CacheFreeGb { get; set; }
}

public sealed class WorkerGpuCapabilities
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("uuid")]
    public string Uuid { get; set; } = string.Empty;

    [JsonPropertyName("compute_major")]
    public int ComputeMajor { get; set; }

    [JsonPropertyName("compute_minor")]
    public int ComputeMinor { get; set; }

    [JsonPropertyName("architecture")]
    public string Architecture { get; set; } = string.Empty;

    [JsonPropertyName("required_runtime_tier")]
    public string RequiredRuntimeTier { get; set; } = string.Empty;

    [JsonPropertyName("tier_compatible")]
    public bool TierCompatible { get; set; }

    [JsonPropertyName("tier_warning")]
    public string? TierWarning { get; set; }

    [JsonPropertyName("total_vram_mb")]
    public int TotalVramMb { get; set; }

    [JsonPropertyName("free_vram_mb")]
    public int FreeVramMb { get; set; }

    [JsonPropertyName("recommended_precision")]
    public string RecommendedPrecision { get; set; } = "fp16";

    [JsonPropertyName("nvenc_codecs")]
    public List<string> NvencCodecs { get; set; } = [];

    [JsonPropertyName("nvenc_session_limit")]
    public int? NvencSessionLimit { get; set; }

    [JsonPropertyName("utilization_gpu")]
    public int UtilizationGpu { get; set; }

    [JsonPropertyName("temperature_c")]
    public int? TemperatureC { get; set; }

    [JsonPropertyName("worker_name")]
    public string? WorkerName { get; set; }

    [JsonPropertyName("worker_url")]
    public string? WorkerUrl { get; set; }
}

public sealed class WorkerGpuStatusResponse
{
    [JsonPropertyName("runtime_tier")]
    public string RuntimeTier { get; set; } = string.Empty;

    [JsonPropertyName("tensorrt_version")]
    public string? TensorRtVersion { get; set; }

    [JsonPropertyName("gpus")]
    public List<WorkerGpuCapabilities> Gpus { get; set; } = [];

    [JsonPropertyName("warnings")]
    public List<string> Warnings { get; set; } = [];

    [JsonPropertyName("workers")]
    public List<WorkerNodeGpuStatus> Workers { get; set; } = [];
}

public sealed class WorkerNodeGpuStatus
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("url")]
    public string Url { get; set; } = string.Empty;

    [JsonPropertyName("online")]
    public bool Online { get; set; }

    [JsonPropertyName("runtime_tier")]
    public string RuntimeTier { get; set; } = string.Empty;

    [JsonPropertyName("tensorrt_version")]
    public string? TensorRtVersion { get; set; }

    [JsonPropertyName("gpus")]
    public List<WorkerGpuCapabilities> Gpus { get; set; } = [];

    [JsonPropertyName("warnings")]
    public List<string> Warnings { get; set; } = [];

    [JsonPropertyName("error")]
    public string? Error { get; set; }
}

public sealed class WorkerModelSpec
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("architecture")]
    public string Architecture { get; set; } = string.Empty;

    [JsonPropertyName("scale")]
    public int Scale { get; set; } = 2;

    [JsonPropertyName("content_type")]
    public string ContentType { get; set; } = "general";

    [JsonPropertyName("speed_tier")]
    public string SpeedTier { get; set; } = "quality";

    [JsonPropertyName("degradation_tags")]
    public List<string> DegradationTags { get; set; } = [];

    [JsonPropertyName("license")]
    public string License { get; set; } = string.Empty;

    [JsonPropertyName("non_commercial")]
    public bool NonCommercial { get; set; }

    [JsonPropertyName("builtin")]
    public bool Builtin { get; set; }

    [JsonPropertyName("description")]
    public string Description { get; set; } = string.Empty;
}

public sealed class WorkerModelStatus
{
    [JsonPropertyName("spec")]
    public WorkerModelSpec Spec { get; set; } = new();

    [JsonPropertyName("installed")]
    public bool Installed { get; set; }

    [JsonPropertyName("local_path")]
    public string? LocalPath { get; set; }

    [JsonPropertyName("engine_ready")]
    public bool EngineReady { get; set; }

    [JsonPropertyName("engine_path")]
    public string? EnginePath { get; set; }
}

public sealed class WorkerModelListResponse
{
    [JsonPropertyName("models")]
    public List<WorkerModelStatus> Models { get; set; } = [];
}

public sealed class WorkerBenchmarkResult
{
    [JsonPropertyName("model_id")]
    public string ModelId { get; set; } = string.Empty;

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = string.Empty;

    [JsonPropertyName("precision")]
    public string Precision { get; set; } = string.Empty;

    [JsonPropertyName("gpu_uuid")]
    public string GpuUuid { get; set; } = string.Empty;

    [JsonPropertyName("gpu_name")]
    public string GpuName { get; set; } = string.Empty;

    [JsonPropertyName("input_label")]
    public string InputLabel { get; set; } = string.Empty;

    [JsonPropertyName("fps")]
    public double Fps { get; set; }

    [JsonPropertyName("ms_per_frame")]
    public double MsPerFrame { get; set; }

    [JsonPropertyName("realtime_24fps")]
    public bool Realtime24Fps { get; set; }

    [JsonPropertyName("realtime_30fps")]
    public bool Realtime30Fps { get; set; }

    [JsonPropertyName("realtime_60fps")]
    public bool Realtime60Fps { get; set; }
}

public sealed class WorkerBenchmarkListResponse
{
    [JsonPropertyName("benchmarks")]
    public List<WorkerBenchmarkResult> Benchmarks { get; set; } = [];
}

public sealed class WorkerJobSettings
{
    [JsonPropertyName("model_id")]
    public string ModelId { get; set; } = "lanczos_2x";

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = "auto";

    [JsonPropertyName("precision")]
    public string Precision { get; set; } = "auto";

    [JsonPropertyName("target_height")]
    public int TargetHeight { get; set; } = 1080;

    [JsonPropertyName("target_width")]
    public int? TargetWidth { get; set; }

    [JsonPropertyName("codec")]
    public string Codec { get; set; } = "hevc_nvenc";

    [JsonPropertyName("cq")]
    public int Cq { get; set; } = 20;

    [JsonPropertyName("preset")]
    public string Preset { get; set; } = "p4";

    [JsonPropertyName("chunk_seconds")]
    public int ChunkSeconds { get; set; } = 45;

    [JsonPropertyName("allow_cpu_fallback")]
    public bool AllowCpuFallback { get; set; } = true;

    [JsonPropertyName("gpu_index")]
    public int GpuIndex { get; set; }

    [JsonPropertyName("deinterlace")]
    public string Deinterlace { get; set; } = "auto";

    [JsonPropertyName("bit_depth")]
    public string BitDepth { get; set; } = "auto";

    [JsonPropertyName("replace_original")]
    public bool ReplaceOriginal { get; set; }

    [JsonPropertyName("trash_folder_name")]
    public string TrashFolderName { get; set; } = ".aiupscale-trash";

    [JsonPropertyName("trash_retention_days")]
    public int TrashRetentionDays { get; set; } = 7;
}

public sealed class WorkerCreateJobRequest
{
    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("source_path")]
    public string SourcePath { get; set; } = string.Empty;

    [JsonPropertyName("output_path")]
    public string OutputPath { get; set; } = string.Empty;

    [JsonPropertyName("settings")]
    public WorkerJobSettings Settings { get; set; } = new();

    [JsonPropertyName("auto_start")]
    public bool AutoStart { get; set; } = true;

    [JsonPropertyName("stage_only")]
    public bool StageOnly { get; set; }
}

public sealed class WorkerChunkSpec
{
    [JsonPropertyName("index")]
    public int Index { get; set; }

    [JsonPropertyName("status")]
    public string Status { get; set; } = "pending";
}

public sealed class WorkerJobManifest
{
    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("state")]
    public string State { get; set; } = "queued";

    [JsonPropertyName("output_path")]
    public string OutputPath { get; set; } = string.Empty;

    [JsonPropertyName("progress_percent")]
    public double ProgressPercent { get; set; }

    [JsonPropertyName("avg_fps")]
    public double AvgFps { get; set; }

    [JsonPropertyName("eta_seconds")]
    public double? EtaSeconds { get; set; }

    [JsonPropertyName("active_backend")]
    public string? ActiveBackend { get; set; }

    [JsonPropertyName("active_device")]
    public string? ActiveDevice { get; set; }

    [JsonPropertyName("active_precision")]
    public string? ActivePrecision { get; set; }

    [JsonPropertyName("active_encoder")]
    public string? ActiveEncoder { get; set; }

    [JsonPropertyName("backend_warning")]
    public string? BackendWarning { get; set; }

    [JsonPropertyName("error")]
    public string? Error { get; set; }

    [JsonPropertyName("chunks")]
    public List<WorkerChunkSpec> Chunks { get; set; } = [];

    [JsonIgnore]
    public string? WorkerName { get; set; }

    [JsonIgnore]
    public string? WorkerUrl { get; set; }
}

public sealed class WorkerPoolJobsSnapshot
{
    public List<WorkerJobManifest> Jobs { get; init; } = [];

    public HashSet<string> OnlineWorkerUrls { get; init; } = new(StringComparer.OrdinalIgnoreCase);

    public HashSet<string> OfflineWorkerUrls { get; init; } = new(StringComparer.OrdinalIgnoreCase);
}

public sealed class WorkerJobListResponse
{
    [JsonPropertyName("jobs")]
    public List<WorkerJobManifest> Jobs { get; set; } = [];
}

public sealed class WorkerCacheEntry
{
    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("state")]
    public string State { get; set; } = "interrupted";

    [JsonPropertyName("source_path")]
    public string SourcePath { get; set; } = string.Empty;

    [JsonPropertyName("output_path")]
    public string OutputPath { get; set; } = string.Empty;

    [JsonPropertyName("source_exists")]
    public bool SourceExists { get; set; }

    [JsonPropertyName("completed_chunks")]
    public int CompletedChunks { get; set; }

    [JsonPropertyName("total_chunks")]
    public int TotalChunks { get; set; }

    [JsonPropertyName("progress_percent")]
    public double ProgressPercent { get; set; }

    [JsonPropertyName("cache_size_bytes")]
    public long CacheSizeBytes { get; set; }

    [JsonPropertyName("is_running")]
    public bool IsRunning { get; set; }

    [JsonPropertyName("resumable")]
    public bool Resumable { get; set; }

    [JsonPropertyName("settings")]
    public WorkerJobSettings Settings { get; set; } = new();

    [JsonPropertyName("active_backend")]
    public string? ActiveBackend { get; set; }

    [JsonPropertyName("active_device")]
    public string? ActiveDevice { get; set; }

    [JsonPropertyName("active_precision")]
    public string? ActivePrecision { get; set; }

    [JsonPropertyName("active_encoder")]
    public string? ActiveEncoder { get; set; }

    [JsonPropertyName("error")]
    public string? Error { get; set; }

    [JsonPropertyName("created_at")]
    public string? CreatedAt { get; set; }

    [JsonPropertyName("updated_at")]
    public string? UpdatedAt { get; set; }

    [JsonIgnore]
    public string WorkerName { get; set; } = string.Empty;

    [JsonIgnore]
    public string WorkerUrl { get; set; } = string.Empty;

    [JsonIgnore]
    public string JellyfinSourcePath { get; set; } = string.Empty;

    [JsonIgnore]
    public string JellyfinOutputPath { get; set; } = string.Empty;
}

public sealed class WorkerCacheListResponse
{
    [JsonPropertyName("entries")]
    public List<WorkerCacheEntry> Entries { get; set; } = [];

    [JsonPropertyName("total_bytes")]
    public long TotalBytes { get; set; }
}

public sealed class WorkerPoolCacheSnapshot
{
    public List<WorkerCacheEntry> Entries { get; init; } = [];

    public long TotalBytes { get; init; }

    public int WorkersScanned { get; init; }

    public List<string> OfflineWorkers { get; init; } = [];
}

public sealed class WorkerCacheTransferResult
{
    [JsonIgnore]
    public bool Transferred { get; set; }

    [JsonIgnore]
    public bool SourceHadNoCache { get; set; }

    [JsonPropertyName("job_id")]
    public string JobId { get; set; } = string.Empty;

    [JsonPropertyName("state")]
    public string? State { get; set; }

    [JsonPropertyName("completed_chunks")]
    public int CompletedChunks { get; set; }

    [JsonPropertyName("total_chunks")]
    public int TotalChunks { get; set; }

    [JsonPropertyName("progress_percent")]
    public double ProgressPercent { get; set; }

    [JsonPropertyName("transferred_files")]
    public int TransferredFiles { get; set; }

    [JsonPropertyName("transferred_bytes")]
    public long TransferredBytes { get; set; }

    [JsonPropertyName("transfer_nonce")]
    public string? TransferNonce { get; set; }

    [JsonIgnore]
    public string? Error { get; set; }
}

public sealed class WorkerVisualClassificationResult
{
    [JsonPropertyName("classification")]
    public string Classification { get; set; } = "uncertain";

    [JsonPropertyName("animation_probability")]
    public double AnimationProbability { get; set; }

    [JsonPropertyName("frames_sampled")]
    public int FramesSampled { get; set; }

    [JsonPropertyName("flat_region_ratio")]
    public double FlatRegionRatio { get; set; }

    [JsonPropertyName("palette_concentration")]
    public double PaletteConcentration { get; set; }

    [JsonPropertyName("reason")]
    public string Reason { get; set; } = string.Empty;
}

/// <summary>
/// Shared abstract base contract for worker media-processing requests (real-time sessions and frame previews).
/// </summary>
public abstract class WorkerMediaRequestBase
{
    [JsonPropertyName("source_path")]
    public string SourcePath { get; set; } = string.Empty;

    [JsonPropertyName("model_id")]
    public string ModelId { get; set; } = "lanczos_2x";

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = "auto";

    [JsonPropertyName("precision")]
    public string Precision { get; set; } = "auto";

    [JsonPropertyName("target_height")]
    public int TargetHeight { get; set; } = 1080;

    [JsonPropertyName("target_width")]
    public int? TargetWidth { get; set; }

    [JsonPropertyName("deinterlace")]
    public string Deinterlace { get; set; } = "auto";

    [JsonPropertyName("gpu_index")]
    public int GpuIndex { get; set; }
}

public sealed class WorkerStartSessionRequest : WorkerMediaRequestBase
{
    [JsonPropertyName("start_seconds")]
    public double StartSeconds { get; set; }

    [JsonPropertyName("codec")]
    public string Codec { get; set; } = "h264_nvenc";

    [JsonPropertyName("cq")]
    public int Cq { get; set; } = 22;

    [JsonPropertyName("preset")]
    public string Preset { get; set; } = "p2";

    [JsonPropertyName("audio_policy")]
    public string AudioPolicy { get; set; } = "copy";

    [JsonPropertyName("audio_stream_index")]
    public int? AudioStreamIndex { get; set; }

    [JsonPropertyName("burn_subtitle_index")]
    public int? BurnSubtitleIndex { get; set; }

    [JsonPropertyName("allow_cpu_fallback")]
    public bool AllowCpuFallback { get; set; } = true;

    [JsonPropertyName("dedup_mode")]
    public string DedupMode { get; set; } = "auto";

    [JsonPropertyName("duration_seconds")]
    public double? DurationSeconds { get; set; }

    [JsonPropertyName("lookahead_segments")]
    public int LookaheadSegments { get; set; } = 1;
}

public sealed class WorkerRealtimeSessionInfo
{
    [JsonPropertyName("session_id")]
    public string SessionId { get; set; } = string.Empty;

    [JsonPropertyName("source_path")]
    public string SourcePath { get; set; } = string.Empty;

    [JsonPropertyName("model_id")]
    public string ModelId { get; set; } = string.Empty;

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = string.Empty;

    [JsonPropertyName("precision")]
    public string Precision { get; set; } = string.Empty;

    [JsonPropertyName("state")]
    public string State { get; set; } = string.Empty;

    [JsonPropertyName("start_seconds")]
    public double StartSeconds { get; set; }

    [JsonPropertyName("source_width")]
    public int SourceWidth { get; set; }

    [JsonPropertyName("source_height")]
    public int SourceHeight { get; set; }

    [JsonPropertyName("output_width")]
    public int OutputWidth { get; set; }

    [JsonPropertyName("output_height")]
    public int OutputHeight { get; set; }

    [JsonPropertyName("fps")]
    public double Fps { get; set; }

    [JsonPropertyName("frames_processed")]
    public int FramesProcessed { get; set; }

    [JsonPropertyName("frames_reused")]
    public int FramesReused { get; set; }

    [JsonPropertyName("avg_fps")]
    public double AvgFps { get; set; }

    [JsonPropertyName("live_fps")]
    public double LiveFps { get; set; }

    [JsonPropertyName("output_pix_fmt")]
    public string OutputPixFmt { get; set; } = "rgb24";

    [JsonPropertyName("effective_batch_size")]
    public int EffectiveBatchSize { get; set; } = 1;

    [JsonPropertyName("playlist_file")]
    public string PlaylistFile { get; set; } = "index.m3u8";

    [JsonPropertyName("duration_seconds")]
    public double DurationSeconds { get; set; }

    [JsonPropertyName("segment_seconds")]
    public double SegmentSeconds { get; set; } = 2.0;

    [JsonPropertyName("total_segments")]
    public int TotalSegments { get; set; }

    [JsonPropertyName("vod_timeline")]
    public bool VodTimeline { get; set; }

    [JsonPropertyName("error")]
    public string? Error { get; set; }

    [JsonIgnore]
    public string? WorkerName { get; set; }

    [JsonIgnore]
    public string? WorkerUrl { get; set; }
}

public sealed class WorkerPreviewRequest : WorkerMediaRequestBase
{
    [JsonPropertyName("timestamp_seconds")]
    public double? TimestampSeconds { get; set; }

    [JsonPropertyName("image_format")]
    public string ImageFormat { get; set; } = "png";
}

public sealed class WorkerHeartbeatResponse
{
    [JsonPropertyName("session_id")]
    public string SessionId { get; set; } = string.Empty;

    [JsonPropertyName("alive")]
    public bool Alive { get; set; }

    [JsonPropertyName("paused")]
    public bool Paused { get; set; }

    [JsonPropertyName("state")]
    public string? State { get; set; }

    [JsonPropertyName("backend")]
    public string? Backend { get; set; }

    [JsonPropertyName("fps")]
    public double Fps { get; set; }

    [JsonPropertyName("avg_fps")]
    public double AvgFps { get; set; }

    [JsonPropertyName("live_fps")]
    public double LiveFps { get; set; }

    [JsonPropertyName("frames_processed")]
    public int FramesProcessed { get; set; }

    [JsonPropertyName("frames_reused")]
    public int FramesReused { get; set; }
}

public sealed class WorkerPreviewResult
{
    [JsonPropertyName("original_base64")]
    public string OriginalBase64 { get; set; } = string.Empty;

    [JsonPropertyName("upscaled_base64")]
    public string UpscaledBase64 { get; set; } = string.Empty;

    [JsonPropertyName("mime_type")]
    public string MimeType { get; set; } = "image/png";

    [JsonPropertyName("timestamp_seconds")]
    public double TimestampSeconds { get; set; }

    [JsonPropertyName("source_width")]
    public int SourceWidth { get; set; }

    [JsonPropertyName("source_height")]
    public int SourceHeight { get; set; }

    [JsonPropertyName("output_width")]
    public int OutputWidth { get; set; }

    [JsonPropertyName("output_height")]
    public int OutputHeight { get; set; }

    [JsonPropertyName("model_id")]
    public string ModelId { get; set; } = string.Empty;

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = string.Empty;

    [JsonPropertyName("inference_ms")]
    public double InferenceMs { get; set; }
}

public sealed class WorkerPoolNodeStatus
{
    public string WorkerId { get; init; } = string.Empty;

    public string Name { get; init; } = string.Empty;

    public string Url { get; init; } = string.Empty;

    public int Priority { get; init; }

    public int MaxConcurrentJobs { get; init; } = 1;

    public int MaxRealtimeSessions { get; init; }

    public int MaxTargetHeight { get; init; }

    public int GpuIndex { get; init; } = -1;

    public string? Precision { get; init; }

    public string? PreferredCodec { get; init; }

    public string? PreferredPreset { get; init; }

    public int ChunkSeconds { get; init; }

    public bool? AllowCpuEncodeFallback { get; init; }

    public string? Notes { get; init; }

    public bool AllowRealtime { get; init; }

    public bool AllowBatch { get; init; }

    public bool Enabled { get; init; } = true;

    public bool Online { get; init; }

    public bool? AuthValid { get; init; }

    public double? LatencyMs { get; init; }

    public string? Version { get; init; }

    public string? RuntimeTier { get; init; }

    public string? TensorRtVersion { get; init; }

    public double? CacheFreeGb { get; init; }

    public double? MinFreeGb { get; init; }

    public int GpuCount { get; init; }

    public List<string> GpuNames { get; init; } = [];

    public int ActiveBatchJobs { get; init; }

    public int ActiveRealtimeSessions { get; init; }

    public int PathMappingCount { get; init; }

    public string? Error { get; init; }
}

/// <summary>
/// Safe playback-facing summary of an available real-time AI upscale worker host
/// (omitting internal host URLs for non-admin callers).
/// </summary>
public sealed class RealtimeWorkerOptionDto
{
    public string WorkerId { get; init; } = string.Empty;

    public string Name { get; init; } = string.Empty;

    public string Url { get; init; } = string.Empty;

    public bool Online { get; init; }

    public bool AllowRealtime { get; init; }

    public bool Available { get; init; }

    public List<string> GpuNames { get; init; } = [];

    public double? LatencyMs { get; init; }

    public int ActiveRealtimeSessions { get; init; }

    public int MaxRealtimeSessions { get; init; }

    public bool IsDefault { get; init; }

    public bool IsActiveForCurrentItem { get; init; }
}

public sealed class WorkerStreamAsset
{
    public byte[] Content { get; init; } = [];

    public string ContentType { get; init; } = "application/octet-stream";
}

/// <summary>
/// Streaming HTTP response wrapper returned for real-time HLS media segments so
/// ASP.NET Core streams bytes directly without buffering multi-MB chunks onto the LOH.
/// </summary>
public sealed class WorkerStreamResponse : IDisposable, IAsyncDisposable
{
    private readonly IDisposable[] _ownedResources;
    private bool _disposed;

    public WorkerStreamResponse(
        Stream stream,
        string contentType,
        long? contentLength = null,
        params IDisposable[] ownedResources)
    {
        Stream = stream;
        ContentType = contentType;
        ContentLength = contentLength;
        _ownedResources = ownedResources;
    }

    public Stream Stream { get; }

    public string ContentType { get; }

    public long? ContentLength { get; }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Stream.Dispose();
        foreach (IDisposable resource in _ownedResources)
        {
            resource.Dispose();
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        await Stream.DisposeAsync().ConfigureAwait(false);
        foreach (IDisposable resource in _ownedResources)
        {
            resource.Dispose();
        }
    }
}

/// <summary>
/// Event payload pushed by the worker over <c>WS /events</c>.
/// </summary>
public sealed class WorkerEventMessage
{
    [JsonPropertyName("event")]
    public string Event { get; set; } = string.Empty;

    [JsonPropertyName("job_id")]
    public string? JobId { get; set; }

    [JsonPropertyName("state")]
    public string? State { get; set; }

    [JsonPropertyName("progress_percent")]
    public double? ProgressPercent { get; set; }

    [JsonPropertyName("completed_chunks")]
    public int? CompletedChunks { get; set; }

    [JsonPropertyName("total_chunks")]
    public int? TotalChunks { get; set; }

    [JsonPropertyName("avg_fps")]
    public double? AvgFps { get; set; }

    [JsonPropertyName("eta_seconds")]
    public double? EtaSeconds { get; set; }

    [JsonPropertyName("active_backend")]
    public string? ActiveBackend { get; set; }

    [JsonPropertyName("active_device")]
    public string? ActiveDevice { get; set; }

    [JsonPropertyName("active_precision")]
    public string? ActivePrecision { get; set; }

    [JsonPropertyName("active_encoder")]
    public string? ActiveEncoder { get; set; }

    [JsonPropertyName("backend_warning")]
    public string? BackendWarning { get; set; }

    [JsonPropertyName("error")]
    public string? Error { get; set; }

    [JsonIgnore]
    public string? WorkerName { get; set; }

    [JsonIgnore]
    public string? WorkerUrl { get; set; }
}
