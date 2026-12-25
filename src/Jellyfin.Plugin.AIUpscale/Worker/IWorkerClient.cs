namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Typed HTTP client contract for communicating with the Dockerized aiupscale-worker container.
/// </summary>
public interface IWorkerClient
{
    Task<WorkerHealthResponse> GetHealthAsync(CancellationToken cancellationToken = default);

    Task<bool> IsHealthyAsync(CancellationToken cancellationToken = default);

    Task<WorkerGpuStatusResponse> GetGpuStatusAsync(
        bool probeEncoders = false,
        CancellationToken cancellationToken = default);

    Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken cancellationToken = default);

    Task InstallModelAsync(string modelId, CancellationToken cancellationToken = default);

    Task DeleteModelAsync(string modelId, CancellationToken cancellationToken = default);

    Task BuildEngineAsync(
        string modelId,
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default);

    Task<WorkerBenchmarkResult> BenchmarkModelAsync(
        string modelId,
        string inputProfile = "720p",
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default);

    Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken cancellationToken = default);

    Task<WorkerJobManifest> SubmitBatchJobAsync(
        WorkerCreateJobRequest request,
        CancellationToken cancellationToken = default);

    Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken cancellationToken = default);

    Task<WorkerJobManifest?> GetBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default);

    Task<WorkerJobManifest?> PauseBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default);

    Task<WorkerJobManifest?> ResumeBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default);

    Task<bool> CancelBatchJobAsync(
        string jobId,
        bool deleteCache = false,
        CancellationToken cancellationToken = default);

    Task<WorkerVisualClassificationResult> ClassifyVisualAsync(
        string videoPath,
        int numSamples = 8,
        CancellationToken cancellationToken = default);

    Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(
        WorkerStartSessionRequest request,
        CancellationToken cancellationToken = default);

    Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(
        string sessionId,
        double positionSeconds,
        CancellationToken cancellationToken = default);

    Task<bool> StopRealtimeSessionAsync(
        string sessionId,
        CancellationToken cancellationToken = default);

    Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(
        string sessionId,
        string filename,
        CancellationToken cancellationToken = default);

    async Task<WorkerStreamResponse?> OpenRealtimeStreamAssetAsync(
        string sessionId,
        string filename,
        CancellationToken cancellationToken = default)
    {
        WorkerStreamAsset? asset = await GetRealtimeStreamAssetAsync(sessionId, filename, cancellationToken)
            .ConfigureAwait(false);
        return asset is null
            ? null
            : new WorkerStreamResponse(new MemoryStream(asset.Content, writable: false), asset.ContentType, asset.Content.Length);
    }

    Task<WorkerPreviewResult> PreviewFrameAsync(
        WorkerPreviewRequest request,
        CancellationToken cancellationToken = default)
        => Task.FromResult(new WorkerPreviewResult
        {
            ModelId = request.ModelId,
            OutputHeight = request.TargetHeight
        });
}
