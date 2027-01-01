using Jellyfin.Plugin.AIUpscale.Configuration;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Typed HTTP client contract for communicating with one or more Dockerized aiupscale-worker hosts.
/// </summary>
public interface IWorkerClient
{
    Task<WorkerHealthResponse> GetHealthAsync(CancellationToken cancellationToken = default);

    Task<WorkerHealthResponse> GetHealthAsync(string? workerUrl, CancellationToken cancellationToken = default)
        => GetHealthAsync(cancellationToken);

    Task<bool> IsHealthyAsync(CancellationToken cancellationToken = default);

    Task<WorkerGpuStatusResponse> GetGpuStatusAsync(
        bool probeEncoders = false,
        CancellationToken cancellationToken = default);

    Task<WorkerGpuStatusResponse> GetGpuStatusAsync(
        bool probeEncoders,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => GetGpuStatusAsync(probeEncoders, cancellationToken);

    async Task<List<WorkerNodeGpuStatus>> GetAllGpuStatusesAsync(
        bool probeEncoders = false,
        CancellationToken cancellationToken = default)
    {
        WorkerGpuStatusResponse single = await GetGpuStatusAsync(probeEncoders, cancellationToken).ConfigureAwait(false);
        return
        [
            new WorkerNodeGpuStatus
            {
                Name = "Primary Worker",
                Online = true,
                RuntimeTier = single.RuntimeTier,
                TensorRtVersion = single.TensorRtVersion,
                Gpus = single.Gpus,
                Warnings = single.Warnings
            }
        ];
    }

    Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken cancellationToken = default);

    Task<List<WorkerModelStatus>> GetModelsAsync(string? workerUrl, CancellationToken cancellationToken = default)
        => GetModelsAsync(cancellationToken);

    Task InstallModelAsync(string modelId, CancellationToken cancellationToken = default);

    Task InstallModelAsync(string modelId, string? workerUrl, CancellationToken cancellationToken = default)
        => InstallModelAsync(modelId, cancellationToken);

    Task DeleteModelAsync(string modelId, CancellationToken cancellationToken = default);

    Task DeleteModelAsync(string modelId, string? workerUrl, CancellationToken cancellationToken = default)
        => DeleteModelAsync(modelId, cancellationToken);

    Task BuildEngineAsync(
        string modelId,
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default);

    Task BuildEngineAsync(
        string modelId,
        int gpuIndex,
        string precision,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => BuildEngineAsync(modelId, gpuIndex, precision, cancellationToken);

    Task<WorkerBenchmarkResult> BenchmarkModelAsync(
        string modelId,
        string inputProfile = "720p",
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default);

    Task<WorkerBenchmarkResult> BenchmarkModelAsync(
        string modelId,
        string inputProfile,
        int gpuIndex,
        string precision,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => BenchmarkModelAsync(modelId, inputProfile, gpuIndex, precision, cancellationToken);

    Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken cancellationToken = default);

    Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(string? workerUrl, CancellationToken cancellationToken = default)
        => GetBenchmarksAsync(cancellationToken);

    Task<WorkerJobManifest> SubmitBatchJobAsync(
        WorkerCreateJobRequest request,
        CancellationToken cancellationToken = default);

    async Task<WorkerJobManifest> SubmitBatchJobAsync(
        WorkerCreateJobRequest request,
        WorkerNodeConfig? targetNode,
        CancellationToken cancellationToken = default)
    {
        WorkerJobManifest manifest = await SubmitBatchJobAsync(request, cancellationToken).ConfigureAwait(false);
        if (targetNode is not null)
        {
            manifest.WorkerName ??= targetNode.Name;
            manifest.WorkerUrl ??= targetNode.GetEffectiveUrl();
        }

        return manifest;
    }

    Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken cancellationToken = default);

    async Task<WorkerPoolJobsSnapshot> GetBatchJobsSnapshotAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerJobManifest> jobs = await GetBatchJobsAsync(cancellationToken).ConfigureAwait(false);
        return new WorkerPoolJobsSnapshot
        {
            Jobs = jobs
        };
    }

    Task<WorkerJobManifest?> GetBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default);

    Task<WorkerJobManifest?> GetBatchJobAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => GetBatchJobAsync(jobId, cancellationToken);

    Task<WorkerJobManifest?> PauseBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default);

    Task<WorkerJobManifest?> PauseBatchJobAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => PauseBatchJobAsync(jobId, cancellationToken);

    Task<WorkerJobManifest?> ResumeBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default);

    Task<WorkerJobManifest?> ResumeBatchJobAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => ResumeBatchJobAsync(jobId, cancellationToken);

    Task<bool> CancelBatchJobAsync(
        string jobId,
        bool deleteCache = false,
        CancellationToken cancellationToken = default);

    Task<bool> CancelBatchJobAsync(
        string jobId,
        bool deleteCache,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => CancelBatchJobAsync(jobId, deleteCache, cancellationToken);

    Task<WorkerPoolCacheSnapshot> GetAllWorkerCachesAsync(CancellationToken cancellationToken = default)
        => Task.FromResult(new WorkerPoolCacheSnapshot());

    Task<bool> DeleteWorkerCacheAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => CancelBatchJobAsync(jobId, deleteCache: true, workerUrl, cancellationToken);

    Task<bool> DeleteWorkerCacheAsync(
        string jobId,
        string? workerUrl,
        string? excludeNonce,
        CancellationToken cancellationToken = default)
        => DeleteWorkerCacheAsync(jobId, workerUrl, cancellationToken);

    Task<WorkerCacheTransferResult> TransferBatchJobCacheAsync(
        string jobId,
        string sourceWorkerUrl,
        string targetWorkerUrl,
        string sourcePath,
        string outputPath,
        bool deleteSourceAfterTransfer = true,
        CancellationToken cancellationToken = default)
        => Task.FromResult(new WorkerCacheTransferResult { JobId = jobId, Transferred = false });

    Task<WorkerVisualClassificationResult> ClassifyVisualAsync(
        string videoPath,
        int numSamples = 8,
        CancellationToken cancellationToken = default);

    Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(
        WorkerStartSessionRequest request,
        CancellationToken cancellationToken = default);

    Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(
        WorkerStartSessionRequest request,
        string? preferredWorker,
        CancellationToken cancellationToken = default)
        => StartRealtimeSessionAsync(request, cancellationToken);

    Task<WorkerRealtimeSessionInfo?> GetRealtimeSessionInfoAsync(
        string sessionId,
        CancellationToken cancellationToken = default)
        => Task.FromResult<WorkerRealtimeSessionInfo?>(null);

    Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(
        string sessionId,
        double positionSeconds,
        CancellationToken cancellationToken = default);

    Task<bool> StopRealtimeSessionAsync(
        string sessionId,
        CancellationToken cancellationToken = default);

    Task<bool> HeartbeatRealtimeSessionAsync(
        string sessionId,
        bool isPaused,
        CancellationToken cancellationToken = default)
        => Task.FromResult(true);

    async Task<(bool Alive, WorkerRealtimeSessionInfo? Telemetry)> HeartbeatRealtimeSessionWithInfoAsync(
        string sessionId,
        bool isPaused,
        CancellationToken cancellationToken = default)
    {
        bool alive = await HeartbeatRealtimeSessionAsync(sessionId, isPaused, cancellationToken).ConfigureAwait(false);
        if (!alive)
        {
            return (false, null);
        }

        WorkerRealtimeSessionInfo? info = await GetRealtimeSessionInfoAsync(sessionId, cancellationToken).ConfigureAwait(false);
        return (true, info);
    }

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
