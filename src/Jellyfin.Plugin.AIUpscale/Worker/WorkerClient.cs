using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Default HTTP client communicating with one or more Dockerized aiupscale-worker hosts
/// with sticky job/session routing, per-host path mapping translation, and automatic failover.
/// </summary>
public sealed class WorkerClient : IWorkerClient
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private readonly IHttpClientFactory _httpClientFactory;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly WorkerPoolRouter? _poolRouter;
    private readonly ILogger<WorkerClient> _logger;
    private readonly ConcurrentDictionary<string, WorkerNodeConfig> _jobWorkerMap = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, WorkerNodeConfig> _sessionWorkerMap = new(StringComparer.Ordinal);

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkerClient"/> class.
    /// </summary>
    public WorkerClient(
        IHttpClientFactory httpClientFactory,
        WorkerPoolRouter poolRouter,
        ILogger<WorkerClient> logger)
        : this(
            httpClientFactory,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger,
            poolRouter)
    {
    }

    internal WorkerClient(
        IHttpClientFactory httpClientFactory,
        Func<PluginConfiguration> configProvider,
        ILogger<WorkerClient> logger,
        WorkerPoolRouter? poolRouter = null)
    {
        _httpClientFactory = httpClientFactory;
        _configProvider = configProvider;
        _poolRouter = poolRouter;
        _logger = logger;
    }

    private HttpClient CreateClient(TimeSpan? overrideTimeout = null)
    {
        PluginConfiguration config = _configProvider();
        HttpClient client = _httpClientFactory.CreateClient(PluginServiceRegistrator.WorkerHttpClientName);
        client.Timeout = overrideTimeout ?? TimeSpan.FromSeconds(Math.Clamp(config.WorkerTimeoutSeconds, 3, 600));
        return client;
    }

    private WorkerNodeConfig? ResolveNodeByUrl(string? workerUrl)
    {
        if (string.IsNullOrWhiteSpace(workerUrl))
        {
            return null;
        }

        WorkerNodeConfig? configured = _poolRouter?.ResolveNode(workerUrl);
        if (configured is not null)
        {
            return configured;
        }

        string normalized = workerUrl.Trim().TrimEnd('/');
        return new WorkerNodeConfig
        {
            Name = normalized,
            Url = normalized,
            ApiKey = _configProvider().WorkerApiKey,
            Enabled = true
        };
    }

    private async Task<WorkerNodeConfig?> ResolveControlNodeAsync(
        string? workerUrl,
        CancellationToken cancellationToken)
    {
        if (!string.IsNullOrWhiteSpace(workerUrl))
        {
            return ResolveNodeByUrl(workerUrl);
        }

        if (_poolRouter is not null)
        {
            return await _poolRouter.SelectAnyOnlineWorkerAsync(cancellationToken).ConfigureAwait(false);
        }

        return null;
    }

    private HttpRequestMessage CreateRequest(
        HttpMethod method,
        string relativePath,
        object? jsonBody = null,
        WorkerNodeConfig? targetNode = null)
    {
        PluginConfiguration config = _configProvider();
        string baseUrl = targetNode is not null && !string.IsNullOrWhiteSpace(targetNode.Url)
            ? targetNode.GetEffectiveUrl()
            : (string.IsNullOrWhiteSpace(config.WorkerUrl)
                ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
                : config.WorkerUrl.Trim().TrimEnd('/'));
        string apiKey = targetNode is not null && !string.IsNullOrWhiteSpace(targetNode.ApiKey)
            ? targetNode.ApiKey
            : config.WorkerApiKey;

        Uri uri = new(new Uri(baseUrl + "/"), relativePath.TrimStart('/'));
        var req = new HttpRequestMessage(method, uri);
        if (!string.IsNullOrWhiteSpace(apiKey))
        {
            req.Headers.Add("X-API-Key", apiKey);
        }

        if (jsonBody is not null)
        {
            req.Content = JsonContent.Create(jsonBody, options: JsonOptions);
        }

        return req;
    }

    private async Task<T> SendAndReadJsonAsync<T>(
        HttpMethod method,
        string relativePath,
        object? body = null,
        TimeSpan? timeout = null,
        WorkerNodeConfig? targetNode = null,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient(timeout);
        using HttpRequestMessage request = CreateRequest(method, relativePath, body, targetNode);
        using HttpResponseMessage response = await client.SendAsync(request, cancellationToken).ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(response, cancellationToken).ConfigureAwait(false);

        T? parsed = await response.Content
            .ReadFromJsonAsync<T>(JsonOptions, cancellationToken)
            .ConfigureAwait(false);
        return parsed ?? throw new InvalidOperationException($"Worker returned empty JSON for {relativePath}.");
    }

    private static async Task EnsureSuccessWithDetailAsync(
        HttpResponseMessage response,
        CancellationToken cancellationToken)
    {
        if (response.IsSuccessStatusCode)
        {
            return;
        }

        string detail = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        throw new HttpRequestException(
            $"Worker request failed with HTTP {(int)response.StatusCode}: {detail}",
            null,
            response.StatusCode);
    }

    private static WorkerCreateJobRequest TranslateJobPaths(WorkerCreateJobRequest request, WorkerNodeConfig? node)
    {
        if (node?.PathMappings is not { Count: > 0 })
        {
            return request;
        }

        return new WorkerCreateJobRequest
        {
            JobId = request.JobId,
            SourcePath = WorkerPathMapping.TranslatePath(request.SourcePath, node.PathMappings),
            OutputPath = WorkerPathMapping.TranslatePath(request.OutputPath, node.PathMappings),
            Settings = request.Settings,
            AutoStart = request.AutoStart
        };
    }

    private static WorkerStartSessionRequest ApplySessionNodeOverrides(WorkerStartSessionRequest request, WorkerNodeConfig? node)
    {
        if (node is null)
        {
            return request;
        }

        bool hasPathMappings = node.PathMappings is { Count: > 0 };
        bool hasGpuOverride = node.GpuIndex >= 0;
        bool hasPrecisionOverride = !string.IsNullOrWhiteSpace(node.Precision);
        bool hasCpuOverride = node.AllowCpuEncodeFallback.HasValue;

        if (!hasPathMappings && !hasGpuOverride && !hasPrecisionOverride && !hasCpuOverride)
        {
            return request;
        }

        return new WorkerStartSessionRequest
        {
            SourcePath = hasPathMappings
                ? WorkerPathMapping.TranslatePath(request.SourcePath, node.PathMappings)
                : request.SourcePath,
            ModelId = request.ModelId,
            Backend = request.Backend,
            Precision = hasPrecisionOverride ? node.Precision.Trim() : request.Precision,
            TargetHeight = request.TargetHeight,
            TargetWidth = request.TargetWidth,
            StartSeconds = request.StartSeconds,
            Codec = request.Codec,
            Cq = request.Cq,
            Preset = request.Preset,
            AudioPolicy = request.AudioPolicy,
            AudioStreamIndex = request.AudioStreamIndex,
            BurnSubtitleIndex = request.BurnSubtitleIndex,
            GpuIndex = hasGpuOverride ? node.GpuIndex : request.GpuIndex,
            AllowCpuFallback = hasCpuOverride ? node.AllowCpuEncodeFallback!.Value : request.AllowCpuFallback,
            Deinterlace = request.Deinterlace,
            DedupMode = request.DedupMode,
            DurationSeconds = request.DurationSeconds,
            LookaheadSegments = request.LookaheadSegments
        };
    }

    private static WorkerPreviewRequest TranslatePreviewPaths(WorkerPreviewRequest request, WorkerNodeConfig? node)
    {
        if (node?.PathMappings is not { Count: > 0 })
        {
            return request;
        }

        return new WorkerPreviewRequest
        {
            SourcePath = WorkerPathMapping.TranslatePath(request.SourcePath, node.PathMappings),
            ModelId = request.ModelId,
            Backend = request.Backend,
            Precision = request.Precision,
            TargetHeight = request.TargetHeight,
            TargetWidth = request.TargetWidth,
            TimestampSeconds = request.TimestampSeconds,
            Deinterlace = request.Deinterlace,
            GpuIndex = request.GpuIndex,
            ImageFormat = request.ImageFormat
        };
    }

    /// <inheritdoc />
    public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken cancellationToken = default)
        => GetHealthAsync(workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task<WorkerHealthResponse> GetHealthAsync(
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        return await SendAndReadJsonAsync<WorkerHealthResponse>(
            HttpMethod.Get,
            "health",
            timeout: TimeSpan.FromSeconds(5),
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<bool> IsHealthyAsync(CancellationToken cancellationToken = default)
    {
        if (_poolRouter is not null && _poolRouter.GetConfiguredNodes().Count > 1)
        {
            try
            {
                List<WorkerPoolNodeStatus> statuses = await _poolRouter
                    .GetPoolStatusAsync(forceRefresh: false, cancellationToken)
                    .ConfigureAwait(false);
                return statuses.Any(s => s.Online);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Worker pool health check failed.");
                return false;
            }
        }

        try
        {
            WorkerHealthResponse health = await GetHealthAsync(cancellationToken).ConfigureAwait(false);
            return string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Worker health check returned unhealthy.");
            return false;
        }
    }

    /// <inheritdoc />
    public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(
        bool probeEncoders = false,
        CancellationToken cancellationToken = default)
        => GetGpuStatusAsync(probeEncoders, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task<WorkerGpuStatusResponse> GetGpuStatusAsync(
        bool probeEncoders,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        WorkerGpuStatusResponse res = await SendAndReadJsonAsync<WorkerGpuStatusResponse>(
            HttpMethod.Get,
            probeEncoders ? "gpu?probe_encoders=true" : "gpu",
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (node is not null)
        {
            string url = node.GetEffectiveUrl();
            foreach (WorkerGpuCapabilities gpu in res.Gpus)
            {
                gpu.WorkerName ??= node.Name;
                gpu.WorkerUrl ??= url;
            }
        }

        return res;
    }

    /// <inheritdoc />
    public async Task<List<WorkerNodeGpuStatus>> GetAllGpuStatusesAsync(
        bool probeEncoders = false,
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = _poolRouter is not null
            ? _poolRouter.GetConfiguredNodes()
            : [WorkerNodeConfig.CreateLegacyPrimary(_configProvider())];

        string path = probeEncoders ? "gpu?probe_encoders=true" : "gpu";
        Task<WorkerNodeGpuStatus>[] tasks = nodes.Select(async node =>
        {
            string url = node.GetEffectiveUrl();
            try
            {
                WorkerGpuStatusResponse res = await SendAndReadJsonAsync<WorkerGpuStatusResponse>(
                    HttpMethod.Get,
                    path,
                    timeout: TimeSpan.FromSeconds(10),
                    targetNode: node,
                    cancellationToken: cancellationToken).ConfigureAwait(false);

                foreach (WorkerGpuCapabilities gpu in res.Gpus)
                {
                    gpu.WorkerName = node.Name;
                    gpu.WorkerUrl = url;
                }

                return new WorkerNodeGpuStatus
                {
                    Name = node.Name,
                    Url = url,
                    Online = true,
                    RuntimeTier = res.RuntimeTier,
                    TensorRtVersion = res.TensorRtVersion,
                    Gpus = res.Gpus,
                    Warnings = res.Warnings
                };
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "GPU query failed for worker {Name} ({Url}).", node.Name, url);
                return new WorkerNodeGpuStatus
                {
                    Name = node.Name,
                    Url = url,
                    Online = false,
                    Error = ex.Message
                };
            }
        }).ToArray();

        return [.. await Task.WhenAll(tasks).ConfigureAwait(false)];
    }

    /// <inheritdoc />
    public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken cancellationToken = default)
        => GetModelsAsync(workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task<List<WorkerModelStatus>> GetModelsAsync(
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        WorkerModelListResponse res = await SendAndReadJsonAsync<WorkerModelListResponse>(
            HttpMethod.Get,
            "models",
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
        return res.Models;
    }

    /// <inheritdoc />
    public Task InstallModelAsync(string modelId, CancellationToken cancellationToken = default)
        => InstallModelAsync(modelId, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task InstallModelAsync(
        string modelId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        using HttpClient client = CreateClient(TimeSpan.FromMinutes(10));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Post,
            $"models/{Uri.EscapeDataString(modelId)}/install",
            targetNode: node);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Task DeleteModelAsync(string modelId, CancellationToken cancellationToken = default)
        => DeleteModelAsync(modelId, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task DeleteModelAsync(
        string modelId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Delete,
            $"models/{Uri.EscapeDataString(modelId)}",
            targetNode: node);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Task BuildEngineAsync(
        string modelId,
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default)
        => BuildEngineAsync(modelId, gpuIndex, precision, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task BuildEngineAsync(
        string modelId,
        int gpuIndex,
        string precision,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        using HttpClient client = CreateClient(TimeSpan.FromMinutes(15));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Post,
            $"models/{Uri.EscapeDataString(modelId)}/engine",
            new { gpu_index = gpuIndex, precision },
            targetNode: node);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Task<WorkerBenchmarkResult> BenchmarkModelAsync(
        string modelId,
        string inputProfile = "720p",
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default)
        => BenchmarkModelAsync(modelId, inputProfile, gpuIndex, precision, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task<WorkerBenchmarkResult> BenchmarkModelAsync(
        string modelId,
        string inputProfile,
        int gpuIndex,
        string precision,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        return await SendAndReadJsonAsync<WorkerBenchmarkResult>(
            HttpMethod.Post,
            $"benchmark/{Uri.EscapeDataString(modelId)}",
            new { input_profile = inputProfile, gpu_index = gpuIndex, precision },
            timeout: TimeSpan.FromMinutes(5),
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken cancellationToken = default)
        => GetBenchmarksAsync(workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        WorkerBenchmarkListResponse res = await SendAndReadJsonAsync<WorkerBenchmarkListResponse>(
            HttpMethod.Get,
            "benchmarks",
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
        return res.Benchmarks;
    }

    /// <inheritdoc />
    public async Task<WorkerJobManifest> SubmitBatchJobAsync(
        WorkerCreateJobRequest request,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = _poolRouter is not null
            ? await _poolRouter.SelectBatchWorkerAsync(cancellationToken).ConfigureAwait(false)
            : null;
        return await SubmitBatchJobAsync(request, node, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<WorkerJobManifest> SubmitBatchJobAsync(
        WorkerCreateJobRequest request,
        WorkerNodeConfig? targetNode,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? resolvedNode = targetNode;
        if (resolvedNode is null && _poolRouter is not null)
        {
            resolvedNode = await _poolRouter.SelectBatchWorkerAsync(cancellationToken).ConfigureAwait(false);
        }

        WorkerCreateJobRequest translated = TranslateJobPaths(request, resolvedNode);
        WorkerJobManifest manifest = await SendAndReadJsonAsync<WorkerJobManifest>(
            HttpMethod.Post,
            "jobs",
            translated,
            targetNode: resolvedNode,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (resolvedNode is not null)
        {
            string jobId = !string.IsNullOrWhiteSpace(manifest.JobId) ? manifest.JobId : request.JobId;
            if (!string.IsNullOrWhiteSpace(jobId))
            {
                _jobWorkerMap[jobId] = resolvedNode;
            }

            manifest.WorkerName = resolvedNode.Name;
            manifest.WorkerUrl = resolvedNode.GetEffectiveUrl();
        }

        return manifest;
    }

    /// <inheritdoc />
    public async Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken cancellationToken = default)
    {
        WorkerPoolJobsSnapshot snapshot = await GetBatchJobsSnapshotAsync(cancellationToken).ConfigureAwait(false);
        return snapshot.Jobs;
    }

    /// <inheritdoc />
    public async Task<WorkerPoolJobsSnapshot> GetBatchJobsSnapshotAsync(CancellationToken cancellationToken = default)
    {
        if (_poolRouter is null || _poolRouter.GetConfiguredNodes().Count <= 1)
        {
            WorkerNodeConfig? singleNode = _poolRouter?.GetConfiguredNodes().FirstOrDefault();
            string singleUrl = singleNode?.GetEffectiveUrl()
                ?? (string.IsNullOrWhiteSpace(_configProvider().WorkerUrl)
                    ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
                    : _configProvider().WorkerUrl.Trim().TrimEnd('/'));
            string singleName = singleNode?.Name ?? "Primary Worker";

            WorkerJobListResponse res = await SendAndReadJsonAsync<WorkerJobListResponse>(
                HttpMethod.Get,
                "jobs",
                targetNode: singleNode,
                cancellationToken: cancellationToken).ConfigureAwait(false);

            foreach (WorkerJobManifest job in res.Jobs)
            {
                job.WorkerName = singleName;
                job.WorkerUrl = singleUrl;
                if (singleNode is not null && !string.IsNullOrWhiteSpace(job.JobId))
                {
                    _jobWorkerMap[job.JobId] = singleNode;
                }
            }

            return new WorkerPoolJobsSnapshot
            {
                Jobs = res.Jobs,
                OnlineWorkerUrls = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { singleUrl }
            };
        }

        List<WorkerNodeConfig> nodes = _poolRouter.GetConfiguredNodes();
        var onlineUrls = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var offlineUrls = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var aggregated = new Dictionary<string, WorkerJobManifest>(StringComparer.Ordinal);

        Task<(WorkerNodeConfig Node, List<WorkerJobManifest>? Jobs)>[] tasks = nodes.Select(async node =>
        {
            try
            {
                WorkerJobListResponse res = await SendAndReadJsonAsync<WorkerJobListResponse>(
                    HttpMethod.Get,
                    "jobs",
                    timeout: TimeSpan.FromSeconds(8),
                    targetNode: node,
                    cancellationToken: cancellationToken).ConfigureAwait(false);
                return (node, (List<WorkerJobManifest>?)res.Jobs);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Failed to query /jobs on worker {Name} ({Url}).", node.Name, node.GetEffectiveUrl());
                return (node, (List<WorkerJobManifest>?)null);
            }
        }).ToArray();

        (WorkerNodeConfig Node, List<WorkerJobManifest>? Jobs)[] results = await Task.WhenAll(tasks).ConfigureAwait(false);
        foreach ((WorkerNodeConfig node, List<WorkerJobManifest>? jobs) in results)
        {
            string url = node.GetEffectiveUrl();
            if (jobs is null)
            {
                offlineUrls.Add(url);
                continue;
            }

            onlineUrls.Add(url);
            foreach (WorkerJobManifest job in jobs)
            {
                job.WorkerName = node.Name;
                job.WorkerUrl = url;
                if (!string.IsNullOrWhiteSpace(job.JobId))
                {
                    _jobWorkerMap[job.JobId] = node;
                    // Prefer active/completed state if the same job ID exists in cache on multiple nodes
                    if (!aggregated.TryGetValue(job.JobId, out WorkerJobManifest? existing) ||
                        ShouldPreferManifest(existing, job))
                    {
                        aggregated[job.JobId] = job;
                    }
                }
            }
        }

        return new WorkerPoolJobsSnapshot
        {
            Jobs = [.. aggregated.Values],
            OnlineWorkerUrls = onlineUrls,
            OfflineWorkerUrls = offlineUrls
        };
    }

    private static bool ShouldPreferManifest(WorkerJobManifest existing, WorkerJobManifest candidate)
    {
        static int Rank(string? state) => (state ?? string.Empty).ToLowerInvariant() switch
        {
            "processing" or "analyzing" or "muxing" or "finalizing" => 4,
            "completed" => 3,
            "staged" or "staging" or "queued" or "paused" or "interrupted" => 2,
            _ => 1
        };

        int candRank = Rank(candidate.State);
        int existRank = Rank(existing.State);
        return candRank > existRank || (candRank == existRank && candidate.ProgressPercent > existing.ProgressPercent);
    }

    private List<WorkerNodeConfig?> BuildJobTargetList(string jobId, string? explicitWorkerUrl)
    {
        if (!string.IsNullOrWhiteSpace(explicitWorkerUrl))
        {
            return [ResolveNodeByUrl(explicitWorkerUrl)];
        }

        if (_jobWorkerMap.TryGetValue(jobId, out WorkerNodeConfig? mapped))
        {
            return [mapped];
        }

        if (_poolRouter is not null)
        {
            List<WorkerNodeConfig> nodes = _poolRouter.GetConfiguredNodes();
            if (nodes.Count > 1)
            {
                return nodes.Cast<WorkerNodeConfig?>().ToList();
            }

            return [nodes[0]];
        }

        return [null];
    }

    /// <inheritdoc />
    public Task<WorkerJobManifest?> GetBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
        => GetBatchJobAsync(jobId, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public Task<WorkerJobManifest?> GetBatchJobAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => SendJobRequestAcrossTargetsAsync(
            HttpMethod.Get,
            jobId,
            $"jobs/{Uri.EscapeDataString(jobId)}",
            workerUrl,
            "Lookup",
            cancellationToken);

    /// <inheritdoc />
    public Task<WorkerJobManifest?> PauseBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
        => PauseBatchJobAsync(jobId, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public Task<WorkerJobManifest?> PauseBatchJobAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => SendJobRequestAcrossTargetsAsync(
            HttpMethod.Post,
            jobId,
            $"jobs/{Uri.EscapeDataString(jobId)}/pause",
            workerUrl,
            "Pause",
            cancellationToken);

    /// <inheritdoc />
    public Task<WorkerJobManifest?> ResumeBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
        => ResumeBatchJobAsync(jobId, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public Task<WorkerJobManifest?> ResumeBatchJobAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => SendJobRequestAcrossTargetsAsync(
            HttpMethod.Post,
            jobId,
            $"jobs/{Uri.EscapeDataString(jobId)}/resume",
            workerUrl,
            "Resume",
            cancellationToken);

    private async Task<WorkerJobManifest?> SendJobRequestAcrossTargetsAsync(
        HttpMethod method,
        string jobId,
        string relativePath,
        string? workerUrl,
        string actionName,
        CancellationToken cancellationToken)
    {
        List<WorkerNodeConfig?> targets = BuildJobTargetList(jobId, workerUrl);
        foreach (WorkerNodeConfig? target in targets)
        {
            try
            {
                using HttpClient client = CreateClient();
                using HttpRequestMessage req = CreateRequest(method, relativePath, targetNode: target);
                using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
                if (res.StatusCode == HttpStatusCode.NotFound)
                {
                    continue;
                }

                await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
                WorkerJobManifest? manifest = await res.Content
                    .ReadFromJsonAsync<WorkerJobManifest>(JsonOptions, cancellationToken)
                    .ConfigureAwait(false);
                if (manifest is not null && target is not null)
                {
                    _jobWorkerMap[jobId] = target;
                    manifest.WorkerName = target.Name;
                    manifest.WorkerUrl = target.GetEffectiveUrl();
                }

                return manifest;
            }
            catch (Exception ex) when (targets.Count > 1)
            {
                _logger.LogDebug(
                    ex,
                    "{Action} for job {JobId} failed on worker {Url}; trying next node.",
                    actionName,
                    jobId,
                    target?.GetEffectiveUrl());
            }
        }

        return null;
    }

    /// <inheritdoc />
    public Task<bool> CancelBatchJobAsync(
        string jobId,
        bool deleteCache = false,
        CancellationToken cancellationToken = default)
        => CancelBatchJobAsync(jobId, deleteCache, workerUrl: null, cancellationToken);

    /// <inheritdoc />
    public async Task<bool> CancelBatchJobAsync(
        string jobId,
        bool deleteCache,
        string? workerUrl,
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig?> targets = BuildJobTargetList(jobId, workerUrl);
        string path = $"jobs/{Uri.EscapeDataString(jobId)}?delete_cache={(deleteCache ? "true" : "false")}";
        bool cancelledAny = false;

        foreach (WorkerNodeConfig? target in targets)
        {
            try
            {
                using HttpClient client = CreateClient();
                using HttpRequestMessage req = CreateRequest(HttpMethod.Delete, path, targetNode: target);
                using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
                if (res.StatusCode == HttpStatusCode.NotFound)
                {
                    continue;
                }

                await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
                cancelledAny = true;
                if (targets.Count == 1)
                {
                    break;
                }
            }
            catch (Exception ex) when (targets.Count > 1)
            {
                _logger.LogDebug(ex, "Cancel for job {JobId} failed on worker {Url}; trying next node.", jobId, target?.GetEffectiveUrl());
            }
        }

        if (deleteCache)
        {
            _jobWorkerMap.TryRemove(jobId, out _);
        }

        return cancelledAny;
    }

    /// <inheritdoc />
    public async Task<WorkerPoolCacheSnapshot> GetAllWorkerCachesAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = _poolRouter is not null
            ? _poolRouter.GetConfiguredNodes()
            : [WorkerNodeConfig.CreateLegacyPrimary(_configProvider())];

        if (nodes.Count == 0)
        {
            return new WorkerPoolCacheSnapshot();
        }

        Task<(string Name, string Url, bool Online, List<WorkerCacheEntry> Entries, long Bytes)>[] tasks = nodes.Select(async node =>
        {
            string url = node.GetEffectiveUrl();
            try
            {
                WorkerCacheListResponse res = await SendAndReadJsonAsync<WorkerCacheListResponse>(
                    HttpMethod.Get,
                    "cache",
                    timeout: TimeSpan.FromSeconds(15),
                    targetNode: node,
                    cancellationToken: cancellationToken).ConfigureAwait(false);

                foreach (WorkerCacheEntry entry in res.Entries)
                {
                    entry.WorkerName = node.Name;
                    entry.WorkerUrl = url;
                    entry.JellyfinSourcePath = WorkerPathMapping.ReverseTranslatePath(entry.SourcePath, node.PathMappings);
                    entry.JellyfinOutputPath = WorkerPathMapping.ReverseTranslatePath(entry.OutputPath, node.PathMappings);
                }

                return (node.Name, url, true, res.Entries, res.TotalBytes);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Cache inspection failed for worker {Name} ({Url}).", node.Name, url);
                return (node.Name, url, false, new List<WorkerCacheEntry>(), 0L);
            }
        }).ToArray();

        (string Name, string Url, bool Online, List<WorkerCacheEntry> Entries, long Bytes)[] results =
            await Task.WhenAll(tasks).ConfigureAwait(false);

        var allEntries = new List<WorkerCacheEntry>();
        var offlineWorkers = new List<string>();
        long totalBytes = 0;

        foreach ((string name, string _, bool online, List<WorkerCacheEntry> entries, long bytes) in results)
        {
            if (!online)
            {
                offlineWorkers.Add(name);
                continue;
            }

            allEntries.AddRange(entries);
            totalBytes += bytes;
        }

        allEntries.Sort((a, b) => string.CompareOrdinal(b.UpdatedAt ?? string.Empty, a.UpdatedAt ?? string.Empty));

        return new WorkerPoolCacheSnapshot
        {
            Entries = allEntries,
            TotalBytes = totalBytes,
            WorkersScanned = results.Count(r => r.Online),
            OfflineWorkers = offlineWorkers
        };
    }

    /// <inheritdoc />
    public Task<bool> DeleteWorkerCacheAsync(
        string jobId,
        string? workerUrl,
        CancellationToken cancellationToken = default)
        => DeleteWorkerCacheAsync(jobId, workerUrl, excludeNonce: null, cancellationToken);

    /// <inheritdoc />
    public async Task<bool> DeleteWorkerCacheAsync(
        string jobId,
        string? workerUrl,
        string? excludeNonce,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = await ResolveControlNodeAsync(workerUrl, cancellationToken).ConfigureAwait(false);
        string path = string.IsNullOrWhiteSpace(excludeNonce)
            ? $"cache/{Uri.EscapeDataString(jobId)}"
            : $"cache/{Uri.EscapeDataString(jobId)}?exclude_nonce={Uri.EscapeDataString(excludeNonce)}";
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(30));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Delete,
            path,
            targetNode: node);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return false;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return true;
    }

    /// <inheritdoc />
    public async Task<WorkerCacheTransferResult> TransferBatchJobCacheAsync(
        string jobId,
        string sourceWorkerUrl,
        string targetWorkerUrl,
        string sourcePath,
        string outputPath,
        bool deleteSourceAfterTransfer = true,
        CancellationToken cancellationToken = default)
    {
        string srcNorm = (sourceWorkerUrl ?? string.Empty).Trim().TrimEnd('/');
        string dstNorm = (targetWorkerUrl ?? string.Empty).Trim().TrimEnd('/');
        if (string.IsNullOrWhiteSpace(jobId) ||
            string.IsNullOrWhiteSpace(srcNorm) ||
            string.IsNullOrWhiteSpace(dstNorm) ||
            string.Equals(srcNorm, dstNorm, StringComparison.OrdinalIgnoreCase))
        {
            return new WorkerCacheTransferResult { JobId = jobId, Transferred = false };
        }

        WorkerNodeConfig? sourceNode = ResolveNodeByUrl(srcNorm);
        WorkerNodeConfig? targetNode = ResolveNodeByUrl(dstNorm);

        TimeSpan transferTimeout = TimeSpan.FromMinutes(30);
        using HttpClient exportClient = CreateClient(transferTimeout);
        using HttpRequestMessage exportReq = CreateRequest(
            HttpMethod.Get,
            $"cache/{Uri.EscapeDataString(jobId)}/export",
            targetNode: sourceNode);
        using HttpResponseMessage exportRes = await exportClient
            .SendAsync(exportReq, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        if (exportRes.StatusCode == HttpStatusCode.NotFound)
        {
            return new WorkerCacheTransferResult
            {
                JobId = jobId,
                Transferred = false,
                SourceHadNoCache = true
            };
        }

        await EnsureSuccessWithDetailAsync(exportRes, cancellationToken).ConfigureAwait(false);

        string translatedSource = WorkerPathMapping.TranslatePath(sourcePath, targetNode?.PathMappings);
        string translatedOutput = WorkerPathMapping.TranslatePath(outputPath, targetNode?.PathMappings);
        var queryParts = new List<string>(2);
        if (!string.IsNullOrWhiteSpace(translatedSource))
        {
            queryParts.Add($"source_path={Uri.EscapeDataString(translatedSource)}");
        }

        if (!string.IsNullOrWhiteSpace(translatedOutput))
        {
            queryParts.Add($"output_path={Uri.EscapeDataString(translatedOutput)}");
        }

        string importPath = queryParts.Count > 0
            ? $"cache/{Uri.EscapeDataString(jobId)}/import?{string.Join("&", queryParts)}"
            : $"cache/{Uri.EscapeDataString(jobId)}/import";

        await using Stream exportStream = await exportRes.Content
            .ReadAsStreamAsync(cancellationToken)
            .ConfigureAwait(false);

        using HttpClient importClient = CreateClient(transferTimeout);
        using HttpRequestMessage importReq = CreateRequest(
            HttpMethod.Post,
            importPath,
            targetNode: targetNode);
        var streamContent = new StreamContent(exportStream, 262144);
        streamContent.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("application/x-tar");
        importReq.Content = streamContent;

        using HttpResponseMessage importRes = await importClient
            .SendAsync(importReq, cancellationToken)
            .ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(importRes, cancellationToken).ConfigureAwait(false);

        WorkerCacheTransferResult result = await importRes.Content
            .ReadFromJsonAsync<WorkerCacheTransferResult>(JsonOptions, cancellationToken)
            .ConfigureAwait(false)
            ?? new WorkerCacheTransferResult { JobId = jobId };
        result.JobId = string.IsNullOrWhiteSpace(result.JobId) ? jobId : result.JobId;
        result.Transferred = true;

        if (targetNode is not null)
        {
            _jobWorkerMap[jobId] = targetNode;
        }

        if (deleteSourceAfterTransfer)
        {
            try
            {
                await DeleteWorkerCacheAsync(
                    jobId,
                    srcNorm,
                    excludeNonce: result.TransferNonce,
                    cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(
                    ex,
                    "Transferred cache for job {JobId} to {Target}, but cleanup of old cache on {Source} failed.",
                    jobId,
                    dstNorm,
                    srcNorm);
            }
        }

        return result;
    }

    /// <inheritdoc />
    public async Task<WorkerVisualClassificationResult> ClassifyVisualAsync(
        string videoPath,
        int numSamples = 8,
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig?> candidates = _poolRouter is not null
            ? (await _poolRouter.GetOnlineWorkersAsync(cancellationToken).ConfigureAwait(false)).Cast<WorkerNodeConfig?>().ToList()
            : [null];
        if (candidates.Count == 0)
        {
            candidates.Add(null);
        }

        Exception? lastError = null;
        foreach (WorkerNodeConfig? node in candidates)
        {
            try
            {
                string mappedPath = WorkerPathMapping.TranslatePath(videoPath, node?.PathMappings);
                return await SendAndReadJsonAsync<WorkerVisualClassificationResult>(
                    HttpMethod.Post,
                    "classify/visual",
                    new { video_path = mappedPath, num_samples = numSamples },
                    timeout: TimeSpan.FromSeconds(45),
                    targetNode: node,
                    cancellationToken: cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                lastError = ex;
                if (candidates.Count > 1)
                {
                    _logger.LogDebug(ex, "Visual classification failed on worker {Url}; failing over.", node?.GetEffectiveUrl());
                }
            }
        }

        throw lastError ?? new InvalidOperationException("No worker available for visual classification.");
    }

    /// <inheritdoc />
    public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(
        WorkerStartSessionRequest request,
        CancellationToken cancellationToken = default)
        => StartRealtimeSessionAsync(request, preferredWorker: null, cancellationToken);

    /// <inheritdoc />
    public async Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(
        WorkerStartSessionRequest request,
        string? preferredWorker,
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig?> candidates;
        if (!string.IsNullOrWhiteSpace(preferredWorker))
        {
            if (_poolRouter is not null)
            {
                WorkerNodeConfig? explicitNode = _poolRouter.ResolveNode(preferredWorker);
                if (explicitNode is null)
                {
                    throw new InvalidOperationException("Selected real-time worker was not found in the configured worker pool.");
                }

                if (!explicitNode.Enabled)
                {
                    throw new InvalidOperationException($"Worker '{explicitNode.Name}' is disabled and cannot run real-time upscaling.");
                }

                if (!explicitNode.AllowRealtime)
                {
                    throw new InvalidOperationException($"Worker '{explicitNode.Name}' is set to Batch Only and does not allow real-time playback.");
                }

                if (explicitNode.MaxRealtimeSessions > 0)
                {
                    string explicitUrl = explicitNode.GetEffectiveUrl();
                    int activeOnExplicit = _sessionWorkerMap.Values.Count(n =>
                        string.Equals(n.GetEffectiveUrl(), explicitUrl, StringComparison.OrdinalIgnoreCase));
                    if (activeOnExplicit >= explicitNode.MaxRealtimeSessions)
                    {
                        throw new InvalidOperationException(
                            $"Worker '{explicitNode.Name}' has reached its real-time session limit ({explicitNode.MaxRealtimeSessions}).");
                    }
                }

                candidates = [explicitNode];
            }
            else
            {
                candidates = [ResolveNodeByUrl(preferredWorker)];
            }
        }
        else if (_poolRouter is not null)
        {
            List<WorkerNodeConfig> rtNodes = await _poolRouter
                .SelectRealtimeWorkerCandidatesAsync(cancellationToken)
                .ConfigureAwait(false);
            if (rtNodes.Count == 0)
            {
                throw new InvalidOperationException("No enabled worker host allows real-time playback.");
            }

            candidates = rtNodes.Cast<WorkerNodeConfig?>().ToList();
        }
        else
        {
            candidates = [null];
        }

        Exception? lastError = null;
        foreach (WorkerNodeConfig? node in candidates)
        {
            if (node is not null && node.MaxRealtimeSessions > 0)
            {
                string candidateUrl = node.GetEffectiveUrl();
                int activeOnHost = _sessionWorkerMap.Values.Count(n =>
                    string.Equals(n.GetEffectiveUrl(), candidateUrl, StringComparison.OrdinalIgnoreCase));
                if (activeOnHost >= node.MaxRealtimeSessions)
                {
                    _logger.LogDebug(
                        "Skipping worker {Name} ({Url}) for real-time session: at per-host limit ({Active}/{Max}).",
                        node.Name,
                        candidateUrl,
                        activeOnHost,
                        node.MaxRealtimeSessions);
                    continue;
                }
            }

            try
            {
                WorkerStartSessionRequest prepared = ApplySessionNodeOverrides(request, node);
                WorkerRealtimeSessionInfo info = await SendAndReadJsonAsync<WorkerRealtimeSessionInfo>(
                    HttpMethod.Post,
                    "sessions",
                    prepared,
                    timeout: TimeSpan.FromSeconds(120),
                    targetNode: node,
                    cancellationToken: cancellationToken).ConfigureAwait(false);

                if (node is not null)
                {
                    if (!string.IsNullOrWhiteSpace(info.SessionId))
                    {
                        _sessionWorkerMap[info.SessionId] = node;
                    }

                    info.WorkerName = node.Name;
                    info.WorkerUrl = node.GetEffectiveUrl();
                }

                return info;
            }
            catch (Exception ex) when (candidates.Count > 1)
            {
                lastError = ex;
                _logger.LogWarning(
                    ex,
                    "Real-time session start failed on worker {Name} ({Url}); trying next online worker.",
                    node?.Name ?? "default",
                    node?.GetEffectiveUrl() ?? "default");
            }
        }

        throw lastError ?? new InvalidOperationException("No online real-time worker available.");
    }

    private WorkerNodeConfig? ResolveSessionNode(string sessionId)
    {
        if (_sessionWorkerMap.TryGetValue(sessionId, out WorkerNodeConfig? mapped))
        {
            return mapped;
        }

        return _poolRouter?.GetConfiguredNodes().FirstOrDefault();
    }

    /// <inheritdoc />
    public async Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(
        string sessionId,
        double positionSeconds,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? targetNode = ResolveSessionNode(sessionId);
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(45));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Post,
            $"sessions/{Uri.EscapeDataString(sessionId)}/seek",
            new { position_seconds = positionSeconds },
            targetNode: targetNode);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        WorkerRealtimeSessionInfo? info = await res.Content
            .ReadFromJsonAsync<WorkerRealtimeSessionInfo>(JsonOptions, cancellationToken)
            .ConfigureAwait(false);
        if (info is not null && targetNode is not null)
        {
            info.WorkerName = targetNode.Name;
            info.WorkerUrl = targetNode.GetEffectiveUrl();
        }

        return info;
    }

    /// <inheritdoc />
    public async Task<WorkerRealtimeSessionInfo?> GetRealtimeSessionInfoAsync(
        string sessionId,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? targetNode = ResolveSessionNode(sessionId);
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(5));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Get,
            $"sessions/{Uri.EscapeDataString(sessionId)}",
            targetNode: targetNode);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        WorkerRealtimeSessionInfo? info = await res.Content
            .ReadFromJsonAsync<WorkerRealtimeSessionInfo>(JsonOptions, cancellationToken)
            .ConfigureAwait(false);
        if (info is not null && targetNode is not null)
        {
            info.WorkerName = targetNode.Name;
            info.WorkerUrl = targetNode.GetEffectiveUrl();
        }

        return info;
    }

    /// <inheritdoc />
    public async Task<bool> HeartbeatRealtimeSessionAsync(
        string sessionId,
        bool isPaused,
        CancellationToken cancellationToken = default)
    {
        (bool alive, _) = await HeartbeatRealtimeSessionWithInfoAsync(sessionId, isPaused, cancellationToken)
            .ConfigureAwait(false);
        return alive;
    }

    /// <inheritdoc />
    public async Task<(bool Alive, WorkerRealtimeSessionInfo? Telemetry)> HeartbeatRealtimeSessionWithInfoAsync(
        string sessionId,
        bool isPaused,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? targetNode = ResolveSessionNode(sessionId);
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(5));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Post,
            $"sessions/{Uri.EscapeDataString(sessionId)}/heartbeat",
            new { paused = isPaused },
            targetNode: targetNode);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return (false, null);
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        WorkerRealtimeSessionInfo? telemetry = null;
        try
        {
            WorkerHeartbeatResponse? hb = await res.Content
                .ReadFromJsonAsync<WorkerHeartbeatResponse>(JsonOptions, cancellationToken)
                .ConfigureAwait(false);
            if (hb is not null && (hb.LiveFps > 0 || hb.AvgFps > 0 || hb.FramesProcessed > 0 || !string.IsNullOrWhiteSpace(hb.State)))
            {
                telemetry = new WorkerRealtimeSessionInfo
                {
                    SessionId = string.IsNullOrWhiteSpace(hb.SessionId) ? sessionId : hb.SessionId,
                    State = hb.State ?? string.Empty,
                    Backend = hb.Backend ?? string.Empty,
                    Fps = hb.Fps,
                    AvgFps = hb.AvgFps,
                    LiveFps = hb.LiveFps,
                    FramesProcessed = hb.FramesProcessed,
                    FramesReused = hb.FramesReused,
                    WorkerName = targetNode?.Name,
                    WorkerUrl = targetNode?.GetEffectiveUrl()
                };
            }
        }
        catch (JsonException)
        {
            // Older workers returning minimal heartbeat payloads are still valid.
        }

        return (true, telemetry);
    }

    /// <inheritdoc />
    public async Task<bool> StopRealtimeSessionAsync(
        string sessionId,
        CancellationToken cancellationToken = default)
    {
        _sessionWorkerMap.TryRemove(sessionId, out WorkerNodeConfig? mapped);
        WorkerNodeConfig? targetNode = mapped ?? _poolRouter?.GetConfiguredNodes().FirstOrDefault();

        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Delete,
            $"sessions/{Uri.EscapeDataString(sessionId)}",
            targetNode: targetNode);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return false;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return true;
    }

    /// <inheritdoc />
    public async Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(
        string sessionId,
        string filename,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? targetNode = ResolveSessionNode(sessionId);
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(20));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Get,
            $"sessions/{Uri.EscapeDataString(sessionId)}/{Uri.EscapeDataString(filename)}",
            targetNode: targetNode);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        byte[] bytes = await res.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
        string contentType = res.Content.Headers.ContentType?.MediaType ?? "application/octet-stream";
        return new WorkerStreamAsset
        {
            Content = bytes,
            ContentType = contentType
        };
    }

    /// <inheritdoc />
    public async Task<WorkerStreamResponse?> OpenRealtimeStreamAssetAsync(
        string sessionId,
        string filename,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? targetNode = ResolveSessionNode(sessionId);
        HttpClient client = CreateClient(TimeSpan.FromSeconds(35));
        HttpResponseMessage? res = null;
        try
        {
            using HttpRequestMessage req = CreateRequest(
                HttpMethod.Get,
                $"sessions/{Uri.EscapeDataString(sessionId)}/{Uri.EscapeDataString(filename)}",
                targetNode: targetNode);
            res = await client
                .SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                .ConfigureAwait(false);

            if (res.StatusCode == HttpStatusCode.NotFound)
            {
                res.Dispose();
                client.Dispose();
                return null;
            }

            await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
            Stream bodyStream = await res.Content
                .ReadAsStreamAsync(cancellationToken)
                .ConfigureAwait(false);
            string contentType = res.Content.Headers.ContentType?.MediaType ?? "application/octet-stream";
            long? contentLength = res.Content.Headers.ContentLength;
            return new WorkerStreamResponse(bodyStream, contentType, contentLength, res, client);
        }
        catch
        {
            res?.Dispose();
            client.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public async Task<WorkerPreviewResult> PreviewFrameAsync(
        WorkerPreviewRequest request,
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig?> candidates;
        if (_poolRouter is not null)
        {
            List<WorkerNodeConfig> rt = await _poolRouter
                .SelectRealtimeWorkerCandidatesAsync(cancellationToken)
                .ConfigureAwait(false);
            if (rt.Count == 0)
            {
                rt = await _poolRouter.GetOnlineWorkersAsync(cancellationToken).ConfigureAwait(false);
            }

            candidates = rt.Cast<WorkerNodeConfig?>().ToList();
        }
        else
        {
            candidates = [null];
        }

        if (candidates.Count == 0)
        {
            candidates.Add(null);
        }

        Exception? lastError = null;
        foreach (WorkerNodeConfig? node in candidates)
        {
            try
            {
                WorkerPreviewRequest translated = TranslatePreviewPaths(request, node);
                return await SendAndReadJsonAsync<WorkerPreviewResult>(
                    HttpMethod.Post,
                    "preview",
                    translated,
                    timeout: TimeSpan.FromSeconds(60),
                    targetNode: node,
                    cancellationToken: cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (candidates.Count > 1)
            {
                lastError = ex;
                _logger.LogDebug(ex, "Frame preview failed on worker {Url}; trying next node.", node?.GetEffectiveUrl());
            }
        }

        throw lastError ?? new InvalidOperationException("No worker available for frame preview.");
    }
}
