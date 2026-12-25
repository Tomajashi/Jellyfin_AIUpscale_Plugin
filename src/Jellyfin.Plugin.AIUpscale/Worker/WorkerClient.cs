using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Default HTTP client communicating with the Dockerized aiupscale-worker over port 7865 (configurable).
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

    private HttpRequestMessage CreateRequest(
        HttpMethod method,
        string relativePath,
        object? jsonBody = null,
        WorkerNodeConfig? targetNode = null)
    {
        PluginConfiguration config = _configProvider();
        string baseUrl = targetNode is not null && !string.IsNullOrWhiteSpace(targetNode.Url)
            ? targetNode.Url.TrimEnd('/')
            : (string.IsNullOrWhiteSpace(config.WorkerUrl)
                ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
                : config.WorkerUrl.TrimEnd('/'));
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

    /// <inheritdoc />
    public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken cancellationToken = default)
        => SendAndReadJsonAsync<WorkerHealthResponse>(
            HttpMethod.Get,
            "health",
            timeout: TimeSpan.FromSeconds(5),
            cancellationToken: cancellationToken);

    /// <inheritdoc />
    public async Task<bool> IsHealthyAsync(CancellationToken cancellationToken = default)
    {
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
        => SendAndReadJsonAsync<WorkerGpuStatusResponse>(
            HttpMethod.Get,
            probeEncoders ? "gpu?probe_encoders=true" : "gpu",
            cancellationToken: cancellationToken);

    /// <inheritdoc />
    public async Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken cancellationToken = default)
    {
        WorkerModelListResponse res = await SendAndReadJsonAsync<WorkerModelListResponse>(
            HttpMethod.Get,
            "models",
            cancellationToken: cancellationToken).ConfigureAwait(false);
        return res.Models;
    }

    /// <inheritdoc />
    public async Task InstallModelAsync(string modelId, CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient(TimeSpan.FromMinutes(10));
        using HttpRequestMessage req = CreateRequest(HttpMethod.Post, $"models/{Uri.EscapeDataString(modelId)}/install");
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task DeleteModelAsync(string modelId, CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(HttpMethod.Delete, $"models/{Uri.EscapeDataString(modelId)}");
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task BuildEngineAsync(
        string modelId,
        int gpuIndex = 0,
        string precision = "auto",
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient(TimeSpan.FromMinutes(15));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Post,
            $"models/{Uri.EscapeDataString(modelId)}/engine",
            new { gpu_index = gpuIndex, precision });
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
        => SendAndReadJsonAsync<WorkerBenchmarkResult>(
            HttpMethod.Post,
            $"benchmark/{Uri.EscapeDataString(modelId)}",
            new { input_profile = inputProfile, gpu_index = gpuIndex, precision },
            timeout: TimeSpan.FromMinutes(5),
            cancellationToken: cancellationToken);

    /// <inheritdoc />
    public async Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken cancellationToken = default)
    {
        WorkerBenchmarkListResponse res = await SendAndReadJsonAsync<WorkerBenchmarkListResponse>(
            HttpMethod.Get,
            "benchmarks",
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
        return await SendAndReadJsonAsync<WorkerJobManifest>(
            HttpMethod.Post,
            "jobs",
            request,
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken cancellationToken = default)
    {
        WorkerJobListResponse res = await SendAndReadJsonAsync<WorkerJobListResponse>(
            HttpMethod.Get,
            "jobs",
            cancellationToken: cancellationToken).ConfigureAwait(false);
        return res.Jobs;
    }

    /// <inheritdoc />
    public async Task<WorkerJobManifest?> GetBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(HttpMethod.Get, $"jobs/{Uri.EscapeDataString(jobId)}");
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return await res.Content.ReadFromJsonAsync<WorkerJobManifest>(JsonOptions, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<WorkerJobManifest?> PauseBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(HttpMethod.Post, $"jobs/{Uri.EscapeDataString(jobId)}/pause");
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return await res.Content.ReadFromJsonAsync<WorkerJobManifest>(JsonOptions, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<WorkerJobManifest?> ResumeBatchJobAsync(
        string jobId,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(HttpMethod.Post, $"jobs/{Uri.EscapeDataString(jobId)}/resume");
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return await res.Content.ReadFromJsonAsync<WorkerJobManifest>(JsonOptions, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<bool> CancelBatchJobAsync(
        string jobId,
        bool deleteCache = false,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient();
        string path = $"jobs/{Uri.EscapeDataString(jobId)}?delete_cache={(deleteCache ? "true" : "false")}";
        using HttpRequestMessage req = CreateRequest(HttpMethod.Delete, path);
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return false;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return true;
    }

    /// <inheritdoc />
    public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(
        string videoPath,
        int numSamples = 8,
        CancellationToken cancellationToken = default)
        => SendAndReadJsonAsync<WorkerVisualClassificationResult>(
            HttpMethod.Post,
            "classify/visual",
            new { video_path = videoPath, num_samples = numSamples },
            timeout: TimeSpan.FromSeconds(45),
            cancellationToken: cancellationToken);

    /// <inheritdoc />
    public async Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(
        WorkerStartSessionRequest request,
        CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? node = _poolRouter is not null
            ? await _poolRouter.SelectRealtimeWorkerAsync(cancellationToken).ConfigureAwait(false)
            : null;
        return await SendAndReadJsonAsync<WorkerRealtimeSessionInfo>(
            HttpMethod.Post,
            "sessions",
            request,
            timeout: TimeSpan.FromSeconds(120),
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(
        string sessionId,
        double positionSeconds,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(45));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Post,
            $"sessions/{Uri.EscapeDataString(sessionId)}/seek",
            new { position_seconds = positionSeconds });
        using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
        if (res.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        await EnsureSuccessWithDetailAsync(res, cancellationToken).ConfigureAwait(false);
        return await res.Content
            .ReadFromJsonAsync<WorkerRealtimeSessionInfo>(JsonOptions, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<bool> StopRealtimeSessionAsync(
        string sessionId,
        CancellationToken cancellationToken = default)
    {
        using HttpClient client = CreateClient();
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Delete,
            $"sessions/{Uri.EscapeDataString(sessionId)}");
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
        using HttpClient client = CreateClient(TimeSpan.FromSeconds(20));
        using HttpRequestMessage req = CreateRequest(
            HttpMethod.Get,
            $"sessions/{Uri.EscapeDataString(sessionId)}/{Uri.EscapeDataString(filename)}");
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
        HttpClient client = CreateClient(TimeSpan.FromSeconds(30));
        HttpResponseMessage? res = null;
        try
        {
            using HttpRequestMessage req = CreateRequest(
                HttpMethod.Get,
                $"sessions/{Uri.EscapeDataString(sessionId)}/{Uri.EscapeDataString(filename)}");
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
        WorkerNodeConfig? node = _poolRouter is not null
            ? await _poolRouter.SelectRealtimeWorkerAsync(cancellationToken).ConfigureAwait(false)
            : null;
        return await SendAndReadJsonAsync<WorkerPreviewResult>(
            HttpMethod.Post,
            "preview",
            request,
            timeout: TimeSpan.FromSeconds(60),
            targetNode: node,
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }
}
