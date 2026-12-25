using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Routes real-time playback and batch pre-upscaling requests across one or more configured
/// GPU worker nodes, selecting the lowest-latency online worker for real-time streams and
/// load-balancing batch dispatches across online batch-capable workers.
/// </summary>
public sealed class WorkerPoolRouter
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private readonly IHttpClientFactory _httpClientFactory;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<WorkerPoolRouter> _logger;
    private readonly SemaphoreSlim _probeLock = new(1, 1);
    private List<WorkerPoolNodeStatus> _cachedStatuses = [];
    private DateTime _cacheExpiresUtc = DateTime.MinValue;
    private int _batchRoundRobin;

    public WorkerPoolRouter(
        IHttpClientFactory httpClientFactory,
        ILogger<WorkerPoolRouter> logger)
        : this(
            httpClientFactory,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger)
    {
    }

    internal WorkerPoolRouter(
        IHttpClientFactory httpClientFactory,
        Func<PluginConfiguration> configProvider,
        ILogger<WorkerPoolRouter> logger)
    {
        _httpClientFactory = httpClientFactory;
        _configProvider = configProvider;
        _logger = logger;
    }

    /// <summary>
    /// Returns the effective enabled worker list, falling back to the legacy single WorkerUrl/WorkerApiKey.
    /// </summary>
    public List<WorkerNodeConfig> GetConfiguredNodes()
    {
        PluginConfiguration config = _configProvider();
        if (config.Workers is { Count: > 0 })
        {
            List<WorkerNodeConfig> enabled = config.Workers
                .Where(w => w.Enabled && !string.IsNullOrWhiteSpace(w.Url))
                .OrderBy(w => w.Priority)
                .ToList();
            if (enabled.Count > 0)
            {
                return enabled;
            }
        }

        string fallbackUrl = string.IsNullOrWhiteSpace(config.WorkerUrl)
            ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
            : config.WorkerUrl.TrimEnd('/');
        return
        [
            new WorkerNodeConfig
            {
                Name = "Primary Worker",
                Url = fallbackUrl,
                ApiKey = config.WorkerApiKey,
                Priority = 0,
                AllowRealtime = true,
                AllowBatch = true,
                Enabled = true
            }
        ];
    }

    /// <summary>
    /// Probes all configured workers and caches health + latency for 15 seconds.
    /// </summary>
    public async Task<List<WorkerPoolNodeStatus>> GetPoolStatusAsync(
        bool forceRefresh = false,
        CancellationToken cancellationToken = default)
    {
        if (!forceRefresh && DateTime.UtcNow < _cacheExpiresUtc && _cachedStatuses.Count > 0)
        {
            return _cachedStatuses;
        }

        await _probeLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (!forceRefresh && DateTime.UtcNow < _cacheExpiresUtc && _cachedStatuses.Count > 0)
            {
                return _cachedStatuses;
            }

            List<WorkerNodeConfig> nodes = GetConfiguredNodes();
            Task<WorkerPoolNodeStatus>[] tasks = nodes
                .Select(n => ProbeNodeAsync(n, cancellationToken))
                .ToArray();
            WorkerPoolNodeStatus[] results = await Task.WhenAll(tasks).ConfigureAwait(false);
            _cachedStatuses = [.. results];
            _cacheExpiresUtc = DateTime.UtcNow.AddSeconds(15);
            return _cachedStatuses;
        }
        finally
        {
            _probeLock.Release();
        }
    }

    /// <summary>
    /// Selects the lowest-latency online worker that permits real-time sessions.
    /// </summary>
    public async Task<WorkerNodeConfig> SelectRealtimeWorkerAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        if (nodes.Count == 1)
        {
            return nodes[0];
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        WorkerPoolNodeStatus? best = statuses
            .Where(s => s.Online && s.AllowRealtime)
            .OrderBy(s => s.LatencyMs ?? double.MaxValue)
            .ThenBy(s => s.Priority)
            .FirstOrDefault();

        if (best is not null)
        {
            WorkerNodeConfig? matched = nodes.FirstOrDefault(n =>
                string.Equals(n.Url.TrimEnd('/'), best.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase));
            if (matched is not null)
            {
                return matched;
            }
        }

        return nodes.FirstOrDefault(n => n.AllowRealtime) ?? nodes[0];
    }

    /// <summary>
    /// Selects an online batch-capable worker (round-robin across online nodes ordered by priority).
    /// </summary>
    public async Task<WorkerNodeConfig> SelectBatchWorkerAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        if (nodes.Count == 1)
        {
            return nodes[0];
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        List<WorkerNodeConfig> onlineBatch = statuses
            .Where(s => s.Online && s.AllowBatch)
            .OrderBy(s => s.Priority)
            .ThenBy(s => s.LatencyMs ?? double.MaxValue)
            .Select(s => nodes.FirstOrDefault(n =>
                string.Equals(n.Url.TrimEnd('/'), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase)))
            .Where(n => n is not null)
            .Select(n => n!)
            .ToList();

        if (onlineBatch.Count > 0)
        {
            int idx = (Interlocked.Increment(ref _batchRoundRobin) - 1) % onlineBatch.Count;
            return onlineBatch[idx];
        }

        return nodes.FirstOrDefault(n => n.AllowBatch) ?? nodes[0];
    }

    private async Task<WorkerPoolNodeStatus> ProbeNodeAsync(
        WorkerNodeConfig node,
        CancellationToken cancellationToken)
    {
        string baseUrl = node.Url.TrimEnd('/');
        var sw = Stopwatch.StartNew();
        try
        {
            using HttpClient client = _httpClientFactory.CreateClient(PluginServiceRegistrator.WorkerHttpClientName);
            client.Timeout = TimeSpan.FromSeconds(4);
            using var req = new HttpRequestMessage(HttpMethod.Get, new Uri(new Uri(baseUrl + "/"), "health"));
            using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
            sw.Stop();
            if (!res.IsSuccessStatusCode)
            {
                return new WorkerPoolNodeStatus
                {
                    Name = node.Name,
                    Url = baseUrl,
                    Priority = node.Priority,
                    AllowRealtime = node.AllowRealtime,
                    AllowBatch = node.AllowBatch,
                    Online = false,
                    Error = $"HTTP {(int)res.StatusCode}"
                };
            }

            WorkerHealthResponse? health = await res.Content
                .ReadFromJsonAsync<WorkerHealthResponse>(JsonOptions, cancellationToken)
                .ConfigureAwait(false);
            bool ok = health is not null && string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase);
            return new WorkerPoolNodeStatus
            {
                Name = node.Name,
                Url = baseUrl,
                Priority = node.Priority,
                AllowRealtime = node.AllowRealtime,
                AllowBatch = node.AllowBatch,
                Online = ok,
                LatencyMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                RuntimeTier = health?.RuntimeTier,
                CacheFreeGb = health?.CacheFreeGb
            };
        }
        catch (Exception ex)
        {
            sw.Stop();
            _logger.LogDebug(ex, "Health probe failed for worker node {Name} ({Url}).", node.Name, baseUrl);
            return new WorkerPoolNodeStatus
            {
                Name = node.Name,
                Url = baseUrl,
                Priority = node.Priority,
                AllowRealtime = node.AllowRealtime,
                AllowBatch = node.AllowBatch,
                Online = false,
                Error = ex.Message
            };
        }
    }
}
