using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Routes real-time playback, previews, model management, and batch pre-upscaling requests
/// across one or more configured local or remote GPU worker hosts.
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
    /// Returns all configured worker nodes (including disabled ones) or the legacy primary fallback node.
    /// </summary>
    public List<WorkerNodeConfig> GetAllNodes()
    {
        PluginConfiguration config = _configProvider();
        if (config.Workers is { Count: > 0 })
        {
            List<WorkerNodeConfig> valid = config.Workers
                .Where(w => !string.IsNullOrWhiteSpace(w.Url))
                .OrderBy(w => w.Priority)
                .ToList();
            if (valid.Count > 0)
            {
                return valid;
            }
        }

        return [CreateLegacyPrimaryNode(config)];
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

        return [CreateLegacyPrimaryNode(config)];
    }

    /// <summary>
    /// Returns <c>true</c> when explicit multi-worker entries are configured (more than one enabled node or explicit pool).
    /// </summary>
    public bool HasExplicitWorkerPool()
    {
        PluginConfiguration config = _configProvider();
        return config.Workers is { Count: > 0 } && config.Workers.Any(w => w.Enabled && !string.IsNullOrWhiteSpace(w.Url));
    }

    /// <summary>
    /// Finds a configured node by its normalized URL (case-insensitive, trailing slash ignored).
    /// </summary>
    public WorkerNodeConfig? FindNodeByUrl(string? workerUrl)
    {
        if (string.IsNullOrWhiteSpace(workerUrl))
        {
            return null;
        }

        string target = workerUrl.Trim().TrimEnd('/');
        return GetAllNodes().FirstOrDefault(n =>
            string.Equals(n.GetEffectiveUrl(), target, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// Resolves the effective API key for a node, falling back to <see cref="PluginConfiguration.WorkerApiKey"/>.
    /// </summary>
    public string ResolveApiKey(WorkerNodeConfig? node)
    {
        PluginConfiguration config = _configProvider();
        return node is not null && !string.IsNullOrWhiteSpace(node.ApiKey)
            ? node.ApiKey
            : config.WorkerApiKey;
    }

    /// <summary>
    /// Invalidates the cached health probe status so the next call re-probes all hosts immediately.
    /// </summary>
    public void InvalidateCache()
    {
        _cacheExpiresUtc = DateTime.MinValue;
    }

    /// <summary>
    /// Probes all configured enabled workers and caches health + latency for 15 seconds.
    /// </summary>
    public async Task<List<WorkerPoolNodeStatus>> GetPoolStatusAsync(
        bool forceRefresh = false,
        CancellationToken cancellationToken = default)
        => await GetPoolStatusAsync(forceRefresh, includeDetails: false, cancellationToken).ConfigureAwait(false);

    /// <summary>
    /// Probes configured workers; when <paramref name="includeDetails"/> is <c>true</c>,
    /// also queries <c>/gpu</c> with authentication and includes disabled nodes for Dashboard display.
    /// </summary>
    public async Task<List<WorkerPoolNodeStatus>> GetPoolStatusAsync(
        bool forceRefresh,
        bool includeDetails,
        CancellationToken cancellationToken = default)
    {
        if (!forceRefresh && !includeDetails && DateTime.UtcNow < _cacheExpiresUtc && _cachedStatuses.Count > 0)
        {
            return _cachedStatuses;
        }

        await _probeLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (!forceRefresh && !includeDetails && DateTime.UtcNow < _cacheExpiresUtc && _cachedStatuses.Count > 0)
            {
                return _cachedStatuses;
            }

            List<WorkerNodeConfig> nodes = includeDetails ? GetAllNodes() : GetConfiguredNodes();
            Task<WorkerPoolNodeStatus>[] tasks = nodes
                .Select(n => ProbeNodeAsync(n, includeDetails, cancellationToken))
                .ToArray();
            WorkerPoolNodeStatus[] results = await Task.WhenAll(tasks).ConfigureAwait(false);

            if (!includeDetails)
            {
                _cachedStatuses = [.. results];
                _cacheExpiresUtc = DateTime.UtcNow.AddSeconds(15);
            }
            else
            {
                _cachedStatuses = results.Where(r => r.Enabled).ToList();
                _cacheExpiresUtc = DateTime.UtcNow.AddSeconds(15);
            }

            return [.. results];
        }
        finally
        {
            _probeLock.Release();
        }
    }

    /// <summary>
    /// Returns the lowest-latency online worker that permits real-time sessions.
    /// </summary>
    public async Task<WorkerNodeConfig> SelectRealtimeWorkerAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> candidates = await SelectRealtimeWorkerCandidatesAsync(cancellationToken)
            .ConfigureAwait(false);
        return candidates[0];
    }

    /// <summary>
    /// Returns all candidate real-time workers ordered by online status, lowest latency, and priority.
    /// </summary>
    public async Task<List<WorkerNodeConfig>> SelectRealtimeWorkerCandidatesAsync(
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        if (nodes.Count == 1)
        {
            return nodes;
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        List<WorkerNodeConfig> online = statuses
            .Where(s => s.Online && s.AllowRealtime)
            .OrderBy(s => s.LatencyMs ?? double.MaxValue)
            .ThenBy(s => s.Priority)
            .Select(s => nodes.FirstOrDefault(n =>
                string.Equals(n.GetEffectiveUrl(), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase)))
            .Where(n => n is not null)
            .Select(n => n!)
            .ToList();

        if (online.Count > 0)
        {
            return online;
        }

        List<WorkerNodeConfig> configuredRt = nodes.Where(n => n.AllowRealtime).ToList();
        return configuredRt.Count > 0 ? configuredRt : [nodes[0]];
    }

    /// <summary>
    /// Returns the highest-priority / lowest-latency online worker (for general metadata, models, preview, or visual classification).
    /// </summary>
    public async Task<WorkerNodeConfig> SelectAnyOnlineWorkerAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> online = await GetOnlineWorkersAsync(cancellationToken).ConfigureAwait(false);
        if (online.Count > 0)
        {
            return online[0];
        }

        return GetConfiguredNodes()[0];
    }

    /// <summary>
    /// Returns all currently online enabled workers ordered by priority then latency.
    /// </summary>
    public async Task<List<WorkerNodeConfig>> GetOnlineWorkersAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        if (nodes.Count == 1)
        {
            return nodes;
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        return statuses
            .Where(s => s.Online)
            .OrderBy(s => s.Priority)
            .ThenBy(s => s.LatencyMs ?? double.MaxValue)
            .Select(s => nodes.FirstOrDefault(n =>
                string.Equals(n.GetEffectiveUrl(), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase)))
            .Where(n => n is not null)
            .Select(n => n!)
            .ToList();
    }

    /// <summary>
    /// Selects an online batch-capable worker (round-robin across online nodes ordered by priority).
    /// </summary>
    public async Task<WorkerNodeConfig> SelectBatchWorkerAsync(CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? selected = await SelectBatchWorkerAsync(
            activeJobsByWorkerUrl: null,
            excludeUrls: null,
            cancellationToken: cancellationToken).ConfigureAwait(false);
        if (selected is not null)
        {
            return selected;
        }

        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        return nodes.FirstOrDefault(n => n.AllowBatch) ?? nodes[0];
    }

    /// <summary>
    /// Capacity- and load-aware batch worker selection across all online batch-capable hosts.
    /// When <paramref name="activeJobsByWorkerUrl"/> is provided, skips nodes that have already
    /// reached their <see cref="WorkerNodeConfig.MaxConcurrentJobs"/> limit and returns <c>null</c>
    /// if all eligible nodes are full.
    /// </summary>
    public async Task<WorkerNodeConfig?> SelectBatchWorkerAsync(
        IReadOnlyDictionary<string, int>? activeJobsByWorkerUrl,
        IReadOnlySet<string>? excludeUrls = null,
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        if (nodes.Count == 1)
        {
            WorkerNodeConfig single = nodes[0];
            string singleUrl = single.GetEffectiveUrl();
            if (excludeUrls is not null && excludeUrls.Contains(singleUrl))
            {
                return null;
            }

            if (activeJobsByWorkerUrl is not null)
            {
                int active = activeJobsByWorkerUrl.GetValueOrDefault(singleUrl, 0);
                if (active >= Math.Max(1, single.MaxConcurrentJobs))
                {
                    return null;
                }
            }

            return single;
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        var onlineBatch = statuses
            .Where(s => s.Online && s.AllowBatch)
            .Select(s => new
            {
                Status = s,
                Node = nodes.FirstOrDefault(n =>
                    string.Equals(n.GetEffectiveUrl(), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase))
            })
            .Where(x => x.Node is not null)
            .Where(x => excludeUrls is null || !excludeUrls.Contains(x.Node!.GetEffectiveUrl()))
            .ToList();

        if (onlineBatch.Count == 0)
        {
            return null;
        }

        if (activeJobsByWorkerUrl is null)
        {
            List<WorkerNodeConfig> ordered = onlineBatch
                .OrderBy(x => x.Status.Priority)
                .ThenBy(x => x.Status.LatencyMs ?? double.MaxValue)
                .Select(x => x.Node!)
                .ToList();
            int idx = (Interlocked.Increment(ref _batchRoundRobin) - 1) % ordered.Count;
            return ordered[idx];
        }

        var withCapacity = onlineBatch
            .Select(x =>
            {
                string url = x.Node!.GetEffectiveUrl();
                int active = activeJobsByWorkerUrl.GetValueOrDefault(url, 0);
                int cap = Math.Max(1, x.Node.MaxConcurrentJobs);
                return new
                {
                    x.Node,
                    x.Status,
                    Active = active,
                    Capacity = cap,
                    Utilization = (double)active / cap
                };
            })
            .Where(x => x.Active < x.Capacity)
            .OrderBy(x => x.Utilization)
            .ThenBy(x => x.Status.Priority)
            .ThenBy(x => x.Status.LatencyMs ?? double.MaxValue)
            .ToList();

        if (withCapacity.Count == 0)
        {
            return null;
        }

        // Break exact utilization+priority ties via round-robin so identical hosts split evenly.
        var best = withCapacity[0];
        var tied = withCapacity
            .Where(x =>
                Math.Abs(x.Utilization - best.Utilization) < 1e-6 &&
                x.Status.Priority == best.Status.Priority)
            .ToList();

        if (tied.Count > 1)
        {
            int idx = (Interlocked.Increment(ref _batchRoundRobin) - 1) % tied.Count;
            return tied[idx].Node;
        }

        return best.Node;
    }

    /// <summary>
    /// Probes an individual worker node (configured or ad-hoc for Dashboard testing).
    /// </summary>
    public async Task<WorkerPoolNodeStatus> ProbeNodeAsync(
        WorkerNodeConfig node,
        bool includeDetails = false,
        CancellationToken cancellationToken = default)
    {
        string baseUrl = node.GetEffectiveUrl();
        int pathMappingCount = node.PathMappings?.Count ?? 0;

        if (!node.Enabled && !includeDetails)
        {
            return new WorkerPoolNodeStatus
            {
                Name = node.Name,
                Url = baseUrl,
                Priority = node.Priority,
                MaxConcurrentJobs = Math.Max(1, node.MaxConcurrentJobs),
                MaxRealtimeSessions = node.MaxRealtimeSessions,
                AllowRealtime = node.AllowRealtime,
                AllowBatch = node.AllowBatch,
                Enabled = false,
                Online = false,
                PathMappingCount = pathMappingCount,
                Error = "Disabled"
            };
        }

        if (string.IsNullOrWhiteSpace(baseUrl) || !Uri.TryCreate(baseUrl + "/", UriKind.Absolute, out Uri? baseUri))
        {
            return new WorkerPoolNodeStatus
            {
                Name = node.Name,
                Url = baseUrl,
                Priority = node.Priority,
                MaxConcurrentJobs = Math.Max(1, node.MaxConcurrentJobs),
                MaxRealtimeSessions = node.MaxRealtimeSessions,
                AllowRealtime = node.AllowRealtime,
                AllowBatch = node.AllowBatch,
                Enabled = node.Enabled,
                Online = false,
                PathMappingCount = pathMappingCount,
                Error = "Invalid worker URL"
            };
        }

        var sw = Stopwatch.StartNew();
        try
        {
            using HttpClient client = _httpClientFactory.CreateClient(PluginServiceRegistrator.WorkerHttpClientName);
            client.Timeout = TimeSpan.FromSeconds(5);
            using var req = new HttpRequestMessage(HttpMethod.Get, new Uri(baseUri, "health"));
            using HttpResponseMessage res = await client.SendAsync(req, cancellationToken).ConfigureAwait(false);
            sw.Stop();
            if (!res.IsSuccessStatusCode)
            {
                return new WorkerPoolNodeStatus
                {
                    Name = node.Name,
                    Url = baseUrl,
                    Priority = node.Priority,
                    MaxConcurrentJobs = Math.Max(1, node.MaxConcurrentJobs),
                    MaxRealtimeSessions = node.MaxRealtimeSessions,
                    AllowRealtime = node.AllowRealtime,
                    AllowBatch = node.AllowBatch,
                    Enabled = node.Enabled,
                    Online = false,
                    LatencyMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                    PathMappingCount = pathMappingCount,
                    Error = $"HTTP {(int)res.StatusCode}"
                };
            }

            WorkerHealthResponse? health = await res.Content
                .ReadFromJsonAsync<WorkerHealthResponse>(JsonOptions, cancellationToken)
                .ConfigureAwait(false);
            bool ok = health is not null && string.Equals(health.Status, "ok", StringComparison.OrdinalIgnoreCase);

            bool? authValid = null;
            int gpuCount = 0;
            List<string> gpuNames = [];
            string? detailError = null;

            if (ok && includeDetails)
            {
                try
                {
                    using var gpuReq = new HttpRequestMessage(HttpMethod.Get, new Uri(baseUri, "gpu"));
                    string apiKey = ResolveApiKey(node);
                    if (!string.IsNullOrWhiteSpace(apiKey))
                    {
                        gpuReq.Headers.Add("X-API-Key", apiKey);
                    }

                    using HttpResponseMessage gpuRes = await client.SendAsync(gpuReq, cancellationToken).ConfigureAwait(false);
                    if (gpuRes.IsSuccessStatusCode)
                    {
                        authValid = true;
                        WorkerGpuStatusResponse? gpuInfo = await gpuRes.Content
                            .ReadFromJsonAsync<WorkerGpuStatusResponse>(JsonOptions, cancellationToken)
                            .ConfigureAwait(false);
                        if (gpuInfo?.Gpus is not null)
                        {
                            gpuCount = gpuInfo.Gpus.Count;
                            gpuNames = gpuInfo.Gpus.Select(g => g.Name).Where(n => !string.IsNullOrWhiteSpace(n)).ToList();
                        }
                    }
                    else if ((int)gpuRes.StatusCode is 401 or 403)
                    {
                        authValid = false;
                        detailError = $"API key rejected (HTTP {(int)gpuRes.StatusCode})";
                    }
                    else
                    {
                        detailError = $"GPU probe returned HTTP {(int)gpuRes.StatusCode}";
                    }
                }
                catch (Exception ex)
                {
                    detailError = $"GPU probe failed: {ex.Message}";
                }
            }

            return new WorkerPoolNodeStatus
            {
                Name = node.Name,
                Url = baseUrl,
                Priority = node.Priority,
                MaxConcurrentJobs = Math.Max(1, node.MaxConcurrentJobs),
                MaxRealtimeSessions = node.MaxRealtimeSessions,
                AllowRealtime = node.AllowRealtime,
                AllowBatch = node.AllowBatch,
                Enabled = node.Enabled,
                Online = ok,
                AuthValid = authValid,
                LatencyMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                Version = health?.Version,
                RuntimeTier = health?.RuntimeTier,
                TensorRtVersion = health?.TensorRtVersion,
                CacheFreeGb = health?.CacheFreeGb,
                MinFreeGb = health?.MinFreeGb,
                GpuCount = gpuCount,
                GpuNames = gpuNames,
                PathMappingCount = pathMappingCount,
                Error = detailError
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
                MaxConcurrentJobs = Math.Max(1, node.MaxConcurrentJobs),
                MaxRealtimeSessions = node.MaxRealtimeSessions,
                AllowRealtime = node.AllowRealtime,
                AllowBatch = node.AllowBatch,
                Enabled = node.Enabled,
                Online = false,
                LatencyMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                PathMappingCount = pathMappingCount,
                Error = ex.Message
            };
        }
    }

    private static WorkerNodeConfig CreateLegacyPrimaryNode(PluginConfiguration config)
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
