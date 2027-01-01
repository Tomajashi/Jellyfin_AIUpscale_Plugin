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

        return [WorkerNodeConfig.CreateLegacyPrimary(config)];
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

        return [WorkerNodeConfig.CreateLegacyPrimary(config)];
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
    /// Finds a configured node by its opaque <see cref="WorkerNodeConfig.GetWorkerId"/> identifier.
    /// </summary>
    public WorkerNodeConfig? FindNodeById(string? workerId)
    {
        if (string.IsNullOrWhiteSpace(workerId))
        {
            return null;
        }

        string target = workerId.Trim();
        return GetAllNodes().FirstOrDefault(n =>
            string.Equals(n.GetWorkerId(), target, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// Resolves a configured worker node by either its normalized URL or opaque worker ID.
    /// </summary>
    public WorkerNodeConfig? ResolveNode(string? workerUrlOrId)
        => FindNodeByUrl(workerUrlOrId) ?? FindNodeById(workerUrlOrId);

    /// <summary>
    /// Returns the configured preferred real-time worker URL (normalized, or empty for Auto).
    /// </summary>
    public string GetPreferredRealtimeWorkerUrl()
        => (_configProvider().PreferredRealtimeWorkerUrl ?? string.Empty).Trim().TrimEnd('/');

    /// <summary>
    /// Returns the configured global maximum concurrent real-time sessions.
    /// </summary>
    public int GetGlobalMaxRealtimeSessions()
        => Math.Max(1, _configProvider().MaxRealtimeSessions);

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
    /// Returns the lowest-latency online worker that permits real-time sessions, or <c>null</c>
    /// when all configured workers disallow real-time playback.
    /// </summary>
    public async Task<WorkerNodeConfig?> TrySelectRealtimeWorkerAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> candidates = await SelectRealtimeWorkerCandidatesAsync(cancellationToken)
            .ConfigureAwait(false);
        return candidates.Count > 0 ? candidates[0] : null;
    }

    /// <summary>
    /// Returns the lowest-latency online worker that permits real-time sessions.
    /// </summary>
    public async Task<WorkerNodeConfig> SelectRealtimeWorkerAsync(CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? selected = await TrySelectRealtimeWorkerAsync(cancellationToken).ConfigureAwait(false);
        return selected ?? throw new InvalidOperationException("No enabled worker host allows real-time playback.");
    }

    /// <summary>
    /// Returns all candidate real-time workers ordered by online status, lowest latency, and priority.
    /// Strictly excludes workers with <see cref="WorkerNodeConfig.AllowRealtime"/> set to <c>false</c>.
    /// </summary>
    public async Task<List<WorkerNodeConfig>> SelectRealtimeWorkerCandidatesAsync(
        CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> nodes = GetConfiguredNodes();
        List<WorkerNodeConfig> rtCapable = nodes.Where(n => n.AllowRealtime).ToList();
        if (rtCapable.Count == 0)
        {
            return [];
        }

        if (rtCapable.Count == 1)
        {
            return rtCapable;
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        List<WorkerNodeConfig> online = statuses
            .Where(s => s.Online && s.AllowRealtime)
            .OrderBy(s => s.LatencyMs ?? double.MaxValue)
            .ThenBy(s => s.Priority)
            .Select(s => rtCapable.FirstOrDefault(n =>
                string.Equals(n.GetEffectiveUrl(), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase)))
            .Where(n => n is not null)
            .Select(n => n!)
            .ToList();

        List<WorkerNodeConfig> ordered = online.Count > 0 ? online : rtCapable;
        string preferredUrl = (_configProvider().PreferredRealtimeWorkerUrl ?? string.Empty).Trim().TrimEnd('/');
        if (!string.IsNullOrEmpty(preferredUrl) && ordered.Count > 1)
        {
            int prefIdx = ordered.FindIndex(n =>
                string.Equals(n.GetEffectiveUrl(), preferredUrl, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(n.GetWorkerId(), preferredUrl, StringComparison.OrdinalIgnoreCase));
            if (prefIdx > 0)
            {
                WorkerNodeConfig preferredNode = ordered[prefIdx];
                ordered.RemoveAt(prefIdx);
                ordered.Insert(0, preferredNode);
            }
        }

        return ordered;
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
    /// Returns all enabled batch-capable workers (strictly excluding Real-Time Only hosts with <c>AllowBatch == false</c>).
    /// </summary>
    public List<WorkerNodeConfig> GetBatchCapableNodes()
        => GetConfiguredNodes().Where(n => n.AllowBatch).ToList();

    /// <summary>
    /// Returns all currently online enabled batch-capable workers ordered by priority then latency.
    /// Strictly excludes workers blocked as Real-Time Only (<c>AllowBatch == false</c>).
    /// </summary>
    public async Task<List<WorkerNodeConfig>> GetOnlineBatchWorkersAsync(CancellationToken cancellationToken = default)
    {
        List<WorkerNodeConfig> batchNodes = GetBatchCapableNodes();
        if (batchNodes.Count == 0)
        {
            return [];
        }

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        return statuses
            .Where(s => s.Online && s.AllowBatch)
            .OrderBy(s => s.Priority)
            .ThenBy(s => s.LatencyMs ?? double.MaxValue)
            .Select(s => batchNodes.FirstOrDefault(n =>
                string.Equals(n.GetEffectiveUrl(), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase)))
            .Where(n => n is not null)
            .Select(n => n!)
            .ToList();
    }

    /// <summary>
    /// Selects an online batch-capable worker (round-robin across online nodes ordered by priority).
    /// Never selects a worker blocked as Real-Time Only (<c>AllowBatch == false</c>).
    /// </summary>
    public async Task<WorkerNodeConfig> SelectBatchWorkerAsync(CancellationToken cancellationToken = default)
    {
        WorkerNodeConfig? selected = await SelectBatchWorkerAsync(
            activeJobsByWorkerUrl: null,
            excludeUrls: null,
            distributionMode: null,
            cancellationToken: cancellationToken).ConfigureAwait(false);
        if (selected is not null)
        {
            return selected;
        }

        List<WorkerNodeConfig> batchNodes = GetBatchCapableNodes();
        return batchNodes.Count > 0
            ? batchNodes[0]
            : throw new InvalidOperationException("No enabled worker host allows batch pre-upscaling (all workers are locked to Real-Time Only).");
    }

    /// <summary>
    /// Capacity- and strategy-aware batch worker selection across all online batch-capable hosts.
    /// Strictly ignores any worker with <see cref="WorkerNodeConfig.AllowBatch"/> set to <c>false</c>.
    /// </summary>
    public Task<WorkerNodeConfig?> SelectBatchWorkerAsync(
        IReadOnlyDictionary<string, int>? activeJobsByWorkerUrl,
        IReadOnlySet<string>? excludeUrls = null,
        CancellationToken cancellationToken = default)
        => SelectBatchWorkerAsync(activeJobsByWorkerUrl, excludeUrls, distributionMode: null, cancellationToken);

    /// <summary>
    /// Capacity- and strategy-aware batch worker selection across all online batch-capable hosts,
    /// honoring <see cref="PluginConfiguration.QueueDistributionMode"/> (or <paramref name="distributionMode"/>)
    /// and optional <paramref name="requiredTargetHeight"/> cap.
    /// Strictly excludes workers locked to Real-Time Only (<c>AllowBatch == false</c>).
    /// </summary>
    public async Task<WorkerNodeConfig?> SelectBatchWorkerAsync(
        IReadOnlyDictionary<string, int>? activeJobsByWorkerUrl,
        IReadOnlySet<string>? excludeUrls,
        string? distributionMode,
        CancellationToken cancellationToken = default,
        int? requiredTargetHeight = null)
    {
        List<WorkerNodeConfig> batchNodes = GetBatchCapableNodes()
            .Where(n => n.CanHandleBatchJob(requiredTargetHeight ?? 0))
            .ToList();
        if (batchNodes.Count == 0)
        {
            return null;
        }

        string mode = NormalizeDistributionMode(distributionMode ?? _configProvider().QueueDistributionMode);

        List<WorkerPoolNodeStatus> statuses = await GetPoolStatusAsync(false, cancellationToken).ConfigureAwait(false);
        var onlineBatch = statuses
            .Where(s => s.Online && s.AllowBatch)
            .Select(s => new
            {
                Status = s,
                Node = batchNodes.FirstOrDefault(n =>
                    string.Equals(n.GetEffectiveUrl(), s.Url.TrimEnd('/'), StringComparison.OrdinalIgnoreCase))
            })
            .Where(x => x.Node is not null)
            .Where(x => excludeUrls is null || !excludeUrls.Contains(x.Node!.GetEffectiveUrl()))
            .ToList();

        if (onlineBatch.Count == 0)
        {
            return null;
        }

        // In SingleWorker mode, restrict batch dispatch to only the highest-priority online batch host.
        if (string.Equals(mode, "single_worker", StringComparison.Ordinal))
        {
            var primary = onlineBatch
                .OrderBy(x => x.Status.Priority)
                .ThenBy(x => x.Status.LatencyMs ?? double.MaxValue)
                .First();
            if (activeJobsByWorkerUrl is not null)
            {
                int active = activeJobsByWorkerUrl.GetValueOrDefault(primary.Node!.GetEffectiveUrl(), 0);
                if (active >= Math.Max(1, primary.Node.MaxConcurrentJobs))
                {
                    return null;
                }
            }

            return primary.Node;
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
                    Remaining = cap - active,
                    Utilization = (double)active / cap
                };
            })
            .Where(x => x.Active < x.Capacity)
            .ToList();

        if (withCapacity.Count == 0)
        {
            return null;
        }

        if (string.Equals(mode, "priority_fill", StringComparison.Ordinal))
        {
            return withCapacity
                .OrderBy(x => x.Status.Priority)
                .ThenBy(x => x.Status.LatencyMs ?? double.MaxValue)
                .First()
                .Node;
        }

        if (string.Equals(mode, "split_round_robin", StringComparison.Ordinal))
        {
            var orderedRr = withCapacity
                .OrderBy(x => x.Status.Priority)
                .ThenBy(x => x.Node!.Name, StringComparer.OrdinalIgnoreCase)
                .ToList();
            int idx = (Interlocked.Increment(ref _batchRoundRobin) - 1) % orderedRr.Count;
            return orderedRr[idx].Node;
        }

        if (string.Equals(mode, "split_weighted", StringComparison.Ordinal))
        {
            // Weighted capacity split: prefer lowest utilization ratio, then largest remaining slots,
            // so a 2-GPU host (cap=2) absorbs proportionally more jobs than a 1-GPU host (cap=1).
            return withCapacity
                .OrderBy(x => x.Utilization)
                .ThenByDescending(x => x.Remaining)
                .ThenBy(x => x.Status.Priority)
                .ThenBy(x => x.Status.LatencyMs ?? double.MaxValue)
                .First()
                .Node;
        }

        // Default: split_balanced — pick host with lowest active-job utilization, breaking exact ties round-robin.
        var balanced = withCapacity
            .OrderBy(x => x.Active)
            .ThenBy(x => x.Utilization)
            .ThenBy(x => x.Status.Priority)
            .ThenBy(x => x.Status.LatencyMs ?? double.MaxValue)
            .ToList();

        var best = balanced[0];
        var tied = balanced
            .Where(x =>
                x.Active == best.Active &&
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
    /// Normalizes a queue distribution mode string to one of the supported canonical values.
    /// </summary>
    public static string NormalizeDistributionMode(string? raw)
    {
        return (raw ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "split_round_robin" or "round_robin" => "split_round_robin",
            "split_weighted" or "weighted" => "split_weighted",
            "priority_fill" or "priority" => "priority_fill",
            "single_worker" or "single" => "single_worker",
            _ => "split_balanced"
        };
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

        if (!node.Enabled && !includeDetails)
        {
            return CreateNodeStatus(node, baseUrl, enabled: false, online: false, error: "Disabled");
        }

        if (string.IsNullOrWhiteSpace(baseUrl) || !Uri.TryCreate(baseUrl + "/", UriKind.Absolute, out Uri? baseUri))
        {
            return CreateNodeStatus(node, baseUrl, enabled: node.Enabled, online: false, error: "Invalid worker URL");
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
                return CreateNodeStatus(
                    node,
                    baseUrl,
                    enabled: node.Enabled,
                    online: false,
                    latencyMs: Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                    error: $"HTTP {(int)res.StatusCode}");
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

            return CreateNodeStatus(
                node,
                baseUrl,
                enabled: node.Enabled,
                online: ok,
                authValid: authValid,
                latencyMs: Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                version: health?.Version,
                runtimeTier: health?.RuntimeTier,
                tensorRtVersion: health?.TensorRtVersion,
                cacheFreeGb: health?.CacheFreeGb,
                minFreeGb: health?.MinFreeGb,
                gpuCount: gpuCount,
                gpuNames: gpuNames,
                error: detailError);
        }
        catch (Exception ex)
        {
            sw.Stop();
            _logger.LogDebug(ex, "Health probe failed for worker node {Name} ({Url}).", node.Name, baseUrl);
            return CreateNodeStatus(
                node,
                baseUrl,
                enabled: node.Enabled,
                online: false,
                latencyMs: Math.Round(sw.Elapsed.TotalMilliseconds, 1),
                error: ex.Message);
        }
    }

    private static WorkerPoolNodeStatus CreateNodeStatus(
        WorkerNodeConfig node,
        string baseUrl,
        bool enabled,
        bool online,
        bool? authValid = null,
        double? latencyMs = null,
        string? version = null,
        string? runtimeTier = null,
        string? tensorRtVersion = null,
        double? cacheFreeGb = null,
        double? minFreeGb = null,
        int gpuCount = 0,
        List<string>? gpuNames = null,
        string? error = null)
        => new()
        {
            WorkerId = WorkerNodeConfig.ComputeWorkerId(baseUrl),
            Name = node.Name,
            Url = baseUrl,
            Priority = node.Priority,
            MaxConcurrentJobs = Math.Max(1, node.MaxConcurrentJobs),
            MaxRealtimeSessions = Math.Max(0, node.MaxRealtimeSessions),
            MaxTargetHeight = Math.Max(0, node.MaxTargetHeight),
            GpuIndex = node.GpuIndex,
            Precision = string.IsNullOrWhiteSpace(node.Precision) ? null : node.Precision.Trim(),
            PreferredCodec = string.IsNullOrWhiteSpace(node.PreferredCodec) ? null : node.PreferredCodec.Trim(),
            PreferredPreset = string.IsNullOrWhiteSpace(node.PreferredPreset) ? null : node.PreferredPreset.Trim(),
            ChunkSeconds = Math.Max(0, node.ChunkSeconds),
            AllowCpuEncodeFallback = node.AllowCpuEncodeFallback,
            Notes = string.IsNullOrWhiteSpace(node.Notes) ? null : node.Notes.Trim(),
            AllowRealtime = node.AllowRealtime,
            AllowBatch = node.AllowBatch,
            Enabled = enabled,
            Online = online,
            AuthValid = authValid,
            LatencyMs = latencyMs,
            Version = version,
            RuntimeTier = runtimeTier,
            TensorRtVersion = tensorRtVersion,
            CacheFreeGb = cacheFreeGb,
            MinFreeGb = minFreeGb,
            GpuCount = gpuCount,
            GpuNames = gpuNames ?? [],
            PathMappingCount = node.PathMappings?.Count ?? 0,
            Error = error
        };
}
