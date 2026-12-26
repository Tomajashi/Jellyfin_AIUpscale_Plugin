using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Maintains persistent authenticated <c>WS /events</c> connections to every configured
/// local or remote worker host so batch job progress updates, targeted library refreshes,
/// and next-job dispatches happen immediately across the entire multi-worker pool.
/// </summary>
public sealed class WorkerEventListener : BackgroundService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private readonly JobManager _jobManager;
    private readonly WorkerPoolRouter? _poolRouter;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<WorkerEventListener> _logger;

    public WorkerEventListener(
        JobManager jobManager,
        ILogger<WorkerEventListener> logger,
        WorkerPoolRouter? poolRouter = null)
        : this(
            jobManager,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger,
            poolRouter)
    {
    }

    internal WorkerEventListener(
        JobManager jobManager,
        Func<PluginConfiguration> configProvider,
        ILogger<WorkerEventListener> logger,
        WorkerPoolRouter? poolRouter = null)
    {
        _jobManager = jobManager;
        _configProvider = configProvider;
        _logger = logger;
        _poolRouter = poolRouter;
    }

    /// <summary>
    /// Converts a worker HTTP(S) base URL into its <c>ws(s)://.../events</c> URI.
    /// </summary>
    public static Uri BuildEventsWebSocketUri(string? workerUrl)
    {
        string raw = string.IsNullOrWhiteSpace(workerUrl)
            ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
            : workerUrl.Trim().TrimEnd('/');

        var httpUri = new Uri(raw + "/");
        var wsUri = new Uri(httpUri, "events");
        var builder = new UriBuilder(wsUri)
        {
            Scheme = string.Equals(wsUri.Scheme, "https", StringComparison.OrdinalIgnoreCase)
                ? "wss"
                : "ws"
        };
        return builder.Uri;
    }

    /// <inheritdoc />
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var active = new Dictionary<string, (CancellationTokenSource Cts, Task Runner)>(StringComparer.Ordinal);

        try
        {
            while (!stoppingToken.IsCancellationRequested)
            {
                List<(string Key, string Name, string Url, string ApiKey)> desired = GetDesiredTargets();
                var desiredKeys = new HashSet<string>(desired.Select(d => d.Key), StringComparer.Ordinal);

                // Stop listeners for removed, disabled, or reconfigured hosts.
                List<string> toRemove = active.Keys.Where(k => !desiredKeys.Contains(k)).ToList();
                foreach (string key in toRemove)
                {
                    if (active.Remove(key, out (CancellationTokenSource Cts, Task Runner) entry))
                    {
                        entry.Cts.Cancel();
                        _ = entry.Runner.ContinueWith(
                            _ => entry.Cts.Dispose(),
                            CancellationToken.None,
                            TaskContinuationOptions.ExecuteSynchronously,
                            TaskScheduler.Default);
                    }
                }

                // Start listeners for newly added enabled hosts.
                foreach ((string key, string name, string url, string apiKey) in desired)
                {
                    if (active.ContainsKey(key))
                    {
                        continue;
                    }

                    var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
                    Task runner = RunNodeLoopAsync(name, url, apiKey, linkedCts.Token);
                    active[key] = (linkedCts, runner);
                }

                await DelaySafeAsync(TimeSpan.FromSeconds(10), stoppingToken).ConfigureAwait(false);
            }
        }
        finally
        {
            foreach ((CancellationTokenSource cts, _) in active.Values)
            {
                cts.Cancel();
            }

            try
            {
                await Task.WhenAll(active.Values.Select(v => v.Runner)).ConfigureAwait(false);
            }
            catch
            {
                // Shutdown cancellation.
            }

            foreach ((CancellationTokenSource cts, _) in active.Values)
            {
                cts.Dispose();
            }
        }
    }

    private List<(string Key, string Name, string Url, string ApiKey)> GetDesiredTargets()
    {
        PluginConfiguration config = _configProvider();
        List<WorkerNodeConfig> nodes = _poolRouter is not null
            ? _poolRouter.GetConfiguredNodes()
            :
            [
                new WorkerNodeConfig
                {
                    Name = "Primary Worker",
                    Url = string.IsNullOrWhiteSpace(config.WorkerUrl)
                        ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
                        : config.WorkerUrl.Trim().TrimEnd('/'),
                    ApiKey = config.WorkerApiKey,
                    Enabled = true
                }
            ];

        var seenUrls = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var targets = new List<(string Key, string Name, string Url, string ApiKey)>();
        foreach (WorkerNodeConfig node in nodes)
        {
            string url = node.GetEffectiveUrl();
            if (string.IsNullOrWhiteSpace(url) || !seenUrls.Add(url))
            {
                continue;
            }

            string apiKey = !string.IsNullOrWhiteSpace(node.ApiKey) ? node.ApiKey : config.WorkerApiKey;
            string key = $"{url.ToLowerInvariant()}|{apiKey}";
            targets.Add((key, node.Name, url, apiKey));
        }

        return targets;
    }

    private async Task RunNodeLoopAsync(
        string workerName,
        string workerUrl,
        string apiKey,
        CancellationToken ct)
    {
        int backoffSeconds = 2;

        while (!ct.IsCancellationRequested)
        {
            Uri wsUri;
            try
            {
                wsUri = BuildEventsWebSocketUri(workerUrl);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Invalid worker URL '{WorkerUrl}' for WS /events; retrying later.", workerUrl);
                await DelaySafeAsync(TimeSpan.FromSeconds(15), ct).ConfigureAwait(false);
                continue;
            }

            try
            {
                using var ws = new ClientWebSocket();
                ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(20);
                if (!string.IsNullOrWhiteSpace(apiKey))
                {
                    ws.Options.SetRequestHeader("X-API-Key", apiKey);
                }

                using var connectCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                connectCts.CancelAfter(TimeSpan.FromSeconds(10));
                await ws.ConnectAsync(wsUri, connectCts.Token).ConfigureAwait(false);

                _logger.LogInformation("Connected to worker '{Name}' event stream at {Uri}.", workerName, wsUri);
                backoffSeconds = 2;

                await ReceiveLoopAsync(ws, workerName, workerUrl, ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _logger.LogDebug(
                    ex,
                    "Worker '{Name}' WS /events connection closed or failed for {Uri}; reconnecting in {Delay}s.",
                    workerName,
                    wsUri,
                    backoffSeconds);
            }

            await DelaySafeAsync(TimeSpan.FromSeconds(backoffSeconds), ct).ConfigureAwait(false);
            backoffSeconds = Math.Min(30, backoffSeconds * 2);
        }
    }

    private async Task ReceiveLoopAsync(
        ClientWebSocket ws,
        string workerName,
        string workerUrl,
        CancellationToken stoppingToken)
    {
        byte[] buffer = new byte[8192];
        using var messageBuffer = new MemoryStream();

        while (ws.State == WebSocketState.Open && !stoppingToken.IsCancellationRequested)
        {
            messageBuffer.SetLength(0);
            WebSocketReceiveResult result;
            do
            {
                result = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), stoppingToken).ConfigureAwait(false);
                if (result.MessageType == WebSocketMessageType.Close)
                {
                    return;
                }

                if (result.Count > 0)
                {
                    messageBuffer.Write(buffer, 0, result.Count);
                }
            }
            while (!result.EndOfMessage);

            if (result.MessageType != WebSocketMessageType.Text || messageBuffer.Length == 0)
            {
                continue;
            }

            string json = Encoding.UTF8.GetString(messageBuffer.GetBuffer(), 0, (int)messageBuffer.Length);
            WorkerEventMessage? evt;
            try
            {
                evt = JsonSerializer.Deserialize<WorkerEventMessage>(json, JsonOptions);
            }
            catch (JsonException ex)
            {
                _logger.LogDebug(ex, "Ignoring malformed worker event payload.");
                continue;
            }

            if (evt is null ||
                string.Equals(evt.Event, "heartbeat", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(evt.Event, "connected", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            evt.WorkerName = workerName;
            evt.WorkerUrl = workerUrl;

            try
            {
                await _jobManager.ApplyWorkerEventAsync(evt, stoppingToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to apply worker event '{Event}' for job {JobId}.", evt.Event, evt.JobId);
            }
        }
    }

    private static async Task DelaySafeAsync(TimeSpan delay, CancellationToken ct)
    {
        try
        {
            await Task.Delay(delay, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Shutdown or reconfiguration requested.
        }
    }
}
