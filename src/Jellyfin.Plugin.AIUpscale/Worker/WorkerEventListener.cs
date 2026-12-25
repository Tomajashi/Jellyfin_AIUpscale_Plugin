using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Worker;

/// <summary>
/// Maintains a persistent authenticated <c>WS /events</c> connection to the Dockerized worker
/// so batch job progress updates, targeted library refreshes, and next-job dispatches happen
/// immediately without waiting for the periodic <see cref="ProcessQueueTask"/> poll.
/// </summary>
public sealed class WorkerEventListener : BackgroundService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private readonly JobManager _jobManager;
    private readonly Func<PluginConfiguration> _configProvider;
    private readonly ILogger<WorkerEventListener> _logger;

    public WorkerEventListener(
        JobManager jobManager,
        ILogger<WorkerEventListener> logger)
        : this(
            jobManager,
            () => Plugin.Instance?.Configuration ?? new PluginConfiguration(),
            logger)
    {
    }

    internal WorkerEventListener(
        JobManager jobManager,
        Func<PluginConfiguration> configProvider,
        ILogger<WorkerEventListener> logger)
    {
        _jobManager = jobManager;
        _configProvider = configProvider;
        _logger = logger;
    }

    /// <summary>
    /// Converts the configured worker HTTP(S) base URL into its <c>ws(s)://.../events</c> URI.
    /// </summary>
    public static Uri BuildEventsWebSocketUri(string? workerUrl)
    {
        string raw = string.IsNullOrWhiteSpace(workerUrl)
            ? $"http://aiupscale-worker:{PluginConfiguration.DefaultWorkerPort}"
            : workerUrl.TrimEnd('/');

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
        int backoffSeconds = 2;

        while (!stoppingToken.IsCancellationRequested)
        {
            PluginConfiguration config = _configProvider();
            Uri wsUri;
            try
            {
                wsUri = BuildEventsWebSocketUri(config.WorkerUrl);
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "Invalid WorkerUrl '{WorkerUrl}' for WS /events; retrying later.", config.WorkerUrl);
                await DelaySafeAsync(TimeSpan.FromSeconds(15), stoppingToken).ConfigureAwait(false);
                continue;
            }

            try
            {
                using var ws = new ClientWebSocket();
                ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(20);
                if (!string.IsNullOrWhiteSpace(config.WorkerApiKey))
                {
                    ws.Options.SetRequestHeader("X-API-Key", config.WorkerApiKey);
                }

                using var connectCts = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
                connectCts.CancelAfter(TimeSpan.FromSeconds(10));
                await ws.ConnectAsync(wsUri, connectCts.Token).ConfigureAwait(false);

                _logger.LogInformation("Connected to worker event stream at {Uri}.", wsUri);
                backoffSeconds = 2;

                await ReceiveLoopAsync(ws, stoppingToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _logger.LogDebug(
                    ex,
                    "Worker WS /events connection closed or failed for {Uri}; reconnecting in {Delay}s.",
                    wsUri,
                    backoffSeconds);
            }

            await DelaySafeAsync(TimeSpan.FromSeconds(backoffSeconds), stoppingToken).ConfigureAwait(false);
            backoffSeconds = Math.Min(30, backoffSeconds * 2);
        }
    }

    private async Task ReceiveLoopAsync(ClientWebSocket ws, CancellationToken stoppingToken)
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
            // Shutdown requested.
        }
    }
}
