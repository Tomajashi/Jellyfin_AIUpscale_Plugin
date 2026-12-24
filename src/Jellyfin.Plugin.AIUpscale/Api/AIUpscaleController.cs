using System.Net.Mime;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Injection;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Api;

/// <summary>
/// REST API endpoints exposed by the AI Upscale plugin.
/// </summary>
[ApiController]
[Route("AIUpscale")]
[Produces(MediaTypeNames.Application.Json)]
public class AIUpscaleController : ControllerBase
{
    private readonly IHttpClientFactory _httpClientFactory;
    private readonly ILogger<AIUpscaleController> _logger;

    /// <summary>
    /// Initializes a new instance of the <see cref="AIUpscaleController"/> class.
    /// </summary>
    public AIUpscaleController(
        IHttpClientFactory httpClientFactory,
        ILogger<AIUpscaleController> logger)
    {
        _httpClientFactory = httpClientFactory;
        _logger = logger;
    }

    /// <summary>
    /// Returns plugin version, injection status, and live Docker worker health probe.
    /// </summary>
    [HttpGet("Status")]
    [Authorize]
    [ProducesResponseType(StatusCodes.Status200OK)]
    public async Task<ActionResult<PluginStatusDto>> GetStatus(CancellationToken cancellationToken)
    {
        PluginConfiguration config = Plugin.Instance?.Configuration ?? new PluginConfiguration();
        var status = new PluginStatusDto
        {
            PluginVersion = typeof(Plugin).Assembly.GetName().Version?.ToString() ?? "0.1.0.0",
            WorkerUrl = config.WorkerUrl,
            RealtimeEnabled = config.RealtimeEnabled,
            FileTransformationRegistered = FileTransformationRegistration.IsRegistered
        };

        try
        {
            using HttpClient client = _httpClientFactory.CreateClient(PluginServiceRegistrator.WorkerHttpClientName);
            client.Timeout = TimeSpan.FromSeconds(Math.Clamp(config.WorkerTimeoutSeconds, 3, 60));

            Uri healthUri = new(new Uri(config.WorkerUrl.TrimEnd('/') + "/"), "health");
            using HttpRequestMessage request = new(HttpMethod.Get, healthUri);
            if (!string.IsNullOrWhiteSpace(config.WorkerApiKey))
            {
                request.Headers.Add("X-API-Key", config.WorkerApiKey);
            }

            using HttpResponseMessage response = await client.SendAsync(request, cancellationToken).ConfigureAwait(false);
            if (response.IsSuccessStatusCode)
            {
                string body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
                using JsonDocument doc = JsonDocument.Parse(body);
                status.WorkerReachable = true;
                if (doc.RootElement.TryGetProperty("version", out JsonElement versionEl))
                {
                    status.WorkerVersion = versionEl.GetString();
                }

                if (doc.RootElement.TryGetProperty("runtime_tier", out JsonElement tierEl))
                {
                    status.WorkerTier = tierEl.GetString();
                }
            }
            else
            {
                status.WorkerError = $"HTTP {(int)response.StatusCode}";
            }
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or UriFormatException or JsonException)
        {
            _logger.LogDebug(ex, "Worker health check failed for {WorkerUrl}", config.WorkerUrl);
            status.WorkerError = ex.Message;
        }

        return Ok(status);
    }
}

/// <summary>
/// Summary status payload returned by <c>GET /AIUpscale/Status</c>.
/// </summary>
public sealed class PluginStatusDto
{
    public string PluginVersion { get; set; } = string.Empty;

    public string WorkerUrl { get; set; } = string.Empty;

    public bool RealtimeEnabled { get; set; }

    public bool FileTransformationRegistered { get; set; }

    public bool WorkerReachable { get; set; }

    public string? WorkerVersion { get; set; }

    public string? WorkerTier { get; set; }

    public string? WorkerError { get; set; }
}
