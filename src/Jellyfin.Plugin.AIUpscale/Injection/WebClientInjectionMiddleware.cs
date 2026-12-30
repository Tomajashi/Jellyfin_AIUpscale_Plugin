using System.Security.Claims;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Sessions;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Entities;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Injection;

/// <summary>
/// Registers <see cref="WebClientInjectionMiddleware"/> into Jellyfin's ASP.NET Core HTTP pipeline
/// so <c>aiupscale.js</c> and <c>aiupscale.css</c> load automatically in Jellyfin Web and
/// Jellyfin Media Player, and active real-time AI upscale streams are seamlessly routed through
/// Jellyfin's standard <c>/Items/{itemId}/PlaybackInfo</c> response.
/// </summary>
public sealed class WebClientInjectionStartupFilter : IStartupFilter
{
    /// <summary>
    /// Gets a value indicating whether the built-in ASP.NET Core injection middleware was registered.
    /// </summary>
    public static bool IsActive { get; internal set; }

    /// <inheritdoc />
    public Action<IApplicationBuilder> Configure(Action<IApplicationBuilder> next)
    {
        IsActive = true;
        return app =>
        {
            app.UseMiddleware<WebClientInjectionMiddleware>();
            next(app);
        };
    }
}

/// <summary>
/// Non-destructive in-memory HTTP middleware that:
/// 1) Idempotently injects the AI Upscale client stylesheet and script into Jellyfin's <c>index.html</c>.
/// 2) When a user has activated real-time AI upscaling for a video item, rewrites
///    <c>POST /Items/{itemId}/PlaybackInfo</c> responses so both Jellyfin Web (<c>hls.js</c>) and
///    Jellyfin Media Player (<c>mpv</c>) stream directly from the authenticated AI upscale HLS proxy
///    using the item's real GUID (avoiding synthetic MediaSourceId validation errors).
/// </summary>
public sealed class WebClientInjectionMiddleware
{
    private static readonly Regex PlaybackInfoPathRegex = new(
        @"/Items/([0-9a-fA-F-]{32,36})/PlaybackInfo/?$",
        RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private readonly RequestDelegate _next;
    private readonly ILogger<WebClientInjectionMiddleware> _logger;
    private readonly RealtimeSessionManager? _realtimeSessions;
    private readonly ILibraryManager? _libraryManager;

    /// <summary>
    /// Initializes a new instance of the <see cref="WebClientInjectionMiddleware"/> class.
    /// </summary>
    public WebClientInjectionMiddleware(
        RequestDelegate next,
        ILogger<WebClientInjectionMiddleware> logger,
        RealtimeSessionManager? realtimeSessions = null,
        ILibraryManager? libraryManager = null)
    {
        _next = next;
        _logger = logger;
        _realtimeSessions = realtimeSessions;
        _libraryManager = libraryManager;
    }

    /// <summary>
    /// Returns <c>true</c> if the request path targets Jellyfin Web's <c>index.html</c> entry page.
    /// </summary>
    public static bool IsIndexHtmlPath(PathString path)
    {
        string value = path.Value ?? string.Empty;
        if (string.IsNullOrEmpty(value))
        {
            return false;
        }

        return value.EndsWith("/web/index.html", StringComparison.OrdinalIgnoreCase)
            || value.Equals("/index.html", StringComparison.OrdinalIgnoreCase)
            || value.Equals("/web", StringComparison.OrdinalIgnoreCase)
            || value.Equals("/web/", StringComparison.OrdinalIgnoreCase)
            || value.EndsWith("/web/", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Extracts the item GUID when the request targets <c>/Items/{itemId}/PlaybackInfo</c>.
    /// </summary>
    public static bool TryExtractPlaybackInfoItemId(PathString path, out Guid itemId)
    {
        itemId = Guid.Empty;
        string value = path.Value ?? string.Empty;
        if (string.IsNullOrEmpty(value))
        {
            return false;
        }

        Match match = PlaybackInfoPathRegex.Match(value);
        return match.Success && Guid.TryParse(match.Groups[1].Value, out itemId);
    }

    /// <summary>
    /// Rewrites a Jellyfin <c>PlaybackInfoResponse</c> JSON payload so every MediaSource routes
    /// through the active real-time AI upscale HLS proxy (<see cref="RealtimeSessionRecord.PlaylistUrl"/>)
    /// while preserving the real item/source GUIDs, audio tracks, and external subtitles.
    /// </summary>
    public static string RewritePlaybackInfoJson(string json, RealtimeSessionRecord session)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            return json;
        }

        JsonNode? rootNode = JsonNode.Parse(json);
        if (rootNode is not JsonObject root || root["MediaSources"] is not JsonArray sources || sources.Count == 0)
        {
            return json;
        }

        string videoCodec = session.Codec.Contains("av1", StringComparison.OrdinalIgnoreCase)
            ? "av1"
            : (session.Codec.Contains("hevc", StringComparison.OrdinalIgnoreCase) ? "hevc" : "h264");

        foreach (JsonNode? srcNode in sources)
        {
            if (srcNode is not JsonObject ms)
            {
                continue;
            }

            ms["SupportsDirectPlay"] = false;
            ms["SupportsDirectStream"] = false;
            ms["SupportsTranscoding"] = true;
            ms["TranscodingUrl"] = session.GetTranscodingUrl();
            ms["TranscodingSubProtocol"] = "hls";
            ms["TranscodingContainer"] = "mp4";
            ms["DirectStreamUrl"] = null;
            ms["Container"] = "hls";
            ms["RequiresOpening"] = false;
            ms["RequiresClosing"] = false;
            ms["IsInfiniteStream"] = false;

            if (session.AudioStreamIndex.HasValue)
            {
                ms["DefaultAudioStreamIndex"] = session.AudioStreamIndex.Value;
            }

            if (session.SubtitleStreamIndex.HasValue)
            {
                ms["DefaultSubtitleStreamIndex"] = session.SubtitleStreamIndex.Value;
            }

            if (ms["MediaStreams"] is JsonArray streams)
            {
                bool updatedVideo = false;
                string tokenQuery = string.IsNullOrEmpty(session.StreamToken)
                    ? string.Empty
                    : $"?st={Uri.EscapeDataString(session.StreamToken)}";

                foreach (JsonNode? stNode in streams)
                {
                    if (stNode is not JsonObject stream)
                    {
                        continue;
                    }

                    string? streamType = stream["Type"]?.GetValue<string>();
                    if (!updatedVideo && string.Equals(streamType, "Video", StringComparison.OrdinalIgnoreCase))
                    {
                        stream["Width"] = session.OutputWidth;
                        stream["Height"] = session.OutputHeight;
                        stream["Codec"] = videoCodec;
                        updatedVideo = true;
                        continue;
                    }

                    if (!string.Equals(streamType, "Subtitle", StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    int? subIdx = stream["Index"]?.GetValue<int>();
                    if (!subIdx.HasValue)
                    {
                        continue;
                    }

                    if (session.BurnedSubtitleStreamIndex == subIdx.Value)
                    {
                        stream["DeliveryMethod"] = "Encode";
                        stream["IsExternal"] = false;
                        stream["DeliveryUrl"] = null;
                        continue;
                    }

                    string? subCodec = stream["Codec"]?.GetValue<string>();
                    bool isTextStream = stream["IsTextSubtitleStream"]?.GetValue<bool>() ?? false;
                    string? deliveryExt = RealtimeSessionManager.ResolveSubtitleDeliveryFormat(subCodec)
                        ?? (isTextStream ? "vtt" : null);

                    if (deliveryExt is not null)
                    {
                        stream["DeliveryMethod"] = "External";
                        stream["IsExternal"] = true;
                        stream["IsExternalUrl"] = false;
                        stream["SupportsExternalStream"] = true;
                        stream["DeliveryUrl"] = $"/AIUpscale/Stream/{session.SessionId}/Subtitles/{subIdx.Value}.{deliveryExt}{tokenQuery}";
                    }
                }
            }
        }

        return root.ToJsonString();
    }

    /// <inheritdoc />
    public async Task InvokeAsync(HttpContext context)
    {
        if (HttpMethods.IsGet(context.Request.Method) && IsIndexHtmlPath(context.Request.Path))
        {
            await HandleIndexHtmlAsync(context).ConfigureAwait(false);
            return;
        }

        if (_realtimeSessions is not null &&
            (HttpMethods.IsPost(context.Request.Method) || HttpMethods.IsGet(context.Request.Method)) &&
            TryExtractPlaybackInfoItemId(context.Request.Path, out Guid itemId))
        {
            await HandlePlaybackInfoOverrideAsync(context, itemId).ConfigureAwait(false);
            return;
        }

        await _next(context).ConfigureAwait(false);
    }

    private async Task HandleIndexHtmlAsync(HttpContext context)
    {
        // Request uncompressed fresh HTML for this tiny (~2 KB) entry document so injection is reliable.
        context.Request.Headers.Remove("Accept-Encoding");
        context.Request.Headers.Remove("If-None-Match");
        context.Request.Headers.Remove("If-Modified-Since");

        Stream originalBody = context.Response.Body;
        using var buffer = new MemoryStream();
        context.Response.Body = buffer;

        try
        {
            await _next(context).ConfigureAwait(false);

            buffer.Position = 0;
            bool isHtml = context.Response.StatusCode == StatusCodes.Status200OK
                && (context.Response.ContentType?.Contains("text/html", StringComparison.OrdinalIgnoreCase) == true);

            if (!isHtml)
            {
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
                return;
            }

            string html = await new StreamReader(buffer, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, leaveOpen: true)
                .ReadToEndAsync(context.RequestAborted)
                .ConfigureAwait(false);

            string injected = IndexHtmlTransformer.InjectScriptTag(html);
            byte[] outBytes = Encoding.UTF8.GetBytes(injected);

            context.Response.Headers.Remove("Content-Encoding");
            context.Response.Headers.Remove("ETag");
            context.Response.Headers.CacheControl = "no-cache";
            context.Response.ContentLength = outBytes.Length;

            await originalBody.WriteAsync(outBytes, context.RequestAborted).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "WebClientInjectionMiddleware failed to transform {Path}; falling back.", context.Request.Path);
            if (!context.Response.HasStarted && buffer.Length > 0)
            {
                buffer.Position = 0;
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
            }
            else
            {
                throw;
            }
        }
        finally
        {
            context.Response.Body = originalBody;
        }
    }

    private async Task HandlePlaybackInfoOverrideAsync(HttpContext context, Guid itemId)
    {
        context.Request.Headers.Remove("Accept-Encoding");

        (bool hasReqAudio, int? reqAudioIndex, bool hasReqSub, int? reqSubIndex, long? reqStartTimeTicks) =
            await TryReadPlaybackInfoTrackSelectionAsync(context).ConfigureAwait(false);

        Stream originalBody = context.Response.Body;
        using var buffer = new MemoryStream();
        context.Response.Body = buffer;

        try
        {
            // Execute downstream pipeline first so Jellyfin authenticates & authorizes the caller.
            await _next(context).ConfigureAwait(false);

            buffer.Position = 0;
            bool isJson = context.Response.StatusCode == StatusCodes.Status200OK
                && (context.Response.ContentType?.Contains("application/json", StringComparison.OrdinalIgnoreCase) == true);

            if (!isJson || _realtimeSessions is null)
            {
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
                return;
            }

            Guid? callerUserId = ResolveAuthenticatedUserId(context);
            RealtimeSessionRecord? activeSession = callerUserId.HasValue
                ? _realtimeSessions.GetActiveSessionForItem(itemId, callerUserId.Value)
                : null;

            if (activeSession is null || activeSession.UsesInPlacePlayer)
            {
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
                return;
            }

            if (hasReqAudio || hasReqSub)
            {
                activeSession = await ReconcileTrackSelectionForSessionAsync(
                    activeSession,
                    hasReqAudio ? reqAudioIndex : activeSession.AudioStreamIndex,
                    hasReqSub ? reqSubIndex : activeSession.SubtitleStreamIndex,
                    reqStartTimeTicks,
                    context.RequestAborted).ConfigureAwait(false);
            }

            string rawJson = await new StreamReader(buffer, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, leaveOpen: true)
                .ReadToEndAsync(context.RequestAborted)
                .ConfigureAwait(false);

            string rewritten = RewritePlaybackInfoJson(rawJson, activeSession);
            byte[] outBytes = Encoding.UTF8.GetBytes(rewritten);

            activeSession.LastAccessUtc = DateTime.UtcNow;

            context.Response.Headers.Remove("Content-Encoding");
            context.Response.Headers.Remove("ETag");
            context.Response.Headers.CacheControl = "no-store";
            context.Response.ContentLength = outBytes.Length;

            _logger.LogInformation(
                "Routed PlaybackInfo for item {ItemId} to active real-time AI upscale session {SessionId} ({W}x{H}, model={Model}).",
                activeSession.ItemId,
                activeSession.SessionId,
                activeSession.OutputWidth,
                activeSession.OutputHeight,
                activeSession.ModelId);

            await originalBody.WriteAsync(outBytes, context.RequestAborted).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to rewrite PlaybackInfo response for item {ItemId}; returning original response.", itemId);
            if (!context.Response.HasStarted && buffer.Length > 0)
            {
                buffer.Position = 0;
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
            }
            else
            {
                throw;
            }
        }
        finally
        {
            context.Response.Body = originalBody;
        }
    }

    private async Task<RealtimeSessionRecord> ReconcileTrackSelectionForSessionAsync(
        RealtimeSessionRecord activeSession,
        int? targetAudioIndex,
        int? targetSubIndex,
        long? requestedStartTimeTicks,
        CancellationToken cancellationToken)
    {
        int? normalizedAudio = targetAudioIndex is >= 0 ? targetAudioIndex : null;
        int? normalizedSub = targetSubIndex is >= 0 ? targetSubIndex : null;

        bool audioChanged = normalizedAudio != activeSession.AudioStreamIndex;
        bool subChanged = normalizedSub != activeSession.SubtitleStreamIndex;
        if (!audioChanged && !subChanged)
        {
            return activeSession;
        }

        if (_libraryManager is null || _realtimeSessions is null)
        {
            activeSession.SubtitleStreamIndex = normalizedSub;
            return activeSession;
        }

        BaseItem? item = _libraryManager.GetItemById(activeSession.ItemId);
        if (item is null || string.IsNullOrWhiteSpace(item.Path))
        {
            activeSession.SubtitleStreamIndex = normalizedSub;
            return activeSession;
        }

        IReadOnlyList<MediaStream> itemStreams = item.GetMediaStreams();
        (int? audioOrdinal, int? burnSubOrdinal, int? burnedSubStreamIndex, _) =
            RealtimeSessionManager.ResolveStreamMappings(itemStreams, normalizedAudio, normalizedSub);

        bool burnSubChanged = burnedSubStreamIndex != activeSession.BurnedSubtitleStreamIndex;
        if (!audioChanged && !burnSubChanged)
        {
            // Pure text/ASS subtitle switch: update index without restarting the GPU worker!
            activeSession.SubtitleStreamIndex = normalizedSub;
            return activeSession;
        }

        try
        {
            MediaStream? videoStream = itemStreams.FirstOrDefault(s => s.Type == MediaStreamType.Video);
            var metrics = new SourceVideoMetrics
            {
                Width = videoStream?.Width ?? item.Width,
                Height = videoStream?.Height ?? item.Height,
                Fps = videoStream?.RealFrameRate ?? videoStream?.AverageFrameRate ?? 24.0,
                BitrateBps = videoStream?.BitRate ?? item.TotalBitrate ?? 0
            };

            long exactResumeTicks = activeSession.ResolveTrackSwitchPositionTicks(requestedStartTimeTicks);
            long clientOffsetTicks = requestedStartTimeTicks is > 0 ? requestedStartTimeTicks.Value : 0L;

            RealtimeSessionRecord updated = await _realtimeSessions.ReconfigureSessionTracksAsync(
                activeSession,
                ContentMetadataSnapshot.FromBaseItem(item),
                metrics,
                normalizedAudio,
                audioOrdinal,
                normalizedSub,
                burnSubOrdinal,
                burnedSubStreamIndex,
                overridePositionTicks: exactResumeTicks,
                clientStartTimeTicks: clientOffsetTicks,
                cancellationToken: cancellationToken).ConfigureAwait(false);

            _logger.LogInformation(
                "Gracefully switched real-time AI upscale session for item {ItemId} (audio={Audio}, subtitle={Sub}, burnedSub={BurnSub}, clientStart={ClientStartSec:0.1f}s) at {StartSec:0.1f}s -> session {SessionId}.",
                updated.ItemId,
                updated.AudioStreamIndex,
                updated.SubtitleStreamIndex,
                updated.BurnedSubtitleStreamIndex,
                updated.ClientStartTimeTicks / (double)TimeSpan.TicksPerSecond,
                updated.StartSeconds,
                updated.SessionId);
            return updated;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(
                ex,
                "Failed to reconfigure tracks on real-time session {SessionId}; keeping existing stream.",
                activeSession.SessionId);
            activeSession.SubtitleStreamIndex = normalizedSub;
            return activeSession;
        }
    }

    internal static async Task<(bool HasAudio, int? AudioStreamIndex, bool HasSubtitle, int? SubtitleStreamIndex, long? StartTimeTicks)>
        TryReadPlaybackInfoTrackSelectionAsync(HttpContext context)
    {
        bool hasAudio = false;
        int? audioIdx = null;
        bool hasSub = false;
        int? subIdx = null;
        long? startTimeTicks = null;

        if (TryParseQueryInt(context.Request.Query, "AudioStreamIndex", out int qAudio))
        {
            hasAudio = true;
            audioIdx = qAudio >= 0 ? qAudio : null;
        }

        if (TryParseQueryInt(context.Request.Query, "SubtitleStreamIndex", out int qSub))
        {
            hasSub = true;
            subIdx = qSub >= 0 ? qSub : null;
        }

        if (TryParseQueryLong(context.Request.Query, "StartTimeTicks", out long qStart) && qStart >= 0)
        {
            startTimeTicks = qStart;
        }

        if (HttpMethods.IsPost(context.Request.Method) &&
            context.Request.ContentType?.Contains("application/json", StringComparison.OrdinalIgnoreCase) == true &&
            context.Request.Body is not null)
        {
            try
            {
                context.Request.EnableBuffering();
                using var reader = new StreamReader(context.Request.Body, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, leaveOpen: true);
                string bodyText = await reader.ReadToEndAsync(context.RequestAborted).ConfigureAwait(false);
                context.Request.Body.Position = 0;

                if (!string.IsNullOrWhiteSpace(bodyText))
                {
                    using JsonDocument doc = JsonDocument.Parse(bodyText);
                    if (doc.RootElement.ValueKind == JsonValueKind.Object)
                    {
                        foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
                        {
                            if (!hasAudio &&
                                string.Equals(prop.Name, "AudioStreamIndex", StringComparison.OrdinalIgnoreCase) &&
                                prop.Value.ValueKind == JsonValueKind.Number &&
                                prop.Value.TryGetInt32(out int bodyAudio))
                            {
                                hasAudio = true;
                                audioIdx = bodyAudio >= 0 ? bodyAudio : null;
                            }
                            else if (!hasSub &&
                                string.Equals(prop.Name, "SubtitleStreamIndex", StringComparison.OrdinalIgnoreCase) &&
                                prop.Value.ValueKind == JsonValueKind.Number &&
                                prop.Value.TryGetInt32(out int bodySub))
                            {
                                hasSub = true;
                                subIdx = bodySub >= 0 ? bodySub : null;
                            }
                            else if (!startTimeTicks.HasValue &&
                                string.Equals(prop.Name, "StartTimeTicks", StringComparison.OrdinalIgnoreCase) &&
                                prop.Value.ValueKind == JsonValueKind.Number &&
                                prop.Value.TryGetInt64(out long bodyStart) &&
                                bodyStart >= 0)
                            {
                                startTimeTicks = bodyStart;
                            }
                        }
                    }
                }
            }
            catch
            {
                if (context.Request.Body.CanSeek)
                {
                    context.Request.Body.Position = 0;
                }
            }
        }

        return (hasAudio, audioIdx, hasSub, subIdx, startTimeTicks);
    }

    private static bool TryParseQueryInt(IQueryCollection query, string key, out int value)
    {
        value = 0;
        foreach (KeyValuePair<string, Microsoft.Extensions.Primitives.StringValues> kv in query)
        {
            if (string.Equals(kv.Key, key, StringComparison.OrdinalIgnoreCase) &&
                int.TryParse(kv.Value.FirstOrDefault(), out int parsed))
            {
                value = parsed;
                return true;
            }
        }

        return false;
    }

    private static bool TryParseQueryLong(IQueryCollection query, string key, out long value)
    {
        value = 0;
        foreach (KeyValuePair<string, Microsoft.Extensions.Primitives.StringValues> kv in query)
        {
            if (string.Equals(kv.Key, key, StringComparison.OrdinalIgnoreCase) &&
                long.TryParse(kv.Value.FirstOrDefault(), out long parsed))
            {
                value = parsed;
                return true;
            }
        }

        return false;
    }

    private static Guid? ResolveAuthenticatedUserId(HttpContext context)
    {
        if (context.User?.Identity?.IsAuthenticated != true)
        {
            return null;
        }

        string? claimId = context.User.FindFirstValue("Jellyfin-UserId")
            ?? context.User.FindFirstValue(ClaimTypes.NameIdentifier);
        if (Guid.TryParse(claimId, out Guid parsedClaim) && parsedClaim != Guid.Empty)
        {
            return parsedClaim;
        }

        return null;
    }
}
