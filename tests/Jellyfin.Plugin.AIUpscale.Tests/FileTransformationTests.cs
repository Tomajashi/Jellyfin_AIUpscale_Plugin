using System.Reflection;
using System.Security.Claims;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Entities;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class FileTransformationTests
{
    private sealed class MockPatchRequestPayload
    {
        public string? Contents { get; set; }
    }

    [Fact]
    public void InjectScriptTag_InsertsBeforeClosingBodyTag()
    {
        const string html = "<html><body><div id=\"app\"></div></body></html>";

        string transformed = IndexHtmlTransformer.InjectScriptTag(html);

        Assert.Contains(IndexHtmlTransformer.ScriptSnippet, transformed);
        Assert.True(
            transformed.IndexOf(IndexHtmlTransformer.ScriptSnippet, StringComparison.Ordinal) <
            transformed.LastIndexOf("</body>", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void InjectScriptTag_IsIdempotent()
    {
        const string html = "<html><body><div id=\"app\"></div></body></html>";

        string once = IndexHtmlTransformer.InjectScriptTag(html);
        string twice = IndexHtmlTransformer.InjectScriptTag(once);

        Assert.Equal(once, twice);
    }

    [Fact]
    public void TransformIndexHtml_SupportsPocoPayload()
    {
        var payload = new MockPatchRequestPayload { Contents = "<html><body>hello</body></html>" };

        string transformed = IndexHtmlTransformer.TransformIndexHtml(payload);

        Assert.Contains(IndexHtmlTransformer.ScriptSnippet, transformed);
    }

    [Fact]
    public void TransformIndexHtml_SupportsDictionaryAndJsonElementPayloads()
    {
        var dict = new Dictionary<string, object> { ["contents"] = "<html><body>dict</body></html>" };
        Assert.Contains(IndexHtmlTransformer.ScriptSnippet, IndexHtmlTransformer.TransformIndexHtml(dict));

        using JsonDocument doc = JsonDocument.Parse("{\"contents\":\"<html><body>json</body></html>\"}");
        Assert.Contains(IndexHtmlTransformer.ScriptSnippet, IndexHtmlTransformer.TransformIndexHtml(doc.RootElement));
    }

    [Fact]
    public void InjectScriptTag_LeavesHtmlUnchangedWithoutClosingBody()
    {
        const string fragment = "<div>no body tag</div>";

        Assert.Equal(fragment, IndexHtmlTransformer.InjectScriptTag(fragment));
    }

    [Theory]
    [InlineData("/web/index.html", true)]
    [InlineData("/web/", true)]
    [InlineData("/jellyfin/web/index.html", true)]
    [InlineData("/index.html", true)]
    [InlineData("/web/main.bundle.js", false)]
    [InlineData("/AIUpscale/Status", false)]
    [InlineData("/videos/123/master.m3u8", false)]
    public void WebClientInjectionMiddleware_MatchesOnlyIndexHtmlPaths(string path, bool expected)
    {
        Assert.Equal(expected, WebClientInjectionMiddleware.IsIndexHtmlPath(new PathString(path)));
    }

    [Fact]
    public async Task WebClientInjectionMiddleware_InjectsIntoHtmlAndPassesNonHtmlThrough()
    {
        var middleware = new WebClientInjectionMiddleware(
            async ctx =>
            {
                if (ctx.Request.Path == "/web/index.html")
                {
                    ctx.Response.ContentType = "text/html; charset=utf-8";
                    await ctx.Response.WriteAsync("<html><body><div id=\"root\"></div></body></html>");
                }
                else
                {
                    ctx.Response.ContentType = "application/json";
                    await ctx.Response.WriteAsync("{\"ok\":true}");
                }
            },
            NullLogger<WebClientInjectionMiddleware>.Instance);

        var htmlCtx = new DefaultHttpContext();
        htmlCtx.Request.Method = HttpMethods.Get;
        htmlCtx.Request.Path = "/web/index.html";
        using var htmlBody = new MemoryStream();
        htmlCtx.Response.Body = htmlBody;

        await middleware.InvokeAsync(htmlCtx);
        string renderedHtml = Encoding.UTF8.GetString(htmlBody.ToArray());
        Assert.Contains(IndexHtmlTransformer.ScriptSnippet, renderedHtml);

        var jsonCtx = new DefaultHttpContext();
        jsonCtx.Request.Method = HttpMethods.Get;
        jsonCtx.Request.Path = "/AIUpscale/Status";
        using var jsonBody = new MemoryStream();
        jsonCtx.Response.Body = jsonBody;

        await middleware.InvokeAsync(jsonCtx);
        Assert.Equal("{\"ok\":true}", Encoding.UTF8.GetString(jsonBody.ToArray()));
    }

    [Theory]
    [InlineData("/Items/6a0c964ed1ae7a4db070982dba288d97/PlaybackInfo", true)]
    [InlineData("/jellyfin/Items/6a0c964e-d1ae-7a4d-b070-982dba288d97/PlaybackInfo", true)]
    [InlineData("/Items/not-a-guid/PlaybackInfo", false)]
    [InlineData("/Items/6a0c964ed1ae7a4db070982dba288d97/Images/Primary", false)]
    public void WebClientInjectionMiddleware_ExtractsPlaybackInfoItemId(string path, bool expected)
    {
        bool matched = WebClientInjectionMiddleware.TryExtractPlaybackInfoItemId(new PathString(path), out Guid id);
        Assert.Equal(expected, matched);
        if (expected)
        {
            Assert.Equal(Guid.Parse("6a0c964ed1ae7a4db070982dba288d97"), id);
        }
    }

    [Fact]
    public void RewritePlaybackInfoJson_RoutesToActiveRealtimeHlsStreamPreservingRealIdsAndSubtitles()
    {
        const string samplePlaybackInfo = """
            {
              "MediaSources": [
                {
                  "Id": "6a0c964ed1ae7a4db070982dba288d97",
                  "Protocol": "File",
                  "Container": "mkv",
                  "SupportsDirectPlay": true,
                  "SupportsDirectStream": true,
                  "SupportsTranscoding": true,
                  "TranscodingUrl": null,
                  "MediaStreams": [
                    { "Index": 0, "Type": "Video", "Codec": "av1", "Width": 720, "Height": 480 },
                    { "Index": 1, "Type": "Audio", "Codec": "opus", "Language": "jpn" },
                    { "Index": 2, "Type": "Subtitle", "Codec": "ass", "Language": "eng", "IsExternal": false, "DeliveryMethod": "Embed" },
                    { "Index": 3, "Type": "Subtitle", "Codec": "subrip", "Language": "ger", "IsExternal": false, "DeliveryMethod": "Embed" },
                    { "Index": 4, "Type": "Subtitle", "Codec": "pgssub", "Language": "jpn", "IsExternal": false, "DeliveryMethod": "Encode" }
                  ]
                }
              ],
              "PlaySessionId": "play-123"
            }
            """;

        var session = new RealtimeSessionRecord
        {
            SessionId = "rt-abc",
            ItemId = Guid.Parse("6a0c964ed1ae7a4db070982dba288d97"),
            ModelId = "2x_animejanai_v2_span",
            Codec = "h264_nvenc",
            OutputWidth = 1920,
            OutputHeight = 1080,
            SubtitleStreamIndex = 2,
            BurnedSubtitleStreamIndex = 4,
            StreamToken = "secretTok"
        };

        string rewritten = WebClientInjectionMiddleware.RewritePlaybackInfoJson(samplePlaybackInfo, session);
        JsonObject root = JsonNode.Parse(rewritten)!.AsObject();
        Assert.Equal("play-123", root["PlaySessionId"]!.GetValue<string>());

        JsonObject ms = root["MediaSources"]!.AsArray()[0]!.AsObject();
        // Real item/source GUID preserved (never replaced with non-GUID synthetic ID!)
        Assert.Equal("6a0c964ed1ae7a4db070982dba288d97", ms["Id"]!.GetValue<string>());
        Assert.False(ms["SupportsDirectPlay"]!.GetValue<bool>());
        Assert.False(ms["SupportsDirectStream"]!.GetValue<bool>());
        Assert.True(ms["SupportsTranscoding"]!.GetValue<bool>());
        Assert.Equal("/AIUpscale/Stream/rt-abc/index.m3u8?st=secretTok", ms["TranscodingUrl"]!.GetValue<string>());
        Assert.Equal("hls", ms["TranscodingSubProtocol"]!.GetValue<string>());
        Assert.Equal(2, ms["DefaultSubtitleStreamIndex"]!.GetValue<int>());

        JsonArray streams = ms["MediaStreams"]!.AsArray();
        Assert.Equal(5, streams.Count);
        Assert.Equal(1920, streams[0]!["Width"]!.GetValue<int>());
        Assert.Equal(1080, streams[0]!["Height"]!.GetValue<int>());
        Assert.Equal("h264", streams[0]!["Codec"]!.GetValue<string>());

        // ASS subtitle rewritten to External time-shifted .ass delivery URL
        Assert.Equal("External", streams[2]!["DeliveryMethod"]!.GetValue<string>());
        Assert.True(streams[2]!["IsExternal"]!.GetValue<bool>());
        Assert.Equal("/AIUpscale/Stream/rt-abc/Subtitles/2.ass?st=secretTok", streams[2]!["DeliveryUrl"]!.GetValue<string>());

        // SRT/SubRip subtitle rewritten to External time-shifted .vtt delivery URL
        Assert.Equal("External", streams[3]!["DeliveryMethod"]!.GetValue<string>());
        Assert.Equal("/AIUpscale/Stream/rt-abc/Subtitles/3.vtt?st=secretTok", streams[3]!["DeliveryUrl"]!.GetValue<string>());

        // Burned-in PGS bitmap subtitle marked Encode with no external URL
        Assert.Equal("Encode", streams[4]!["DeliveryMethod"]!.GetValue<string>());
        Assert.False(streams[4]!["IsExternal"]!.GetValue<bool>());
        Assert.Null(streams[4]!["DeliveryUrl"]);
    }

    private sealed class MinimalRealtimeWorker : IWorkerClient
    {
        private int _seq;
        public List<WorkerStartSessionRequest> Started { get; } = [];
        public List<string> Stopped { get; } = [];
        public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken ct = default) => Task.FromResult(new WorkerHealthResponse { Status = "ok" });
        public Task<bool> IsHealthyAsync(CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(bool probeEncoders = false, CancellationToken ct = default) => Task.FromResult(new WorkerGpuStatusResponse());
        public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerModelStatus>());
        public Task InstallModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task DeleteModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task BuildEngineAsync(string modelId, int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.CompletedTask;
        public Task<WorkerBenchmarkResult> BenchmarkModelAsync(string modelId, string inputProfile = "720p", int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.FromResult(new WorkerBenchmarkResult());
        public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerBenchmarkResult>());
        public Task<WorkerJobManifest> SubmitBatchJobAsync(WorkerCreateJobRequest request, CancellationToken ct = default) => Task.FromResult(new WorkerJobManifest());
        public Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerJobManifest>());
        public Task<WorkerJobManifest?> GetBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> PauseBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> ResumeBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<bool> CancelBatchJobAsync(string jobId, bool deleteCache = false, CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(string videoPath, int numSamples = 8, CancellationToken ct = default) => Task.FromResult(new WorkerVisualClassificationResult());
        public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(WorkerStartSessionRequest request, CancellationToken ct = default)
        {
            Started.Add(request);
            return Task.FromResult(new WorkerRealtimeSessionInfo
            {
                SessionId = $"rt-mw-{++_seq}",
                ModelId = request.ModelId,
                OutputWidth = request.TargetWidth ?? 1920,
                OutputHeight = request.TargetHeight,
                StartSeconds = request.StartSeconds,
                State = "streaming"
            });
        }
        public Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(string sessionId, double positionSeconds, CancellationToken ct = default) => Task.FromResult<WorkerRealtimeSessionInfo?>(null);
        public Task<bool> StopRealtimeSessionAsync(string sessionId, CancellationToken ct = default)
        {
            Stopped.Add(sessionId);
            return Task.FromResult(true);
        }
        public Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(string sessionId, string filename, CancellationToken ct = default) => Task.FromResult<WorkerStreamAsset?>(null);
    }

    private sealed class TrackTestMovie : Movie
    {
        public override List<MediaStream> GetMediaStreams() =>
        [
            new() { Index = 0, Type = MediaStreamType.Video, Width = 1280, Height = 720, AverageFrameRate = 24f },
            new() { Index = 1, Type = MediaStreamType.Audio, Codec = "aac", Language = "jpn" },
            new() { Index = 2, Type = MediaStreamType.Audio, Codec = "aac", Language = "eng" },
            new() { Index = 3, Type = MediaStreamType.Subtitle, Codec = "ass", Language = "eng" },
            new() { Index = 4, Type = MediaStreamType.Subtitle, Codec = "pgssub", Language = "jpn" }
        ];
    }

    private class MiddlewareProxyStub : DispatchProxy
    {
        private Func<MethodInfo, object?[]?, object?> _handler = (_, _) => null;

        public static T Create<T>(Func<MethodInfo, object?[]?, object?> handler) where T : class
        {
            object proxy = Create<T, MiddlewareProxyStub>();
            ((MiddlewareProxyStub)proxy)._handler = handler;
            return (T)proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            ArgumentNullException.ThrowIfNull(targetMethod);
            return _handler(targetMethod, args);
        }
    }

    [Fact]
    public async Task WebClientInjectionMiddleware_AuthenticatesDownstreamFirstAndIsolatesPlaybackInfoPerUser()
    {
        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 2 };
        var sessionMgr = new RealtimeSessionManager(
            new MinimalRealtimeWorker(),
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid itemId = Guid.NewGuid();
        Guid userA = Guid.NewGuid();
        Guid userB = Guid.NewGuid();

        RealtimeSessionRecord sessionA = await sessionMgr.StartSessionAsync(
            itemId,
            "/media/movie.mkv",
            userA,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest { ItemId = itemId, ModelId = "lanczos_2x" });

        const string originalPayload = """
            {"MediaSources":[{"Id":"abc","SupportsDirectPlay":true,"SupportsTranscoding":true,"TranscodingUrl":null,"MediaStreams":[]}]}
            """;

        // Downstream pipeline populates context.User (simulating ASP.NET Core auth middleware running AFTER startup filter).
        Guid? downstreamAuthUser = null;
        var middleware = new WebClientInjectionMiddleware(
            async ctx =>
            {
                if (downstreamAuthUser.HasValue)
                {
                    ctx.User = new ClaimsPrincipal(new ClaimsIdentity(
                        [new Claim("Jellyfin-UserId", downstreamAuthUser.Value.ToString("N"))],
                        "JellyfinAuth"));
                }

                ctx.Response.StatusCode = StatusCodes.Status200OK;
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteAsync(originalPayload);
            },
            NullLogger<WebClientInjectionMiddleware>.Instance,
            sessionMgr);

        // 1. User A authenticated by downstream middleware -> gets their own AI stream URL
        downstreamAuthUser = userA;
        var ctxA = new DefaultHttpContext();
        ctxA.Request.Method = HttpMethods.Post;
        ctxA.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        using var bodyA = new MemoryStream();
        ctxA.Response.Body = bodyA;
        await middleware.InvokeAsync(ctxA);
        string respA = Encoding.UTF8.GetString(bodyA.ToArray());
        Assert.Contains(sessionA.PlaylistUrl, respA, StringComparison.Ordinal);

        // 2. User B authenticated by downstream middleware (even forging ?userId=userA!) -> must NOT get User A's stream/token
        downstreamAuthUser = userB;
        var ctxB = new DefaultHttpContext();
        ctxB.Request.Method = HttpMethods.Post;
        ctxB.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxB.Request.QueryString = new QueryString($"?userId={userA:N}");
        using var bodyB = new MemoryStream();
        ctxB.Response.Body = bodyB;
        await middleware.InvokeAsync(ctxB);
        string respB = Encoding.UTF8.GetString(bodyB.ToArray());
        Assert.Equal(originalPayload, respB);
        Assert.DoesNotContain(sessionA.StreamToken, respB, StringComparison.Ordinal);

        // 3. Unauthenticated request forging ?userId=userA -> must NOT get User A's stream/token
        downstreamAuthUser = null;
        var ctxAnon = new DefaultHttpContext();
        ctxAnon.Request.Method = HttpMethods.Post;
        ctxAnon.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxAnon.Request.QueryString = new QueryString($"?userId={userA:N}");
        using var bodyAnon = new MemoryStream();
        ctxAnon.Response.Body = bodyAnon;
        await middleware.InvokeAsync(ctxAnon);
        string respAnon = Encoding.UTF8.GetString(bodyAnon.ToArray());
        Assert.Equal(originalPayload, respAnon);
        Assert.DoesNotContain(sessionA.StreamToken, respAnon, StringComparison.Ordinal);

        // 4. When session uses in-place MSE player, PlaybackInfo must NOT be rewritten
        sessionA.UsesInPlacePlayer = true;
        downstreamAuthUser = userA;
        var ctxInPlace = new DefaultHttpContext();
        ctxInPlace.Request.Method = HttpMethods.Post;
        ctxInPlace.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        using var bodyInPlace = new MemoryStream();
        ctxInPlace.Response.Body = bodyInPlace;
        await middleware.InvokeAsync(ctxInPlace);
        string respInPlace = Encoding.UTF8.GetString(bodyInPlace.ToArray());
        Assert.Equal(originalPayload, respInPlace);
    }

    [Fact]
    public async Task WebClientInjectionMiddleware_GracefullySwitchesAudioLanguageAndSubtitlesOnPlaybackInfo()
    {
        var worker = new MinimalRealtimeWorker();
        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 2 };
        var sessionMgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid itemId = Guid.NewGuid();
        Guid userId = Guid.NewGuid();
        var movie = new TrackTestMovie
        {
            Id = itemId,
            Name = "Dual Audio Anime",
            Path = "/media/anime/ep1.mkv",
            RunTimeTicks = TimeSpan.FromMinutes(24).Ticks
        };

        ILibraryManager libMgr = MiddlewareProxyStub.Create<ILibraryManager>((m, args) =>
            m.Name == nameof(ILibraryManager.GetItemById) && args?.Length == 1 && args[0] is Guid g && g == itemId
                ? movie
                : null);

        RealtimeSessionRecord initial = await sessionMgr.StartSessionAsync(
            itemId,
            movie.Path,
            userId,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                ModelId = "lanczos_2x",
                AudioStreamIndex = 1,
                AudioStreamOrdinal = 0,
                SubtitleStreamIndex = null,
                PositionTicks = TimeSpan.FromMinutes(5).Ticks,
                RunTimeTicks = movie.RunTimeTicks!.Value,
                UsesInPlacePlayer = false
            });
        initial.LastReportedAbsoluteTicks = TimeSpan.FromMinutes(8).Ticks;
        Assert.Single(worker.Started);

        const string playbackInfoJson = """
            {"MediaSources":[{"Id":"abc","SupportsDirectPlay":true,"SupportsTranscoding":true,"TranscodingUrl":null,"MediaStreams":[
              {"Index":0,"Type":"Video","Codec":"h264","Width":1280,"Height":720},
              {"Index":1,"Type":"Audio","Codec":"aac","Language":"jpn"},
              {"Index":2,"Type":"Audio","Codec":"aac","Language":"eng"},
              {"Index":3,"Type":"Subtitle","Codec":"ass","Language":"eng","IsTextSubtitleStream":true},
              {"Index":4,"Type":"Subtitle","Codec":"pgssub","Language":"jpn","IsTextSubtitleStream":false}
            ]}]}
            """;

        var middleware = new WebClientInjectionMiddleware(
            async ctx =>
            {
                ctx.User = new ClaimsPrincipal(new ClaimsIdentity(
                    [new Claim("Jellyfin-UserId", userId.ToString("N"))],
                    "JellyfinAuth"));
                ctx.Response.StatusCode = StatusCodes.Status200OK;
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteAsync(playbackInfoJson);
            },
            NullLogger<WebClientInjectionMiddleware>.Instance,
            sessionMgr,
            libMgr);

        // 1. Switching to text ASS subtitle (index 3) must NOT restart the GPU worker!
        var ctxTextSub = new DefaultHttpContext();
        ctxTextSub.Request.Method = HttpMethods.Post;
        ctxTextSub.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxTextSub.Request.QueryString = new QueryString("?AudioStreamIndex=1&SubtitleStreamIndex=3");
        using var respTextSubBody = new MemoryStream();
        ctxTextSub.Response.Body = respTextSubBody;
        await middleware.InvokeAsync(ctxTextSub);
        Assert.Single(worker.Started); // Still 1 session — no restart!
        JsonObject root1 = JsonNode.Parse(Encoding.UTF8.GetString(respTextSubBody.ToArray()))!.AsObject();
        JsonObject ms1 = root1["MediaSources"]!.AsArray()[0]!.AsObject();
        Assert.Equal(3, ms1["DefaultSubtitleStreamIndex"]!.GetValue<int>());
        Assert.Contains("rt-mw-1", ms1["TranscodingUrl"]!.GetValue<string>(), StringComparison.Ordinal);

        // 2. Switching audio language (1 -> 2) with StartTimeTicks=45s (relative to 5:00 start)
        //    reconfigures worker at exact 5:45 (345s), preserves ServerOnlyOffsetTicks=300s so
        //    subtitles are NOT double-shifted by 45s, and includes StartTimeTicks in TranscodingUrl!
        long clientSwitchTicks = TimeSpan.FromSeconds(45).Ticks;
        var ctxAudioSwitch = new DefaultHttpContext();
        ctxAudioSwitch.Request.Method = HttpMethods.Post;
        ctxAudioSwitch.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxAudioSwitch.Request.ContentType = "application/json";
        ctxAudioSwitch.Request.Body = new MemoryStream(
            Encoding.UTF8.GetBytes($"{{\"AudioStreamIndex\":2,\"SubtitleStreamIndex\":3,\"StartTimeTicks\":{clientSwitchTicks}}}"));
        using var respAudioBody = new MemoryStream();
        ctxAudioSwitch.Response.Body = respAudioBody;
        await middleware.InvokeAsync(ctxAudioSwitch);
        Assert.Equal(2, worker.Started.Count);
        Assert.Equal(1, worker.Started[1].AudioStreamIndex); // embedded ordinal 1 = English audio
        Assert.Equal(345.0, worker.Started[1].StartSeconds); // exact 5:00 + 0:45 (not stale LastReportedAbsoluteTicks)
        Assert.Contains("rt-mw-1", worker.Stopped);
        RealtimeSessionRecord? switchedRec = sessionMgr.GetActiveSessionForItem(itemId, userId);
        Assert.NotNull(switchedRec);
        Assert.Equal(clientSwitchTicks, switchedRec!.ClientStartTimeTicks);
        Assert.Equal(TimeSpan.FromMinutes(5).Ticks, switchedRec.ServerOnlyOffsetTicks);
        JsonObject root2 = JsonNode.Parse(Encoding.UTF8.GetString(respAudioBody.ToArray()))!.AsObject();
        JsonObject ms2 = root2["MediaSources"]!.AsArray()[0]!.AsObject();
        Assert.Equal(2, ms2["DefaultAudioStreamIndex"]!.GetValue<int>());
        string transcodeUrl2 = ms2["TranscodingUrl"]!.GetValue<string>();
        Assert.Contains("rt-mw-2", transcodeUrl2, StringComparison.Ordinal);
        Assert.Contains($"StartTimeTicks={clientSwitchTicks}", transcodeUrl2, StringComparison.Ordinal);

        // 3. Switching to PGS bitmap subtitle (index 4) reconfigures worker with BurnSubtitleIndex=1!
        var ctxPgsSwitch = new DefaultHttpContext();
        ctxPgsSwitch.Request.Method = HttpMethods.Post;
        ctxPgsSwitch.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxPgsSwitch.Request.QueryString = new QueryString("?AudioStreamIndex=2&SubtitleStreamIndex=4");
        using var respPgsBody = new MemoryStream();
        ctxPgsSwitch.Response.Body = respPgsBody;
        await middleware.InvokeAsync(ctxPgsSwitch);
        Assert.Equal(3, worker.Started.Count);
        Assert.Equal(1, worker.Started[2].BurnSubtitleIndex); // 0=ass(idx3), 1=pgssub(idx4)
    }

    [Fact]
    public async Task WebClientInjectionMiddleware_HandlesControlPlaneStopsAndPlaybackInfoCorrelation()
    {
        var worker = new MinimalRealtimeWorker();
        var config = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 4 };
        var sessionMgr = new RealtimeSessionManager(
            worker,
            new ContentClassifier(),
            new ModelRecommender(),
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);

        Guid itemId = Guid.NewGuid();
        Guid userId = Guid.NewGuid();
        var movie = new TrackTestMovie
        {
            Id = itemId,
            Name = "Control Plane Test",
            Path = "/media/movies/cp.mkv",
            RunTimeTicks = TimeSpan.FromMinutes(20).Ticks
        };

        ILibraryManager libMgr = MiddlewareProxyStub.Create<ILibraryManager>((m, args) =>
            m.Name == nameof(ILibraryManager.GetItemById) && args?.Length == 1 && args[0] is Guid g && g == itemId
                ? movie
                : null);

        const string pbJson = """
            {"PlaySessionId":"ps-from-pb","MediaSources":[{"Id":"ms1","SupportsDirectPlay":true,"SupportsTranscoding":true,"TranscodingUrl":null,"MediaStreams":[
              {"Index":0,"Type":"Video","Codec":"h264","Width":1280,"Height":720},
              {"Index":1,"Type":"Audio","Codec":"aac","Language":"jpn","IsDefault":true},
              {"Index":2,"Type":"Audio","Codec":"aac","Language":"eng","IsDefault":false}
            ]}]}
            """;

        var middleware = new WebClientInjectionMiddleware(
            async ctx =>
            {
                ctx.User = new ClaimsPrincipal(new ClaimsIdentity(
                    [new Claim("Jellyfin-UserId", userId.ToString("N"))],
                    "JellyfinAuth"));
                ctx.Response.StatusCode = StatusCodes.Status200OK;
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteAsync(pbJson);
            },
            NullLogger<WebClientInjectionMiddleware>.Instance,
            sessionMgr,
            libMgr);

        // 1. SessionSwitch with AudioStreamIndex=null and default audio ordinal 0 must NOT double-restart,
        //    and must capture PlaySessionId from PlaybackInfo response JSON.
        RealtimeSessionRecord recSwitch = await sessionMgr.StartSessionAsync(
            itemId,
            movie.Path,
            userId,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                ModelId = "lanczos_2x",
                DeviceId = "dev-jmp",
                AudioStreamIndex = 1,
                AudioStreamOrdinal = 0,
                RunTimeTicks = movie.RunTimeTicks!.Value,
                Mode = RealtimeSessionMode.SessionSwitch
            });
        Assert.Single(worker.Started);

        var ctxPb = new DefaultHttpContext();
        ctxPb.Request.Method = HttpMethods.Post;
        ctxPb.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxPb.Request.QueryString = new QueryString("?deviceId=dev-jmp");
        using var bodyPb = new MemoryStream();
        ctxPb.Response.Body = bodyPb;
        await middleware.InvokeAsync(ctxPb);
        Assert.Single(worker.Started); // No spurious restart!
        Assert.Equal("ps-from-pb", sessionMgr.GetSession(recSwitch.SessionId)?.BoundPlaySessionId);

        // 2. DELETE /Videos/ActiveEncodings stops the matching device/playSession immediately.
        var ctxDel = new DefaultHttpContext();
        ctxDel.User = new ClaimsPrincipal(new ClaimsIdentity(
            [new Claim("Jellyfin-UserId", userId.ToString("N"))],
            "JellyfinAuth"));
        ctxDel.Request.Method = HttpMethods.Delete;
        ctxDel.Request.Path = "/Videos/ActiveEncodings";
        ctxDel.Request.QueryString = new QueryString("?deviceId=dev-jmp&playSessionId=ps-from-pb");
        await middleware.InvokeAsync(ctxDel);
        Assert.Null(sessionMgr.GetSession(recSwitch.SessionId));

        // 3. WebOverlay same-item PlaybackInfo marks TrackSwitchPendingUntilUtc read-only without rewriting JSON.
        RealtimeSessionRecord recWeb = await sessionMgr.StartSessionAsync(
            itemId,
            movie.Path,
            userId,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = itemId,
                ModelId = "lanczos_2x",
                DeviceId = "dev-web",
                Mode = RealtimeSessionMode.WebOverlay,
                UsesInPlacePlayer = true
            });
        var ctxWebPb = new DefaultHttpContext();
        ctxWebPb.Request.Method = HttpMethods.Post;
        ctxWebPb.Request.Path = $"/Items/{itemId:N}/PlaybackInfo";
        ctxWebPb.Request.QueryString = new QueryString("?deviceId=dev-web");
        using var bodyWebPb = new MemoryStream();
        ctxWebPb.Response.Body = bodyWebPb;
        await middleware.InvokeAsync(ctxWebPb);
        Assert.Equal(pbJson, Encoding.UTF8.GetString(bodyWebPb.ToArray()));
        Assert.NotNull(sessionMgr.GetSession(recWeb.SessionId)?.TrackSwitchPendingUntilUtc);

        // 4. POST /Sessions/Playing/Stopped with explicit matching PlaySessionId stops session.
        recWeb.BoundPlaySessionId = "ps-web-stop";
        recWeb.TrackSwitchPendingUntilUtc = null;
        var ctxStopped = new DefaultHttpContext();
        ctxStopped.User = new ClaimsPrincipal(new ClaimsIdentity(
            [new Claim("Jellyfin-UserId", userId.ToString("N"))],
            "JellyfinAuth"));
        ctxStopped.Request.Method = HttpMethods.Post;
        ctxStopped.Request.Path = "/Sessions/Playing/Stopped";
        ctxStopped.Request.ContentType = "application/json";
        ctxStopped.Request.Body = new MemoryStream(
            Encoding.UTF8.GetBytes($"{{\"ItemId\":\"{itemId:N}\",\"PlaySessionId\":\"ps-web-stop\",\"DeviceId\":\"dev-web\"}}"));
        await middleware.InvokeAsync(ctxStopped);
        Assert.Null(sessionMgr.GetSession(recWeb.SessionId));
    }
}
