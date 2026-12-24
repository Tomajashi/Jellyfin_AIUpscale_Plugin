using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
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
}
