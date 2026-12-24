using System.Text;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Injection;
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
}
