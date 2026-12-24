using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Injection;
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
}
