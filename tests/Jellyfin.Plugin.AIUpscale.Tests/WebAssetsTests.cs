using System.Text;
using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.Web;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class WebAssetsTests
{
    [Fact]
    public void ReadEmbeddedAsset_ServesJavascriptAndCssWithExpectedRoutes()
    {
        (byte[] Content, string ContentType)? js = WebAssetProvider.ReadEmbeddedAsset("aiupscale.js");
        Assert.NotNull(js);
        Assert.Contains("javascript", js!.Value.ContentType, StringComparison.OrdinalIgnoreCase);
        string jsText = Encoding.UTF8.GetString(js.Value.Content);
        Assert.Contains("AIUpscale/Sessions", jsText);
        Assert.Contains("AIUpscale/Recommend/", jsText);
        Assert.Contains("AIUpscale/Jobs", jsText);
        Assert.Contains("aiupscale-osd-toggle", jsText);

        (byte[] Content, string ContentType)? css = WebAssetProvider.ReadEmbeddedAsset("aiupscale.css");
        Assert.NotNull(css);
        Assert.Contains("css", css!.Value.ContentType, StringComparison.OrdinalIgnoreCase);
        string cssText = Encoding.UTF8.GetString(css.Value.Content);
        Assert.Contains(".aiu-osd-btn", cssText);
        Assert.Contains(".aiu-modal", cssText);
    }

    [Fact]
    public void ReadEmbeddedAsset_RejectsUnknownOrTraversalFilenames()
    {
        Assert.Null(WebAssetProvider.ReadEmbeddedAsset("../appsettings.json"));
        Assert.Null(WebAssetProvider.ReadEmbeddedAsset("nonexistent.js"));
    }

    [Fact]
    public void IndexHtmlTransformer_InjectsBothStylesheetAndScriptTag()
    {
        string result = IndexHtmlTransformer.InjectScriptTag("<html><body><div/></body></html>");

        Assert.Contains("/AIUpscale/Web/aiupscale.css", result);
        Assert.Contains("/AIUpscale/Web/aiupscale.js", result);
        Assert.Equal(result, IndexHtmlTransformer.InjectScriptTag(result));
    }
}
