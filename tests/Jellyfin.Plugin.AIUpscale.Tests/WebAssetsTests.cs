using System.Text;
using System.Text.RegularExpressions;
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
        Assert.Contains("AIUpscale/Playback/Current", jsText);
        Assert.Contains("AIUpscale/Playback/Switch", jsText);
        Assert.Contains("AIUpscale/Playback/Restore", jsText);
        Assert.Contains("AIUpscale/Recommend/", jsText);
        Assert.Contains("AIUpscale/Jobs", jsText);
        Assert.Contains("aiupscale-osd-toggle", jsText);
        Assert.Contains("aiupscale-rt-popover", jsText);
        Assert.Contains("btnVideoOsdSettings", jsText);
        Assert.Contains("parseClockToSeconds", jsText);
        Assert.Contains("osdPositionText", jsText);
        Assert.Contains("MseHlsPlayer", jsText);
        Assert.Contains("timestampOffset", jsText);
        Assert.Contains("PreferInPlaceSwap", jsText);
        Assert.Contains("AIUpscale/Playback/CommitSwitch", jsText);
        Assert.DoesNotContain("AIUpscale/Playback/FallbackSwitch", jsText);
        Assert.Contains("detectInitMp4MimeCodec", jsText);
        Assert.Contains("aiu-rt-timeline", jsText);
        Assert.Contains("scheduleScanDom", jsText);
        Assert.Contains("isMediaPlaybackActive", jsText);
        Assert.Contains("isVideoRouteActive", jsText);
        Assert.Contains("beginPlaybackExit", jsText);
        Assert.Contains("sendBeacon", jsText);
        Assert.Contains("viewbeforehide", jsText);
        Assert.Contains("disableRemotePlayback", jsText);
        Assert.Contains("playbackEpoch", jsText);
        Assert.Contains("isNativeMpvClient", jsText);
        Assert.Contains("aiu-queue-hide-btn", jsText);
        Assert.Contains("aiupscale-queue-restore", jsText);
        Assert.Contains("aiupscale.queueHidden", jsText);
        Assert.Contains("attachOverlay", jsText);
        Assert.Contains("aiu-overlay-video", jsText);
        Assert.Contains("aiu-subtitle-mirror", jsText);
        Assert.Contains("getBrowserSupportedVideoCodecs", jsText);
        Assert.Contains("installPlaybackNetworkObserver", jsText);
        Assert.Contains("rebindOriginalVideo", jsText);
        Assert.Contains("AIUpscale/Realtime/Workers", jsText);
        Assert.Contains("aiu-rt-worker", jsText);
        Assert.Contains("PreferredWorker", jsText);
        Assert.Contains("aiupscale-player-stats-section", jsText);
        Assert.Contains("syncPlaybackInfoStatsOverlay", jsText);
        Assert.Contains("aiu-rt-fps-pill", jsText);
        Assert.Contains("AI Upscale FPS:", jsText);

        (byte[] Content, string ContentType)? css = WebAssetProvider.ReadEmbeddedAsset("aiupscale.css");
        Assert.NotNull(css);
        Assert.Contains("css", css!.Value.ContentType, StringComparison.OrdinalIgnoreCase);
        string cssText = Encoding.UTF8.GetString(css.Value.Content);
        Assert.Contains(".aiu-osd-btn", cssText);
        Assert.Contains(".aiu-rt-popover", cssText);
        Assert.Contains(".aiu-rt-grid-2", cssText);
        Assert.Contains("overflow-x: hidden;", cssText);
        Assert.Contains("box-sizing: border-box;", cssText);
        Assert.Contains("minmax(0, 1fr)", cssText);
        Assert.Contains(".aiu-pstats-section", cssText);
        Assert.Contains(".aiu-rt-timeline", cssText);
        Assert.Contains(".aiu-modal", cssText);
        Assert.Contains(".aiu-queue-restore-btn", cssText);
        Assert.Contains(".aiu-queue-icon-btn", cssText);
        Assert.Contains(".aiu-overlay-video", cssText);
        Assert.Contains(".aiu-subtitle-mirror", cssText);
        // Guard against Qt6 WebEngine / AMD GPU texture leaks over live libmpv playback
        Assert.DoesNotContain("backdrop-filter", cssText, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("@keyframes", cssText, StringComparison.OrdinalIgnoreCase);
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

        Assert.Contains("/AIUpscale/Web/aiupscale.css?v=", result);
        Assert.Contains("/AIUpscale/Web/aiupscale.js?v=", result);
        Assert.Equal(result, IndexHtmlTransformer.InjectScriptTag(result));
    }

    [Fact]
    public void ConfigPage_HasRatingsStyleTabsAndGreenWorkerReachableStatus()
    {
        var asm = typeof(Plugin).Assembly;
        string? htmlRes = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith(".Configuration.configPage.html", StringComparison.OrdinalIgnoreCase));
        string? jsRes = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith(".Configuration.configPage.js", StringComparison.OrdinalIgnoreCase));

        Assert.NotNull(htmlRes);
        Assert.NotNull(jsRes);

        using var htmlReader = new StreamReader(asm.GetManifestResourceStream(htmlRes!)!);
        using var jsReader = new StreamReader(asm.GetManifestResourceStream(jsRes!)!);
        string html = htmlReader.ReadToEnd();
        string js = jsReader.ReadToEnd();

        // Sub-category tabs and matching tab panels
        string[] expectedTabs = ["connection", "workers", "hardware", "models", "upscaling", "storage", "scanner", "queue"];
        foreach (string tab in expectedTabs)
        {
            Assert.Contains($"data-tab=\"{tab}\"", html);
            Assert.Contains($"data-panel=\"{tab}\"", html);
        }

        Assert.Contains("AIUpscale/Scanner", js);
        Assert.Contains("AIUpscale/Scanner/Enqueue", js);
        Assert.Contains("AIUpscale/Jobs/ReassignWorker", js);
        Assert.Contains("AIUpscale/Workers", js);
        Assert.Contains("AIUpscale/Cache", js);
        Assert.Contains("AIUpscale/Cache/Resume", js);
        Assert.DoesNotContain("applyCurrentOptions=true", js, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("id=\"WorkersDashboardGrid\"", html);
        Assert.Contains("id=\"QueueReassignBar\"", html);
        Assert.Contains("id=\"WorkerCacheSection\"", html);
        Assert.Contains("id=\"ScanWorkerCachesBtn\"", html);
        Assert.Contains("id=\"WorkerCacheTableBody\"", html);
        Assert.Contains("id=\"CacheFilterWorker\"", html);
        Assert.Contains("id=\"ScanTargetWorker\"", html);
        Assert.Contains("id=\"ScanModelScale\"", html);
        Assert.Contains("id=\"PreferredRealtimeWorkerUrl\"", html);
        Assert.Contains("PreferredRealtimeWorkerUrl", js);
        Assert.Contains("id=\"PrefetchNextBatchJobs\"", html);
        Assert.Contains("PrefetchNextBatchJobs", js);
        Assert.Contains("id=\"QueueSubTabActiveBtn\"", html);
        Assert.Contains("id=\"QueueSubTabCompletedBtn\"", html);
        Assert.Contains("id=\"QueueSubPanelActive\"", html);
        Assert.Contains("id=\"QueueSubPanelCompleted\"", html);
        Assert.Contains("id=\"CompletedJobsTableBody\"", html);
        Assert.Contains("id=\"ClearCompletedJobsBtn\"", html);
        Assert.Contains("id=\"CompletedSearchInput\"", html);
        Assert.Contains("id=\"CompletedFilterWorker\"", html);
        Assert.Contains("activateQueueSubTab(", js);
        Assert.Contains("renderCompletedJobsTable(", js);
        Assert.Contains("AIUpscale/Jobs/Completed", js);
        Assert.Contains("<th>FPS</th>", html);
        Assert.Contains("formatJobFpsBadge(", js);

        // Green status styling (#4caf50) for Worker reachable indicator & stat card
        Assert.Contains("aiu-status-ok", html);
        Assert.Contains("#4caf50", html);
        Assert.Contains("id=\"WorkerStatusBanner\"", html);
        Assert.Contains("id=\"WorkerHeaderPill\"", html);
        Assert.Contains("id=\"StatWorkerCard\"", html);
        Assert.Contains("aiu-status-ok", js);
        Assert.Contains("status.WorkerReachable", js);
        Assert.Contains("activateTab(", js);

        // Responsive scaling across screen sizes (unlocks Jellyfin's form max-width & uses container queries + fluid clamp sizing)
        Assert.Contains("#AIUpscaleConfigPage #AIUpscaleConfigForm", html);
        Assert.Contains("container-type: inline-size;", html);
        Assert.Contains("@container aiu-main", html);
        Assert.Contains("@container aiu-modal", html);
        Assert.Contains("clamp(", html);
        Assert.Contains(".aiu-card", html);

        // Every DOM ID queried by configPage.js must exist in configPage.html
        var htmlIds = new HashSet<string>(
            Regex.Matches(html, @"id=""([^""]+)""").Select(m => m.Groups[1].Value),
            StringComparer.Ordinal);
        foreach (Match match in Regex.Matches(js, @"querySelector\(['""]#([A-Za-z0-9_-]+)['""]\)"))
        {
            string id = match.Groups[1].Value;
            Assert.Contains(id, htmlIds);
        }

        // Every ARIA tab reference must match an existing element ID
        foreach (Match match in Regex.Matches(html, @"aria-(?:controls|labelledby)=""([^""]+)"""))
        {
            Assert.Contains(match.Groups[1].Value, htmlIds);
        }
    }
}
