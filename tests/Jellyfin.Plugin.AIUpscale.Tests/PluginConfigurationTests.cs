using Jellyfin.Plugin.AIUpscale.Configuration;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class PluginConfigurationTests
{
    [Fact]
    public void Defaults_UseDockerWorkerPortWithin1000To7999()
    {
        var config = new PluginConfiguration();

        Assert.InRange(PluginConfiguration.DefaultWorkerPort, 1000, 7999);
        Assert.True(Uri.TryCreate(config.WorkerUrl, UriKind.Absolute, out Uri? uri));
        Assert.Equal(PluginConfiguration.DefaultWorkerPort, uri!.Port);
        Assert.Equal("aiupscale-worker", uri.Host);
    }

    [Fact]
    public void Defaults_SetExpectedUpscalingAndCachingOptions()
    {
        var config = new PluginConfiguration();

        Assert.True(config.RealtimeEnabled);
        Assert.Equal(1, config.MaxRealtimeSessions);
        Assert.Equal(1080, config.DefaultTargetHeight);
        Assert.Equal(0, config.PreferredModelScale);
        Assert.Equal("hevc_nvenc", config.DefaultCodec);
        Assert.Equal(OutputMode.AlongsideAsVersion, config.OutputMode);
        Assert.Equal("{name} - AI {height}p", config.NamingTemplate);
        Assert.Equal(45, config.ChunkSeconds);
        Assert.Equal("auto", config.Precision);
        Assert.True(config.AllowCpuEncodeFallback);
        Assert.True(config.PreUpscaleAdminsOnly);
    }

    [Fact]
    public void PluginId_MatchesExpectedDeterministicGuid()
    {
        Assert.Equal(Guid.Parse("e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03"), Plugin.PluginId);
    }
}
