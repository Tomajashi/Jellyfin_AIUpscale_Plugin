using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Worker;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class EndToEndContractTests
{
    [Fact]
    public void PluginAssembly_MatchesCurrentReleaseVersion()
    {
        Version? ver = typeof(Plugin).Assembly.GetName().Version;
        Assert.NotNull(ver);
        Assert.Equal(new Version(0, 1, 9, 0), ver);
    }

    [Fact]
    public void WorkerJobAndSessionContracts_SerializeExpectedSnakeCasePayload()
    {
        var jobReq = new WorkerCreateJobRequest
        {
            JobId = "job-e2e-1",
            SourcePath = "/media/anime/ep01.mkv",
            OutputPath = "/media/anime/ep01 - AI 1080p.mkv",
            Settings = new WorkerJobSettings
            {
                ModelId = "2x_animejanai_v2_span",
                TargetHeight = 1080,
                Codec = "hevc_nvenc",
                ChunkSeconds = 45
            }
        };

        string jobJson = JsonSerializer.Serialize(jobReq);
        Assert.Contains("\"job_id\":\"job-e2e-1\"", jobJson);
        Assert.Contains("\"source_path\":\"/media/anime/ep01.mkv\"", jobJson);
        Assert.Contains("\"target_height\":1080", jobJson);
        Assert.Contains("\"chunk_seconds\":45", jobJson);

        var sessionReq = new WorkerStartSessionRequest
        {
            SourcePath = "/media/movies/sample.mkv",
            ModelId = "2x_liveaction_span",
            TargetWidth = 1920,
            TargetHeight = 1080,
            StartSeconds = 12.5,
            Codec = "h264_nvenc"
        };

        string sessionJson = JsonSerializer.Serialize(sessionReq);
        Assert.Contains("\"start_seconds\":12.5", sessionJson);
        Assert.Contains("\"target_width\":1920", sessionJson);
        Assert.Contains("\"audio_policy\":\"copy\"", sessionJson);
    }

    [Fact]
    public void DefaultConfiguration_SupportsMultiGpuAndDockerPortRange()
    {
        var cfg = new PluginConfiguration();
        Assert.Equal(-1, cfg.RealtimeGpuIndex);
        Assert.Empty(cfg.GpuIndices);
        Assert.Equal(7865, PluginConfiguration.DefaultWorkerPort);
        Assert.InRange(PluginConfiguration.DefaultWorkerPort, 1000, 7999);
    }
}
