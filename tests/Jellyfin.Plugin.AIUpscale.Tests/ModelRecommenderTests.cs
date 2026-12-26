using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Worker;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class ModelRecommenderTests
{
    private readonly ModelRecommender _recommender = new();

    private static List<WorkerModelStatus> SampleCatalog() =>
    [
        new()
        {
            Installed = true,
            EngineReady = true,
            Spec = new WorkerModelSpec
            {
                Id = "2x_animejanai_v2_span",
                Name = "2x AnimeJaNai V2 (SPAN)",
                ContentType = "animation",
                SpeedTier = "realtime",
                DegradationTags = ["compressed", "clean"]
            }
        },
        new()
        {
            Installed = true,
            EngineReady = false,
            Spec = new WorkerModelSpec
            {
                Id = "4x_animesharp",
                Name = "4x AnimeSharp (ESRGAN)",
                ContentType = "animation",
                SpeedTier = "quality",
                DegradationTags = ["clean"]
            }
        },
        new()
        {
            Installed = true,
            EngineReady = true,
            Spec = new WorkerModelSpec
            {
                Id = "2x_liveaction_span",
                Name = "2x LiveAction SPAN",
                ContentType = "live_action",
                SpeedTier = "realtime",
                DegradationTags = ["clean"]
            }
        },
        new()
        {
            Installed = true,
            EngineReady = false,
            Spec = new WorkerModelSpec
            {
                Id = "4x_realesrgan_x4plus",
                Name = "Real-ESRGAN x4plus",
                ContentType = "live_action",
                SpeedTier = "quality",
                DegradationTags = ["compressed", "noisy"]
            }
        },
        new()
        {
            Installed = true,
            EngineReady = false,
            Spec = new WorkerModelSpec
            {
                Id = "4x_nomos8k_span",
                Name = "4x Nomos8k SPAN",
                ContentType = "live_action",
                SpeedTier = "quality",
                DegradationTags = ["clean"]
            }
        },
        new()
        {
            Installed = true,
            Spec = new WorkerModelSpec
            {
                Id = "lanczos_2x",
                Name = "Lanczos 2x",
                ContentType = "general",
                SpeedTier = "realtime",
                Builtin = true
            }
        }
    ];

    [Fact]
    public void Recommend_RealtimeAnimationPicksBenchmarkedRealtimeAnimeModel()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.Animation,
            Score = 80,
            Reasons = ["genre Animation (+40)", "AniDB provider ID (+40)"]
        };
        List<WorkerBenchmarkResult> benchmarks =
        [
            new() { ModelId = "2x_animejanai_v2_span", InputLabel = "720p", Fps = 74.0 },
            new() { ModelId = "4x_animesharp", InputLabel = "720p", Fps = 8.5 }
        ];

        ModelRecommendationResult rec = _recommender.Recommend(
            cls,
            new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0, BitrateBps = 2_500_000 },
            UpscaleMode.Realtime,
            SampleCatalog(),
            benchmarks,
            new PluginConfiguration());

        Assert.Equal("2x_animejanai_v2_span", rec.RecommendedModelId);
        Assert.True(rec.IsRealtimeCapable);
        Assert.Equal(74.0, rec.MeasuredFps);
        Assert.Contains("Animation detected", rec.Explanation);
        Assert.Contains("74.0 fps", rec.Explanation);
    }

    [Fact]
    public void Recommend_PreUpscaleCompressedLiveActionPrefersCompressionRestorationModel()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.LiveAction,
            Score = -30,
            Reasons = ["live-action genre Documentary (-30)"]
        };

        // Low bitrate 720p rip (BPP ~ 0.036 < 0.08 -> compressed)
        var compressedSource = new SourceVideoMetrics
        {
            Width = 1280,
            Height = 720,
            Fps = 24.0,
            BitrateBps = 800_000
        };

        ModelRecommendationResult rec = _recommender.Recommend(
            cls,
            compressedSource,
            UpscaleMode.PreUpscale,
            SampleCatalog(),
            [],
            new PluginConfiguration());

        Assert.Equal("compressed", rec.SourceQualityTier);
        Assert.Equal("4x_realesrgan_x4plus", rec.RecommendedModelId);
    }

    [Fact]
    public void Recommend_RealtimeFiltersOutSlowBenchmarkedModels()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.Animation,
            Score = 50,
            Reasons = ["genre Anime (+50)"]
        };
        // Simulate an older GPU where SPAN is only 15 fps (< 24 * 1.15 = 27.6 fps)
        List<WorkerBenchmarkResult> benchmarks =
        [
            new() { ModelId = "2x_animejanai_v2_span", InputLabel = "720p", Fps = 15.0 },
            new() { ModelId = "2x_liveaction_span", InputLabel = "720p", Fps = 14.0 },
            new() { ModelId = "lanczos_2x", InputLabel = "720p", Fps = 180.0 }
        ];

        ModelRecommendationResult rec = _recommender.Recommend(
            cls,
            new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0 },
            UpscaleMode.Realtime,
            SampleCatalog(),
            benchmarks,
            new PluginConfiguration());

        Assert.Equal("lanczos_2x", rec.RecommendedModelId);
        Assert.True(rec.IsRealtimeCapable);
    }

    [Fact]
    public void Recommend_RespectsAdminModelOverride()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.Animation,
            Score = 50,
            Reasons = ["genre Anime (+50)"]
        };
        var config = new PluginConfiguration { AnimationModelId = "4x_animesharp" };

        ModelRecommendationResult rec = _recommender.Recommend(
            cls,
            new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0 },
            UpscaleMode.PreUpscale,
            SampleCatalog(),
            [],
            config);

        Assert.Equal("4x_animesharp", rec.RecommendedModelId);
        Assert.Contains("configured admin default", rec.Explanation);
    }

    [Fact]
    public void Recommend_RealtimeHdPrefersNative2xOver4xModelWhenUnbenchmarked()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.Animation,
            Score = 60,
            Reasons = ["genre Anime (+60)"]
        };

        List<WorkerModelStatus> catalog =
        [
            new()
            {
                Installed = true,
                EngineReady = true,
                Spec = new WorkerModelSpec
                {
                    Id = "2x_realesr_animevideo_v3",
                    Name = "RealESR-AnimeVideo v3 (4x Compact)",
                    Scale = 4,
                    ContentType = "animation",
                    SpeedTier = "realtime",
                    DegradationTags = ["compressed", "noisy"]
                }
            },
            new()
            {
                Installed = true,
                EngineReady = true,
                Spec = new WorkerModelSpec
                {
                    Id = "2x_animejanai_v2_span",
                    Name = "2x ModernSpanimation V1 (SPAN)",
                    Scale = 2,
                    ContentType = "animation",
                    SpeedTier = "realtime",
                    DegradationTags = ["compressed", "clean"]
                }
            }
        ];

        ModelRecommendationResult rec = _recommender.Recommend(
            cls,
            new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0, BitrateBps = 1_000_000 },
            UpscaleMode.Realtime,
            catalog,
            [],
            new PluginConfiguration());

        Assert.Equal("2x_animejanai_v2_span", rec.RecommendedModelId);
    }

    [Fact]
    public void Recommend_Realtime1080pPrefers2xCompactOver2xSpanWhenUnbenchmarked()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.Animation,
            Score = 60,
            Reasons = ["genre Anime (+60)"]
        };

        List<WorkerModelStatus> catalog =
        [
            new()
            {
                Installed = true,
                EngineReady = true,
                Spec = new WorkerModelSpec
                {
                    Id = "2x_animejanai_v2_span",
                    Name = "2x ModernSpanimation V1 (SPAN)",
                    Architecture = "SPAN",
                    Scale = 2,
                    ContentType = "animation",
                    SpeedTier = "realtime",
                    DegradationTags = ["compressed", "clean"]
                }
            },
            new()
            {
                Installed = true,
                EngineReady = true,
                Spec = new WorkerModelSpec
                {
                    Id = "2x_digitalfilm_superultracompact",
                    Name = "2x DigitalFilm SuperUltraCompact (Ultra-Fast Anime)",
                    Architecture = "SRVGGNetCompact",
                    Scale = 2,
                    ContentType = "animation",
                    SpeedTier = "realtime",
                    DegradationTags = ["compressed", "noisy", "clean"]
                }
            }
        ];

        ModelRecommendationResult rec = _recommender.Recommend(
            cls,
            new SourceVideoMetrics { Width = 1920, Height = 1080, Fps = 24.0, BitrateBps = 6_000_000 },
            UpscaleMode.Realtime,
            catalog,
            [],
            new PluginConfiguration());

        Assert.Equal("2x_digitalfilm_superultracompact", rec.RecommendedModelId);
    }

    [Fact]
    public void Recommend_RespectsPreferredModelScaleMultiplier()
    {
        var cls = new ContentClassificationResult
        {
            ContentClass = ContentClass.Animation,
            Score = 70,
            Reasons = ["genre Anime (+70)"]
        };

        List<WorkerModelStatus> catalog =
        [
            new()
            {
                Installed = true,
                Spec = new WorkerModelSpec
                {
                    Id = "2x_hfa2k_span",
                    Name = "2x HFA2k SPAN (Anime)",
                    Architecture = "SPAN",
                    Scale = 2,
                    ContentType = "animation",
                    SpeedTier = "realtime",
                    DegradationTags = ["compressed", "clean"]
                }
            },
            new()
            {
                Installed = true,
                Spec = new WorkerModelSpec
                {
                    Id = "3x_realcugan_conservative",
                    Name = "Real-CUGAN 3x Conservative (Anime)",
                    Architecture = "RealCUGAN",
                    Scale = 3,
                    ContentType = "animation",
                    SpeedTier = "realtime",
                    DegradationTags = ["clean", "compressed"]
                }
            },
            new()
            {
                Installed = true,
                Spec = new WorkerModelSpec
                {
                    Id = "4x_animesharp",
                    Name = "4x AnimeSharp (ESRGAN)",
                    Architecture = "ESRGAN",
                    Scale = 4,
                    ContentType = "animation",
                    SpeedTier = "quality",
                    DegradationTags = ["clean", "compressed"]
                }
            }
        ];

        var source = new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 24.0, BitrateBps = 2_000_000 };

        // Default (0 = Auto) picks quality-tier 4x_animesharp for PreUpscale
        ModelRecommendationResult autoRec = _recommender.Recommend(
            cls, source, UpscaleMode.PreUpscale, catalog, [], new PluginConfiguration { PreferredModelScale = 0 });
        Assert.Equal("4x_animesharp", autoRec.RecommendedModelId);

        // PreferredModelScale = 2 steers Auto selection to the 2x model
        ModelRecommendationResult rec2x = _recommender.Recommend(
            cls, source, UpscaleMode.PreUpscale, catalog, [], new PluginConfiguration { PreferredModelScale = 2 });
        Assert.Equal("2x_hfa2k_span", rec2x.RecommendedModelId);
        Assert.Contains("2x preferred scale", rec2x.Explanation);

        // PreferredModelScale = 3 steers Auto selection to the 3x model
        ModelRecommendationResult rec3x = _recommender.Recommend(
            cls, source, UpscaleMode.PreUpscale, catalog, [], new PluginConfiguration { PreferredModelScale = 3 });
        Assert.Equal("3x_realcugan_conservative", rec3x.RecommendedModelId);
        Assert.Contains("3x preferred scale", rec3x.Explanation);
    }
}
