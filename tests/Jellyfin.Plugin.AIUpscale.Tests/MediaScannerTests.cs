using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.Worker;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class MediaScannerTests
{
    private static readonly List<WorkerModelStatus> SampleCatalog =
    [
        new WorkerModelStatus
        {
            Installed = true,
            EngineReady = true,
            Spec = new WorkerModelSpec
            {
                Id = "2x_animejanai_v2_span",
                Name = "2x AnimeJaNai V2 (SPAN)",
                ContentType = "animation",
                SpeedTier = "realtime",
                Scale = 2
            }
        },
        new WorkerModelStatus
        {
            Installed = true,
            EngineReady = false,
            Spec = new WorkerModelSpec
            {
                Id = "4x_nomos8k_span",
                Name = "4x Nomos8k SPAN",
                ContentType = "live_action",
                SpeedTier = "quality",
                Scale = 4
            }
        }
    ];

    [Theory]
    [InlineData(640, 480, 480, "480p")]
    [InlineData(720, 480, 480, "480p")]
    [InlineData(720, 576, 576, "576p")]
    [InlineData(1280, 720, 720, "720p")]
    [InlineData(1280, 536, 720, "720p")] // 2.39:1 cinemascope 720p
    [InlineData(1920, 1080, 1080, "1080p")]
    [InlineData(1920, 800, 1080, "1080p")] // 2.39:1 cinemascope 1080p
    [InlineData(3840, 1600, 2160, "2160p")] // 2.39:1 cinemascope 4K
    [InlineData(3840, 2160, 2160, "2160p")]
    public void ComputeEffectiveHeight_HandlesStandardAndUltrawideAspectRatios(
        int width,
        int height,
        int expectedEffective,
        string expectedBucket)
    {
        int effective = MediaScanner.ComputeEffectiveHeight(width, height);
        (string key, _, _) = MediaScanner.ClassifyResolutionBucket(effective);

        Assert.Equal(expectedEffective, effective);
        Assert.Equal(expectedBucket, key);
    }

    [Fact]
    public void ScanCandidates_BucketsResolutionsDetectsSiblingAiOutputsAndTracksActiveJobs()
    {
        var scanner = new MediaScanner(new ContentClassifier(), new ModelRecommender());
        var config = new PluginConfiguration { DefaultTargetHeight = 1080 };

        Guid animeId = Guid.NewGuid();
        Guid movie720Id = Guid.NewGuid();
        Guid movieUpscaledId = Guid.NewGuid();
        Guid movieAiOutputId = Guid.NewGuid();
        Guid movie4kId = Guid.NewGuid();

        var candidates = new List<MediaScanCandidate>
        {
            new()
            {
                ItemId = animeId,
                Name = "Pilot",
                ItemType = "Episode",
                SeriesName = "Neon Horizon",
                SeasonNumber = 1,
                EpisodeNumber = 1,
                LibraryName = "Anime",
                Path = "/media/Anime/Neon Horizon/S01E01.mkv",
                Width = 720,
                Height = 480,
                Codec = "h264",
                BitrateBps = 1_500_000,
                Metadata = new ContentMetadataSnapshot
                {
                    Genres = ["Anime", "Animation"],
                    LibraryName = "Anime"
                }
            },
            new()
            {
                ItemId = movie720Id,
                Name = "Classic Film",
                ItemType = "Movie",
                ProductionYear = 1999,
                LibraryName = "Movies",
                Path = "/media/Movies/Classic Film (1999)/Classic Film (1999).mkv",
                Width = 1280,
                Height = 720,
                Codec = "h264",
                BitrateBps = 3_200_000,
                Metadata = new ContentMetadataSnapshot
                {
                    Genres = ["Drama"],
                    LibraryName = "Movies"
                }
            },
            new()
            {
                ItemId = movieUpscaledId,
                Name = "Restored Film",
                ItemType = "Movie",
                ProductionYear = 2005,
                LibraryName = "Movies",
                Path = "/media/Movies/Restored Film/Restored Film.mkv",
                Width = 1280,
                Height = 720,
                Codec = "h264"
            },
            new()
            {
                ItemId = movieAiOutputId,
                Name = "Restored Film - AI 1080p",
                ItemType = "Movie",
                ProductionYear = 2005,
                LibraryName = "Movies",
                Path = "/media/Movies/Restored Film/Restored Film - AI 1080p.mkv",
                Width = 1920,
                Height = 1080,
                Codec = "hevc"
            },
            new()
            {
                ItemId = movie4kId,
                Name = "Modern Blockbuster",
                ItemType = "Movie",
                ProductionYear = 2024,
                LibraryName = "Movies",
                Path = "/media/Movies/Modern Blockbuster/Modern Blockbuster.mkv",
                Width = 3840,
                Height = 1600,
                Codec = "hevc"
            }
        };

        var jobs = new List<UpscaleJob>
        {
            new()
            {
                Id = "job-active-1",
                ItemId = movie720Id,
                ItemName = "Classic Film",
                State = UpscaleJobState.Processing,
                ProgressPercent = 42.5
            }
        };

        MediaScanResultDto result = scanner.ScanCandidates(
            candidates,
            new MediaScanQuery { SortBy = "resolution_asc" },
            jobs,
            SampleCatalog,
            [],
            config);

        // AI output file is excluded by default so users do not re-upscale an AI version.
        Assert.Equal(4, result.TotalScanned);
        Assert.Equal(1, result.EligibleCount); // only animeId (movie720Id is active, movieUpscaledId has sibling AI, movie4kId is 4K)
        Assert.Equal(1, result.AlreadyUpscaledCount);
        Assert.Equal(1, result.QueuedOrActiveCount);
        Assert.Equal(["Anime", "Movies"], result.Libraries);

        // Lowest resolution first -> 480p anime episode is first.
        ScannedMediaItemDto first = result.Items[0];
        Assert.Equal(animeId, first.ItemId);
        Assert.Equal("Neon Horizon S01E01 — Pilot", first.DisplayTitle);
        Assert.Equal("480p", first.ResolutionBucket);
        Assert.Equal("Animation", first.ContentClass);
        Assert.Equal("2x_animejanai_v2_span", first.RecommendedModelId);
        Assert.True(first.NeedsUpscale);

        // Sibling AI output marks source movie as already upscaled.
        ScannedMediaItemDto restored = Assert.Single(result.Items, i => i.ItemId == movieUpscaledId);
        Assert.True(restored.HasUpscaledVersion);
        Assert.False(restored.NeedsUpscale);

        // Active job state & progress are surfaced on the scanned item.
        ScannedMediaItemDto queued = Assert.Single(result.Items, i => i.ItemId == movie720Id);
        Assert.Equal("Processing", queued.ActiveJobState);
        Assert.Equal(42.5, queued.ActiveJobProgress);

        // Ultrawide 3840x1600 is classified as 4K (2160p) and does not need 1080p upscale.
        ScannedMediaItemDto uhd = Assert.Single(result.Items, i => i.ItemId == movie4kId);
        Assert.Equal("2160p", uhd.ResolutionBucket);
        Assert.False(uhd.NeedsUpscale);
    }

    [Fact]
    public void ScanCandidates_SupportsFilteringByMaxResolutionContentStatusAndSearch()
    {
        var scanner = new MediaScanner(new ContentClassifier(), new ModelRecommender());
        var config = new PluginConfiguration { DefaultTargetHeight = 1080 };

        var candidates = new List<MediaScanCandidate>
        {
            new()
            {
                ItemId = Guid.NewGuid(),
                Name = "Old Anime",
                ItemType = "Movie",
                LibraryName = "Anime",
                Path = "/media/Anime/Old Anime.mkv",
                Width = 640,
                Height = 480,
                Metadata = new ContentMetadataSnapshot { Genres = ["Anime"] }
            },
            new()
            {
                ItemId = Guid.NewGuid(),
                Name = "HD Documentary",
                ItemType = "Movie",
                LibraryName = "Movies",
                Path = "/media/Movies/HD Documentary.mkv",
                Width = 1280,
                Height = 720,
                Metadata = new ContentMetadataSnapshot { Genres = ["Documentary"] }
            },
            new()
            {
                ItemId = Guid.NewGuid(),
                Name = "Full HD Movie",
                ItemType = "Movie",
                LibraryName = "Movies",
                Path = "/media/Movies/Full HD Movie.mkv",
                Width = 1920,
                Height = 1080
            }
        };

        MediaScanResultDto filtered = scanner.ScanCandidates(
            candidates,
            new MediaScanQuery
            {
                MaxResolution = 720,
                ContentClass = "Animation",
                Status = "eligible",
                Search = "Old"
            },
            [],
            SampleCatalog,
            [],
            config);

        Assert.Equal(3, filtered.TotalScanned);
        Assert.Equal(1, filtered.TotalFiltered);
        Assert.Single(filtered.Items);
        Assert.Equal("Old Anime", filtered.Items[0].Name);
    }

    [Fact]
    public void ScanCandidates_HonorsPreferredModelScaleOverride()
    {
        var scanner = new MediaScanner(new ContentClassifier(), new ModelRecommender());
        var config = new PluginConfiguration
        {
            DefaultTargetHeight = 1080,
            AnimationModelId = "4x_animesharp"
        };

        var catalog = new List<WorkerModelStatus>
        {
            new()
            {
                Installed = true,
                Spec = new WorkerModelSpec
                {
                    Id = "2x_animejanai_v2_span",
                    Name = "2x ModernSpanimation V1",
                    Scale = 2,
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
                    Name = "4x AnimeSharp",
                    Scale = 4,
                    ContentType = "animation",
                    SpeedTier = "quality",
                    DegradationTags = ["clean", "compressed"]
                }
            }
        };

        var candidates = new List<MediaScanCandidate>
        {
            new()
            {
                ItemId = Guid.NewGuid(),
                Name = "Anime 720p",
                ItemType = "Episode",
                LibraryName = "Anime",
                Path = "/media/Anime/ep1.mkv",
                Width = 1280,
                Height = 720,
                Metadata = new ContentMetadataSnapshot { Genres = ["Anime"] }
            }
        };

        // Without scale override, respects saved AnimationModelId (4x_animesharp)
        MediaScanResultDto defaultRes = scanner.ScanCandidates(candidates, new MediaScanQuery(), [], catalog, [], config);
        Assert.Equal("4x_animesharp", Assert.Single(defaultRes.Items).RecommendedModelId);

        // With 2x scale multiplier selected in Scanner tab, overrides to 2x model
        MediaScanResultDto scale2xRes = scanner.ScanCandidates(
            candidates,
            new MediaScanQuery { PreferredModelScale = 2 },
            [],
            catalog,
            [],
            config);
        Assert.Equal("2x_animejanai_v2_span", Assert.Single(scale2xRes.Items).RecommendedModelId);
    }
}
