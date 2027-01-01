using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Model.Entities;

namespace Jellyfin.Plugin.AIUpscale.Detection;

/// <summary>
/// Upscaling execution mode affecting model speed vs. quality trade-offs.
/// </summary>
public enum UpscaleMode
{
    PreUpscale = 0,
    Realtime = 1
}

/// <summary>
/// Source stream quality inputs used to pick between clean and compression-restoration models.
/// </summary>
public sealed class SourceVideoMetrics
{
    public int Width { get; init; } = 1280;

    public int Height { get; init; } = 720;

    public double Fps { get; init; } = 24.0;

    public long BitrateBps { get; init; }

    /// <summary>
    /// Extracts video resolution, frame rate, and bitrate metrics from a Jellyfin <see cref="BaseItem"/>.
    /// </summary>
    public static SourceVideoMetrics FromBaseItem(BaseItem item, IReadOnlyList<MediaStream>? streams = null)
    {
        ArgumentNullException.ThrowIfNull(item);
        IReadOnlyList<MediaStream> resolvedStreams = streams ?? item.GetMediaStreams();
        MediaStream? videoStream = resolvedStreams.FirstOrDefault(s => s.Type == MediaStreamType.Video);
        return new SourceVideoMetrics
        {
            Width = videoStream?.Width ?? item.Width,
            Height = videoStream?.Height ?? item.Height,
            Fps = videoStream?.RealFrameRate ?? videoStream?.AverageFrameRate ?? 24.0,
            BitrateBps = videoStream?.BitRate ?? item.TotalBitrate ?? 0
        };
    }
}

/// <summary>
/// Complete explainable model recommendation returned to UI dialogs and real-time sessions.
/// </summary>
public sealed class ModelRecommendationResult
{
    public string RecommendedModelId { get; set; } = "lanczos_2x";

    public string RecommendedModelName { get; set; } = "Lanczos 2x (Built-in Fallback)";

    public ContentClass ContentClass { get; set; }

    public int ClassificationScore { get; set; }

    public List<string> ClassificationReasons { get; set; } = [];

    public bool UsedVisualCheck { get; set; }

    public string SourceQualityTier { get; set; } = "clean";

    public UpscaleMode Mode { get; set; }

    public bool IsRealtimeCapable { get; set; }

    public double? MeasuredFps { get; set; }

    public string Explanation { get; set; } = string.Empty;

    public List<string> AlternativeModelIds { get; set; } = [];
}

/// <summary>
/// Selects the optimal upscaling model given content class, source compression quality,
/// execution mode (real-time vs. pre-upscale), GPU benchmarks, and admin preferences.
/// </summary>
public sealed class ModelRecommender
{
    private const double RealtimeSafetyMargin = 1.15;
    private const double CompressedBppThreshold = 0.08;

    public ModelRecommendationResult Recommend(
        ContentClassificationResult classification,
        SourceVideoMetrics source,
        UpscaleMode mode,
        IReadOnlyList<WorkerModelStatus> catalog,
        IReadOnlyList<WorkerBenchmarkResult> benchmarks,
        PluginConfiguration config)
    {
        bool isCompressed = IsCompressedSource(source);
        string qualityTier = isCompressed ? "compressed" : "clean";
        string targetContentTag = classification.ContentClass == ContentClass.Animation
            ? "animation"
            : "live_action";

        // Respect explicit admin override when configured and present in catalog.
        string configuredOverride = classification.ContentClass == ContentClass.Animation
            ? config.AnimationModelId
            : config.LiveActionModelId;

        if (!string.IsNullOrWhiteSpace(configuredOverride) &&
            !string.Equals(configuredOverride, "auto", StringComparison.OrdinalIgnoreCase))
        {
            WorkerModelStatus? overrideModel = catalog.FirstOrDefault(m =>
                string.Equals(m.Spec.Id, configuredOverride, StringComparison.OrdinalIgnoreCase));
            if (overrideModel is not null)
            {
                return BuildResult(
                    overrideModel,
                    classification,
                    source,
                    mode,
                    qualityTier,
                    benchmarks,
                    [],
                    "configured admin default");
            }
        }

        // Rank catalog candidates deterministically.
        List<(WorkerModelStatus Model, int RankScore, double? MeasuredFps, bool MeetsRealtime)> scored = [];
        foreach (WorkerModelStatus item in catalog)
        {
            double? measuredFps = FindBestMeasuredFps(item.Spec.Id, source.Height, benchmarks);
            bool meetsRealtime = measuredFps.HasValue
                ? measuredFps.Value >= (Math.Max(source.Fps, 1.0) * RealtimeSafetyMargin)
                : string.Equals(item.Spec.SpeedTier, "realtime", StringComparison.OrdinalIgnoreCase);

            // In real-time mode, exclude models benchmarked too slow or strictly quality-tier heavy models.
            if (mode == UpscaleMode.Realtime && !meetsRealtime)
            {
                continue;
            }

            int rank = 0;

            // Content match is the primary criterion.
            if (string.Equals(item.Spec.ContentType, targetContentTag, StringComparison.OrdinalIgnoreCase))
            {
                rank += 100;
            }
            else if (string.Equals(item.Spec.ContentType, "general", StringComparison.OrdinalIgnoreCase))
            {
                rank += 10;
            }

            // Mode alignment (realtime tier vs. quality tier for pre-upscale).
            if (mode == UpscaleMode.Realtime)
            {
                if (string.Equals(item.Spec.SpeedTier, "realtime", StringComparison.OrdinalIgnoreCase))
                {
                    rank += 40;
                }

                if (item.EngineReady)
                {
                    rank += 25;
                }

                if (measuredFps.HasValue)
                {
                    rank += 15;
                }

                // For real-time HD+ playback (720p/1080p), prefer native 2x models over 4x models
                // since 4x models compute 4x as many output pixels only to downscale them back down.
                if (!item.Spec.Builtin && source.Height >= 720)
                {
                    if (item.Spec.Scale <= 2)
                    {
                        rank += 15;
                        // At 1080p+ when unbenchmarked, favor lightweight 2x Compact architectures
                        // over heavier 2x SPAN networks to avoid real-time buffering.
                        if (source.Height >= 1080 &&
                            !measuredFps.HasValue &&
                            string.Equals(item.Spec.Architecture, "SRVGGNetCompact", StringComparison.OrdinalIgnoreCase))
                        {
                            rank += 5;
                        }
                    }
                    else if (item.Spec.Scale >= 4)
                    {
                        rank -= 10;
                    }
                }
            }
            else
            {
                if (string.Equals(item.Spec.SpeedTier, "quality", StringComparison.OrdinalIgnoreCase))
                {
                    rank += 35;
                }
                else
                {
                    rank += 15;
                }
            }

            // Source compression / noise suitability.
            if (isCompressed && item.Spec.DegradationTags.Any(t =>
                string.Equals(t, "compressed", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(t, "noisy", StringComparison.OrdinalIgnoreCase)))
            {
                rank += 20;
            }
            else if (!isCompressed && item.Spec.DegradationTags.Any(t =>
                string.Equals(t, "clean", StringComparison.OrdinalIgnoreCase)))
            {
                rank += 10;
            }

            // Prefer installed AI models over uninstalled, and real AI models over Lanczos fallback.
            if (!item.Spec.Builtin)
            {
                rank += 30;
                if (config.PreferredModelScale is 2 or 3 or 4)
                {
                    if (item.Spec.Scale == config.PreferredModelScale)
                    {
                        rank += 50;
                    }
                    else
                    {
                        rank -= 15;
                    }
                }
            }

            if (item.Installed)
            {
                rank += 12;
            }

            scored.Add((item, rank, measuredFps, meetsRealtime));
        }

        List<(WorkerModelStatus Model, int RankScore, double? MeasuredFps, bool MeetsRealtime)> ordered = scored
            .OrderByDescending(x => x.RankScore)
            .ThenByDescending(x => x.MeasuredFps ?? 0.0)
            .ToList();

        if (ordered.Count == 0)
        {
            var fallback = new WorkerModelStatus
            {
                Installed = true,
                Spec = new WorkerModelSpec
                {
                    Id = "lanczos_2x",
                    Name = "Lanczos 2x (Built-in Fallback)",
                    ContentType = "general",
                    SpeedTier = "realtime",
                    Builtin = true
                }
            };
            return BuildResult(fallback, classification, source, mode, qualityTier, benchmarks, [], null);
        }

        WorkerModelStatus winner = ordered[0].Model;
        List<string> alternatives = ordered.Skip(1).Take(3).Select(x => x.Model.Spec.Id).ToList();
        string? scaleNote = config.PreferredModelScale is 2 or 3 or 4 && winner.Spec.Scale == config.PreferredModelScale
            ? $"{config.PreferredModelScale}x preferred scale"
            : null;
        return BuildResult(winner, classification, source, mode, qualityTier, benchmarks, alternatives, scaleNote);
    }

    public static bool IsCompressedSource(SourceVideoMetrics source)
    {
        if (source.BitrateBps <= 0 || source.Width <= 0 || source.Height <= 0 || source.Fps <= 0)
        {
            return false;
        }

        double bpp = source.BitrateBps / (source.Width * (double)source.Height * source.Fps);
        return bpp < CompressedBppThreshold;
    }

    private static double? FindBestMeasuredFps(
        string modelId,
        int sourceHeight,
        IReadOnlyList<WorkerBenchmarkResult> benchmarks)
    {
        List<WorkerBenchmarkResult> matching = benchmarks
            .Where(b => string.Equals(b.ModelId, modelId, StringComparison.OrdinalIgnoreCase) && b.Fps > 0)
            .ToList();

        if (matching.Count == 0)
        {
            return null;
        }

        string preferredLabel = sourceHeight <= 576 ? "480p" : (sourceHeight <= 768 ? "720p" : "1080p");
        WorkerBenchmarkResult? exact = matching.FirstOrDefault(b =>
            string.Equals(b.InputLabel, preferredLabel, StringComparison.OrdinalIgnoreCase));
        return exact?.Fps ?? matching.Max(b => b.Fps);
    }

    private static ModelRecommendationResult BuildResult(
        WorkerModelStatus chosen,
        ContentClassificationResult classification,
        SourceVideoMetrics source,
        UpscaleMode mode,
        string qualityTier,
        IReadOnlyList<WorkerBenchmarkResult> benchmarks,
        List<string> alternatives,
        string? overrideNote)
    {
        double? fps = FindBestMeasuredFps(chosen.Spec.Id, source.Height, benchmarks);
        bool rtCapable = fps.HasValue
            ? fps.Value >= (Math.Max(source.Fps, 1.0) * RealtimeSafetyMargin)
            : string.Equals(chosen.Spec.SpeedTier, "realtime", StringComparison.OrdinalIgnoreCase);

        string classLabel = classification.ContentClass switch
        {
            ContentClass.Animation => "Animation detected",
            ContentClass.LiveAction => "Live action detected",
            _ => "Content type uncertain (defaulting to live-action)"
        };

        string reasonSummary = string.Join(", ", classification.Reasons);
        string perfNote = fps.HasValue
            ? (rtCapable ? $"real-time capable: {fps.Value:0.0} fps" : $"measured {fps.Value:0.0} fps, pre-upscale only")
            : (mode == UpscaleMode.Realtime ? "real-time tier" : $"{qualityTier} source, quality tier");

        if (!string.IsNullOrWhiteSpace(overrideNote))
        {
            perfNote = $"{overrideNote}; {perfNote}";
        }

        string explanation = $"{classLabel} ({reasonSummary}) → {chosen.Spec.Name} ({perfNote})";

        return new ModelRecommendationResult
        {
            RecommendedModelId = chosen.Spec.Id,
            RecommendedModelName = chosen.Spec.Name,
            ContentClass = classification.ContentClass,
            ClassificationScore = classification.Score,
            ClassificationReasons = [.. classification.Reasons],
            UsedVisualCheck = classification.UsedVisualCheck,
            SourceQualityTier = qualityTier,
            Mode = mode,
            IsRealtimeCapable = rtCapable,
            MeasuredFps = fps,
            Explanation = explanation,
            AlternativeModelIds = alternatives
        };
    }
}
