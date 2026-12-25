using System.Reflection;
using System.Text.Json;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.TV;
using MediaBrowser.Model.Entities;

namespace Jellyfin.Plugin.AIUpscale.Detection;

/// <summary>
/// High-level visual content category used to choose between animation and live-action upscaling models.
/// </summary>
public enum ContentClass
{
    LiveAction = 0,
    Animation = 1,
    Uncertain = 2
}

/// <summary>
/// Pure metadata snapshot extracted from a Jellyfin item (and its parent series when applicable).
/// </summary>
public sealed class ContentMetadataSnapshot
{
    public IReadOnlyList<string> Genres { get; init; } = [];

    public IReadOnlyList<string> Tags { get; init; } = [];

    public IReadOnlyList<string> Studios { get; init; } = [];

    public IReadOnlyDictionary<string, string> ProviderIds { get; init; } =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

    public string? MediaPath { get; init; }

    public string? LibraryName { get; init; }

    public string? OriginalLanguage { get; init; }

    public static ContentMetadataSnapshot FromBaseItem(BaseItem item, BaseItem? parentSeries = null)
    {
        var genres = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var tags = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var studios = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var providerIds = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        void Collect(BaseItem? src)
        {
            if (src is null)
            {
                return;
            }

            if (src.Genres is not null)
            {
                foreach (string g in src.Genres)
                {
                    if (!string.IsNullOrWhiteSpace(g))
                    {
                        genres.Add(g.Trim());
                    }
                }
            }

            if (src.Tags is not null)
            {
                foreach (string t in src.Tags)
                {
                    if (!string.IsNullOrWhiteSpace(t))
                    {
                        tags.Add(t.Trim());
                    }
                }
            }

            if (src.Studios is not null)
            {
                foreach (string s in src.Studios)
                {
                    if (!string.IsNullOrWhiteSpace(s))
                    {
                        studios.Add(s.Trim());
                    }
                }
            }

            if (src.ProviderIds is not null)
            {
                foreach (KeyValuePair<string, string> kv in src.ProviderIds)
                {
                    if (!string.IsNullOrWhiteSpace(kv.Value))
                    {
                        providerIds[kv.Key] = kv.Value;
                    }
                }
            }
        }

        Collect(item);
        Collect(parentSeries ?? (item is Episode ep ? ep.Series : null));

        string? resolvedLanguage = ResolveOriginalLanguage(item);

        return new ContentMetadataSnapshot
        {
            Genres = [.. genres],
            Tags = [.. tags],
            Studios = [.. studios],
            ProviderIds = providerIds,
            MediaPath = item.Path,
            OriginalLanguage = resolvedLanguage
        };
    }

    private static string? ResolveOriginalLanguage(BaseItem item)
    {
        string? preferred = item.PreferredMetadataLanguage;
        if (IsJapaneseLanguageTag(preferred))
        {
            return preferred;
        }

        IReadOnlyList<MediaStream> streams;
        try
        {
            streams = item.GetMediaStreams();
        }
        catch
        {
            return preferred;
        }

        List<MediaStream> audioStreams = streams
            .Where(s => s.Type == MediaStreamType.Audio && !string.IsNullOrWhiteSpace(s.Language))
            .ToList();

        MediaStream? japaneseAudio = audioStreams.FirstOrDefault(s => IsJapaneseLanguageTag(s.Language));
        if (japaneseAudio is not null)
        {
            return japaneseAudio.Language;
        }

        if (!string.IsNullOrWhiteSpace(preferred))
        {
            return preferred;
        }

        return (audioStreams.FirstOrDefault(s => s.IsDefault) ?? audioStreams.FirstOrDefault())?.Language;
    }

    private static bool IsJapaneseLanguageTag(string? language)
    {
        if (string.IsNullOrWhiteSpace(language))
        {
            return false;
        }

        string trimmed = language.Trim();
        return trimmed.StartsWith("ja", StringComparison.OrdinalIgnoreCase)
            || string.Equals(trimmed, "jpn", StringComparison.OrdinalIgnoreCase);
    }
}

/// <summary>
/// Explainable classification score and reasons produced by <see cref="ContentClassifier"/>.
/// </summary>
public sealed class ContentClassificationResult
{
    public ContentClass ContentClass { get; set; }

    public int Score { get; set; }

    public List<string> Reasons { get; set; } = [];

    public bool UsedVisualCheck { get; set; }

    public double? VisualAnimationProbability { get; set; }
}

/// <summary>
/// Deterministic, explainable metadata classifier distinguishing animation from live-action video.
/// </summary>
public sealed class ContentClassifier
{
    private static readonly string[] AnimeProviderKeys =
    [
        "AniDB", "AniList", "MyAnimeList", "Kitsu", "Shikimori", "AniSearch", "MAL"
    ];

    private static readonly string[] AnimationTagMarkers =
    [
        "anime", "animation", "cartoon", "hand-drawn", "cel", "2d animation", "stop motion", "cgi animation"
    ];

    private static readonly string[] LiveActionNegativeGenres =
    [
        "Documentary", "Reality", "Talk Show", "Talk", "News", "Game Show"
    ];

    private static readonly Lazy<HashSet<string>> DefaultStudios = new(LoadEmbeddedStudios);

    private readonly HashSet<string> _knownAnimationStudios;

    public ContentClassifier(IEnumerable<string>? extraAnimationStudios = null)
    {
        _knownAnimationStudios = new HashSet<string>(DefaultStudios.Value, StringComparer.OrdinalIgnoreCase);
        if (extraAnimationStudios is not null)
        {
            foreach (string studio in extraAnimationStudios)
            {
                if (!string.IsNullOrWhiteSpace(studio))
                {
                    _knownAnimationStudios.Add(studio.Trim());
                }
            }
        }
    }

    public ContentClassificationResult Classify(ContentMetadataSnapshot metadata)
    {
        int score = 0;
        var reasons = new List<string>();
        bool hasAnyAnimationSignal = false;
        bool hasAnimationOrAnimeGenre = false;

        // 1. Genre signal (+50 Anime, +40 Animation)
        bool hasAnimeGenre = metadata.Genres.Any(g => string.Equals(g, "Anime", StringComparison.OrdinalIgnoreCase));
        bool hasAnimationGenre = metadata.Genres.Any(g => string.Equals(g, "Animation", StringComparison.OrdinalIgnoreCase));
        if (hasAnimeGenre)
        {
            score += 50;
            hasAnyAnimationSignal = true;
            hasAnimationOrAnimeGenre = true;
            reasons.Add("genre Anime (+50)");
        }
        else if (hasAnimationGenre)
        {
            score += 40;
            hasAnyAnimationSignal = true;
            hasAnimationOrAnimeGenre = true;
            reasons.Add("genre Animation (+40)");
        }

        // 2. Anime metadata provider IDs (+40)
        List<string> matchedProviders = metadata.ProviderIds
            .Where(kv => !string.IsNullOrWhiteSpace(kv.Value) &&
                AnimeProviderKeys.Any(k => string.Equals(k, kv.Key, StringComparison.OrdinalIgnoreCase)))
            .Select(kv => kv.Key)
            .ToList();
        if (matchedProviders.Count > 0)
        {
            score += 40;
            hasAnyAnimationSignal = true;
            reasons.Add($"{string.Join("/", matchedProviders)} provider ID (+40)");
        }

        // 3. Library name or folder path contains anime/cartoon/animation (+25)
        if (HasAnimationPathHint(metadata.LibraryName) || HasAnimationPathHint(metadata.MediaPath))
        {
            score += 25;
            hasAnyAnimationSignal = true;
            reasons.Add("anime/cartoon library or folder path (+25)");
        }

        // 4. Tags (+15)
        List<string> matchedTags = metadata.Tags
            .Where(t => AnimationTagMarkers.Any(m => string.Equals(m, t, StringComparison.OrdinalIgnoreCase)))
            .ToList();
        if (matchedTags.Count > 0)
        {
            score += 15;
            hasAnyAnimationSignal = true;
            reasons.Add($"tag {matchedTags[0]} (+15)");
        }

        // 5. Known animation studios (+15)
        string? matchedStudio = metadata.Studios.FirstOrDefault(s => _knownAnimationStudios.Contains(s));
        if (!string.IsNullOrWhiteSpace(matchedStudio))
        {
            score += 15;
            hasAnyAnimationSignal = true;
            reasons.Add($"animation studio {matchedStudio} (+15)");
        }

        // 6. Japanese language combined with Animation/Anime genre (+10)
        if (hasAnimationOrAnimeGenre &&
            !string.IsNullOrWhiteSpace(metadata.OriginalLanguage) &&
            (metadata.OriginalLanguage.StartsWith("ja", StringComparison.OrdinalIgnoreCase) ||
             string.Equals(metadata.OriginalLanguage, "jpn", StringComparison.OrdinalIgnoreCase)))
        {
            score += 10;
            reasons.Add("Japanese language + Animation genre (+10)");
        }

        // 7. Strong live-action genres when no animation signal exists (-30)
        if (!hasAnyAnimationSignal)
        {
            string? liveGenre = metadata.Genres.FirstOrDefault(g =>
                LiveActionNegativeGenres.Any(ng => string.Equals(ng, g, StringComparison.OrdinalIgnoreCase)));
            if (!string.IsNullOrWhiteSpace(liveGenre))
            {
                score -= 30;
                reasons.Add($"live-action genre {liveGenre} (-30)");
            }
        }

        ContentClass contentClass = score >= 40
            ? ContentClass.Animation
            : (score <= 0 ? ContentClass.LiveAction : ContentClass.Uncertain);

        if (reasons.Count == 0)
        {
            reasons.Add("no animation metadata signals (default live-action)");
        }

        return new ContentClassificationResult
        {
            ContentClass = contentClass,
            Score = score,
            Reasons = reasons
        };
    }

    private static bool HasAnimationPathHint(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        string[] segments = text.Split(['/', '\\', '_', '-', ' '], StringSplitOptions.RemoveEmptyEntries);
        return segments.Any(seg =>
            string.Equals(seg, "anime", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(seg, "cartoon", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(seg, "cartoons", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(seg, "animation", StringComparison.OrdinalIgnoreCase));
    }

    private static HashSet<string> LoadEmbeddedStudios()
    {
        Assembly asm = typeof(ContentClassifier).Assembly;
        string? resName = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith("StudioList.json", StringComparison.OrdinalIgnoreCase));

        if (resName is null)
        {
            return new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        }

        using Stream? stream = asm.GetManifestResourceStream(resName);
        if (stream is null)
        {
            return new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        }

        List<string>? studios = JsonSerializer.Deserialize<List<string>>(stream);
        return new HashSet<string>(studios ?? [], StringComparer.OrdinalIgnoreCase);
    }
}
