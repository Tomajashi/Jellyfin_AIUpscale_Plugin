using Jellyfin.Plugin.AIUpscale.Detection;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Model.Entities;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class ContentClassifierTests
{
    private readonly ContentClassifier _classifier = new();

    public static IEnumerable<object[]> LabelledMetadataFixtures()
    {
        // Clear Animation cases (11)
        yield return [new ContentMetadataSnapshot { Genres = ["Animation", "Action"], ProviderIds = new Dictionary<string, string> { ["AniDB"] = "1234" }, Studios = ["MAPPA"], OriginalLanguage = "ja" }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { Genres = ["Anime", "Drama"], Studios = ["Kyoto Animation"] }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { Genres = ["Animation", "Family"], Studios = ["Pixar"] }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { Genres = ["Animation", "Adventure"], Studios = ["Studio Ghibli"], OriginalLanguage = "ja" }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { ProviderIds = new Dictionary<string, string> { ["AniList"] = "21" }, MediaPath = "/media/shows/One Piece/S01E01.mkv" }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { ProviderIds = new Dictionary<string, string> { ["MyAnimeList"] = "5114" } }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { ProviderIds = new Dictionary<string, string> { ["Kitsu"] = "7442" } }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { Genres = ["Animation"], MediaPath = "/media/Cartoons/Batman TAS/S01E01.mkv" }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { LibraryName = "Anime Series", Tags = ["anime", "shonen"] }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { LibraryName = "Anime", Studios = ["ufotable"] }, ContentClass.Animation];
        yield return [new ContentMetadataSnapshot { Genres = ["Animation", "Comedy"], Tags = ["cartoon"] }, ContentClass.Animation];

        // Clear Live-Action cases (10)
        yield return [new ContentMetadataSnapshot { Genres = ["Action", "Sci-Fi"], Studios = ["Warner Bros."], MediaPath = "/media/movies/The Matrix (1999).mkv" }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["Drama", "Thriller"], OriginalLanguage = "ja", MediaPath = "/media/movies/Shoplifters (2018).mkv" }, ContentClass.LiveAction]; // Japanese live-action must stay LiveAction!
        yield return [new ContentMetadataSnapshot { Genres = ["Documentary", "Nature"], MediaPath = "/media/docs/Planet Earth.mkv" }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["Reality"], MediaPath = "/media/tv/Survivor.mkv" }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["Talk Show"], MediaPath = "/media/tv/LateNight.mkv" }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["Comedy", "Romance"], Studios = ["A24"] }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["Crime", "Drama"], ProviderIds = new Dictionary<string, string> { ["Imdb"] = "tt0903747", ["Tmdb"] = "1396" } }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["Horror"], Tags = ["slasher", "1980s"] }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { Genres = ["War", "History"], OriginalLanguage = "de" }, ContentClass.LiveAction];
        yield return [new ContentMetadataSnapshot { MediaPath = "/media/movies/Inception (2010)/Inception (2010).mkv" }, ContentClass.LiveAction];
    }

    [Theory]
    [MemberData(nameof(LabelledMetadataFixtures))]
    public void Classify_MeetsHighAccuracyAcrossClearFixtures(
        ContentMetadataSnapshot metadata,
        ContentClass expected)
    {
        ContentClassificationResult result = _classifier.Classify(metadata);

        Assert.Equal(expected, result.ContentClass);
        Assert.NotEmpty(result.Reasons);
    }

    [Fact]
    public void Classify_ReturnsUncertainForWeakSingleSignal()
    {
        // Only a single studio or path hint without Animation genre or anime provider ID -> Uncertain (score 15..25)
        var ambiguous = new ContentMetadataSnapshot
        {
            Genres = ["Sci-Fi"],
            MediaPath = "/media/Anime/LiveActionAdaptation.mkv"
        };

        ContentClassificationResult result = _classifier.Classify(ambiguous);

        Assert.Equal(ContentClass.Uncertain, result.ContentClass);
        Assert.InRange(result.Score, 1, 39);
    }

    [Fact]
    public void Classify_SupportsCustomExtraAnimationStudios()
    {
        var customClassifier = new ContentClassifier(["My Indie Cartoon Studio"]);
        var snapshot = new ContentMetadataSnapshot
        {
            LibraryName = "Cartoons",
            Studios = ["My Indie Cartoon Studio"]
        };

        ContentClassificationResult result = customClassifier.Classify(snapshot);

        Assert.Equal(ContentClass.Animation, result.ContentClass);
        Assert.Contains(result.Reasons, r => r.Contains("My Indie Cartoon Studio", StringComparison.OrdinalIgnoreCase));
    }

    private sealed class AudioTaggedMovie : Movie
    {
        private readonly List<MediaStream> _streams;

        public AudioTaggedMovie(List<MediaStream> streams)
        {
            _streams = streams;
        }

        public override List<MediaStream> GetMediaStreams() => _streams;
    }

    [Fact]
    public void FromBaseItem_DetectsJapaneseAudioTrackEvenWhenPreferredMetadataLanguageIsEnglish()
    {
        var movie = new AudioTaggedMovie(
        [
            new MediaStream { Index = 0, Type = MediaStreamType.Video, Width = 1280, Height = 720 },
            new MediaStream { Index = 1, Type = MediaStreamType.Audio, Language = "eng", IsDefault = false },
            new MediaStream { Index = 2, Type = MediaStreamType.Audio, Language = "jpn", IsDefault = true }
        ])
        {
            Name = "Anime Feature",
            PreferredMetadataLanguage = "en",
            Genres = ["Animation"]
        };

        ContentMetadataSnapshot snapshot = ContentMetadataSnapshot.FromBaseItem(movie);
        Assert.Equal("jpn", snapshot.OriginalLanguage);

        ContentClassificationResult result = _classifier.Classify(snapshot);
        Assert.Equal(ContentClass.Animation, result.ContentClass);
        Assert.Equal(50, result.Score); // +40 Animation + 10 Japanese audio
        Assert.Contains(result.Reasons, r => r.Contains("Japanese", StringComparison.OrdinalIgnoreCase));
    }
}
