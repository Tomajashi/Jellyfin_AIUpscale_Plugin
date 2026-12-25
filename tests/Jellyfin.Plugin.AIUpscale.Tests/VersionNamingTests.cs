using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Library;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class VersionNamingTests
{
    [Fact]
    public void AlongsideAsVersion_ProducesJellyfinMultiVersionName()
    {
        var config = new PluginConfiguration
        {
            OutputMode = OutputMode.AlongsideAsVersion,
            NamingTemplate = "{name} - AI {height}p"
        };

        string source = Path.Combine("media", "movies", "Akira (1988)", "Akira (1988).mkv");
        string output = OutputPathResolver.Resolve(source, config, targetHeight: 2160, modelId: "2x_animejanai_v2_span");

        Assert.Equal(
            Path.Combine("media", "movies", "Akira (1988)", "Akira (1988) - AI 2160p.mkv"),
            output);
    }

    [Fact]
    public void SeparateFolder_PreservesParentDirectoryAndSanitizesTemplate()
    {
        var config = new PluginConfiguration
        {
            OutputMode = OutputMode.SeparateFolder,
            OutputFolder = Path.Combine("media", "upscaled"),
            NamingTemplate = "{name} - AI {height}p [{model}]"
        };

        string source = Path.Combine("media", "anime", "Cowboy Bebop", "S01E01.mkv");
        string output = OutputPathResolver.Resolve(source, config, targetHeight: 1080, modelId: "2x:span/test");

        Assert.Equal(
            Path.Combine("media", "upscaled", "Cowboy Bebop", "S01E01 - AI 1080p [2x_span_test].mkv"),
            output);
    }

    [Fact]
    public void OutputPathResolver_NeverOverwritesSourceFile()
    {
        var config = new PluginConfiguration
        {
            OutputMode = OutputMode.AlongsideAsVersion,
            NamingTemplate = "{name}"
        };

        string source = Path.Combine("media", "movie.mkv");
        string output = OutputPathResolver.Resolve(source, config, targetHeight: 1080);

        Assert.NotEqual(Path.GetFullPath(source), Path.GetFullPath(output));
    }

    [Fact]
    public void ReplaceOriginalWithTrash_ProducesDistinctSiblingStagingPath()
    {
        var config = new PluginConfiguration
        {
            OutputMode = OutputMode.ReplaceOriginalWithTrash,
            NamingTemplate = "{name} - AI {height}p"
        };

        string source = Path.Combine("media", "movies", "Classic (1995)", "Classic (1995).mkv");
        string staged = OutputPathResolver.Resolve(source, config, targetHeight: 1080);

        Assert.Equal(Path.GetDirectoryName(source), Path.GetDirectoryName(staged));
        Assert.NotEqual(Path.GetFullPath(source), Path.GetFullPath(staged));
    }
}
