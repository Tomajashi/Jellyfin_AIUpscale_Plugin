using Jellyfin.Plugin.AIUpscale.Configuration;

namespace Jellyfin.Plugin.AIUpscale.Library;

/// <summary>
/// Resolves target output paths for pre-upscaled media files based on OutputMode and naming template.
/// </summary>
public static class OutputPathResolver
{
    /// <summary>
    /// Computes the destination file path for an upscaled version of <paramref name="sourcePath"/>.
    /// Guarantees the returned path never overwrites <paramref name="sourcePath"/>.
    /// </summary>
    public static string Resolve(
        string sourcePath,
        PluginConfiguration config,
        int targetHeight,
        int? targetWidth = null,
        string? modelId = null,
        string? codec = null,
        OutputMode? overrideMode = null,
        string? overrideOutputFolder = null,
        string? overrideTemplate = null,
        string containerExtension = ".mkv")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);

        string sourceDir = Path.GetDirectoryName(sourcePath) ?? string.Empty;
        string sourceStem = Path.GetFileNameWithoutExtension(sourcePath);
        string ext = string.IsNullOrWhiteSpace(containerExtension)
            ? ".mkv"
            : (containerExtension.StartsWith('.') ? containerExtension : "." + containerExtension);

        OutputMode mode = overrideMode ?? config.OutputMode;
        string template = string.IsNullOrWhiteSpace(overrideTemplate)
            ? config.NamingTemplate
            : overrideTemplate;

        string targetDir = sourceDir;
        if (mode == OutputMode.SeparateFolder)
        {
            string configuredRoot = !string.IsNullOrWhiteSpace(overrideOutputFolder)
                ? overrideOutputFolder
                : config.OutputFolder;

            if (string.IsNullOrWhiteSpace(configuredRoot))
            {
                throw new InvalidOperationException(
                    "OutputMode is set to SeparateFolder, but OutputFolder is empty.");
            }

            // Preserve the immediate parent folder name (e.g. movie folder or show season folder)
            string? parentFolderName = Path.GetFileName(sourceDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            targetDir = string.IsNullOrWhiteSpace(parentFolderName)
                ? configuredRoot
                : Path.Combine(configuredRoot, VersionNaming.SanitizeFileName(parentFolderName));
        }

        string baseName = VersionNaming.FormatBaseName(
            sourceStem,
            template,
            targetHeight,
            targetWidth,
            modelId,
            codec);

        string candidate = Path.Combine(targetDir, baseName + ext);

        if (string.Equals(
                Path.GetFullPath(candidate),
                Path.GetFullPath(sourcePath),
                StringComparison.OrdinalIgnoreCase))
        {
            candidate = Path.Combine(targetDir, $"{baseName}_upscaled{ext}");
        }

        return candidate;
    }
}
