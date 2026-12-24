using System.Text;

namespace Jellyfin.Plugin.AIUpscale.Library;

/// <summary>
/// Formats pre-upscaled output filenames compatible with Jellyfin multi-version grouping.
/// </summary>
public static class VersionNaming
{
    private static readonly char[] ExtraInvalidChars = ['<', '>', ':', '"', '/', '\\', '|', '?', '*'];

    /// <summary>
    /// Formats an output filename stem using <paramref name="template"/> (e.g. "{name} - AI {height}p").
    /// </summary>
    public static string FormatBaseName(
        string sourceBaseName,
        string template,
        int targetHeight,
        int? targetWidth = null,
        string? modelId = null,
        string? codec = null)
    {
        string effectiveTemplate = string.IsNullOrWhiteSpace(template)
            ? "{name} - AI {height}p"
            : template.Trim();

        string rendered = effectiveTemplate
            .Replace("{name}", sourceBaseName, StringComparison.OrdinalIgnoreCase)
            .Replace("{height}", targetHeight.ToString(), StringComparison.OrdinalIgnoreCase)
            .Replace("{width}", (targetWidth ?? 0).ToString(), StringComparison.OrdinalIgnoreCase)
            .Replace("{model}", SanitizeToken(modelId ?? "auto"), StringComparison.OrdinalIgnoreCase)
            .Replace("{codec}", SanitizeToken(codec ?? "hevc"), StringComparison.OrdinalIgnoreCase);

        string sanitized = SanitizeFileName(rendered);
        if (string.IsNullOrWhiteSpace(sanitized) ||
            string.Equals(sanitized, sourceBaseName, StringComparison.OrdinalIgnoreCase))
        {
            sanitized = SanitizeFileName($"{sourceBaseName} - AI {targetHeight}p");
        }

        return sanitized;
    }

    /// <summary>
    /// Replaces characters illegal in cross-platform filenames with safe underscores.
    /// </summary>
    public static string SanitizeFileName(string input)
    {
        if (string.IsNullOrWhiteSpace(input))
        {
            return string.Empty;
        }

        HashSet<char> invalid = [.. Path.GetInvalidFileNameChars(), .. ExtraInvalidChars];
        var sb = new StringBuilder(input.Length);
        foreach (char ch in input.Trim())
        {
            sb.Append(invalid.Contains(ch) ? '_' : ch);
        }

        return sb.ToString().Trim().TrimEnd('.');
    }

    private static string SanitizeToken(string token) => SanitizeFileName(token);
}
