namespace Jellyfin.Plugin.AIUpscale.Configuration;

/// <summary>
/// Controls where pre-upscaled video outputs are written.
/// </summary>
public enum OutputMode
{
    /// <summary>
    /// Save next to the original file using Jellyfin multi-version naming so users can pick Original vs. AI Upscaled.
    /// </summary>
    AlongsideAsVersion = 0,

    /// <summary>
    /// Save into a separate configured directory or library, leaving source media directories untouched.
    /// </summary>
    SeparateFolder = 1
}
