using System.Reflection;
using System.Security.Cryptography;

namespace Jellyfin.Plugin.AIUpscale.Web;

/// <summary>
/// Loads embedded web client JavaScript and CSS resources shipped inside the plugin DLL.
/// </summary>
public static class WebAssetProvider
{
    private static readonly Dictionary<string, (string ResourceSuffix, string ContentType)> AllowedAssets =
        new(StringComparer.OrdinalIgnoreCase)
        {
            ["aiupscale.js"] = (".Web.aiupscale.js", "text/javascript; charset=utf-8"),
            ["aiupscale.css"] = (".Web.aiupscale.css", "text/css; charset=utf-8")
        };

    private static readonly Lazy<string> LazyAssetVersionTag = new(ComputeAssetVersionTag);

    /// <summary>
    /// Gets a short deterministic content hash of the embedded web assets used for cache-busting query strings.
    /// </summary>
    public static string AssetVersionTag => LazyAssetVersionTag.Value;

    public static (byte[] Content, string ContentType)? ReadEmbeddedAsset(string filename)
    {
        if (!AllowedAssets.TryGetValue(filename, out (string Suffix, string ContentType) spec))
        {
            return null;
        }

        Assembly asm = typeof(WebAssetProvider).Assembly;
        string? resName = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith(spec.Suffix, StringComparison.OrdinalIgnoreCase));
        if (resName is null)
        {
            return null;
        }

        using Stream? stream = asm.GetManifestResourceStream(resName);
        if (stream is null)
        {
            return null;
        }

        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return (ms.ToArray(), spec.ContentType);
    }

    private static string ComputeAssetVersionTag()
    {
        using var hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (string key in new[] { "aiupscale.css", "aiupscale.js" })
        {
            (byte[] Content, string ContentType)? asset = ReadEmbeddedAsset(key);
            if (asset is not null)
            {
                hasher.AppendData(asset.Value.Content);
            }
        }

        return Convert.ToHexString(hasher.GetHashAndReset())[..12].ToLowerInvariant();
    }
}
