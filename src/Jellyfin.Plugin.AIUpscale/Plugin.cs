using Jellyfin.Plugin.AIUpscale.Configuration;
using MediaBrowser.Common.Configuration;
using MediaBrowser.Common.Plugins;
using MediaBrowser.Model.Plugins;
using MediaBrowser.Model.Serialization;

namespace Jellyfin.Plugin.AIUpscale;

/// <summary>
/// Jellyfin AI Upscale plugin entry point.
/// </summary>
public class Plugin : BasePlugin<PluginConfiguration>, IHasWebPages
{
    /// <summary>
    /// Deterministic plugin identifier matching build.yaml.
    /// </summary>
    public static readonly Guid PluginId = Guid.Parse("e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03");

    /// <summary>
    /// Initializes a new instance of the <see cref="Plugin"/> class.
    /// </summary>
    /// <param name="applicationPaths">Jellyfin application paths.</param>
    /// <param name="xmlSerializer">XML serializer for plugin configuration.</param>
    public Plugin(IApplicationPaths applicationPaths, IXmlSerializer xmlSerializer)
        : base(applicationPaths, xmlSerializer)
    {
        Instance = this;
    }

    /// <summary>
    /// Gets the active plugin instance.
    /// </summary>
    public static Plugin? Instance { get; private set; }

    /// <inheritdoc />
    public override string Name => "AI Upscale";

    /// <inheritdoc />
    public override Guid Id => PluginId;

    /// <inheritdoc />
    public override string Description =>
        "Server-side NVIDIA GPU AI video upscaling (real-time and resumable pre-upscaling) powered by a Dockerized TensorRT/PyTorch worker.";

    /// <inheritdoc />
    public IEnumerable<PluginPageInfo> GetPages()
    {
        string prefix = GetType().Namespace!;
        return
        [
            new PluginPageInfo
            {
                Name = "AIUpscaleConfigPage",
                EmbeddedResourcePath = $"{prefix}.Configuration.configPage.html"
            },
            new PluginPageInfo
            {
                Name = "AIUpscaleConfigPageJs",
                EmbeddedResourcePath = $"{prefix}.Configuration.configPage.js"
            }
        ];
    }
}
