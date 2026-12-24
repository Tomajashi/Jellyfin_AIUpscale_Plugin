using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.MediaSources;
using MediaBrowser.Controller;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.Plugins;
using Microsoft.Extensions.DependencyInjection;

namespace Jellyfin.Plugin.AIUpscale;

/// <summary>
/// Registers plugin services, media source providers, and hosted startup hooks with Jellyfin DI.
/// </summary>
public class PluginServiceRegistrator : IPluginServiceRegistrator
{
    /// <summary>
    /// Named HttpClient identifier for communication with the Dockerized worker.
    /// </summary>
    public const string WorkerHttpClientName = "AIUpscaleWorker";

    /// <inheritdoc />
    public void RegisterServices(IServiceCollection serviceCollection, IServerApplicationHost applicationHost)
    {
        serviceCollection.AddHttpClient(WorkerHttpClientName);
        serviceCollection.AddSingleton<IMediaSourceProvider, UpscaleMediaSourceProvider>();
        serviceCollection.AddHostedService<FileTransformationRegistration>();
    }
}
