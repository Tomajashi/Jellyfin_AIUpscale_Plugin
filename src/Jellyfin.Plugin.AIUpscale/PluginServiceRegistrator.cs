using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Injection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.MediaSources;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Common.Configuration;
using MediaBrowser.Controller;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.Plugins;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;

namespace Jellyfin.Plugin.AIUpscale;

/// <summary>
/// Registers plugin services, worker HTTP client, SQLite job store, queue manager,
/// content classification, real-time session manager, media source provider, and hosted startup hooks.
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
        serviceCollection.AddHttpContextAccessor();
        serviceCollection.AddSingleton<WorkerPoolRouter>();
        serviceCollection.AddSingleton<IWorkerClient, WorkerClient>();
        serviceCollection.AddSingleton<ContentClassifier>();
        serviceCollection.AddSingleton<ModelRecommender>();
        serviceCollection.AddSingleton<MediaScanner>();
        serviceCollection.AddSingleton<RealtimeSessionManager>();
        serviceCollection.AddSingleton(sp =>
        {
            IApplicationPaths paths = sp.GetRequiredService<IApplicationPaths>();
            string dbPath = Path.Combine(paths.DataPath, "plugins", "AIUpscale", "jobs.db");
            return new JobStore(dbPath);
        });
        serviceCollection.AddSingleton<JobManager>();
        serviceCollection.AddSingleton<IMediaSourceProvider, UpscaleMediaSourceProvider>();
        serviceCollection.AddTransient<IStartupFilter, WebClientInjectionStartupFilter>();
        serviceCollection.AddHostedService<FileTransformationRegistration>();
        serviceCollection.AddHostedService<PlaybackLifecycleListener>();
        serviceCollection.AddHostedService<WorkerEventListener>();
        serviceCollection.AddHostedService<LibraryWatchService>();
    }
}
