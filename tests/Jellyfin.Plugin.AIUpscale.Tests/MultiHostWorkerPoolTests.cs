using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Api;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Worker;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class MultiHostWorkerPoolTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"aiupscale_mh_{Guid.NewGuid():N}");

    private sealed class StubHttpMessageHandler(Func<HttpRequestMessage, HttpResponseMessage> handler) : HttpMessageHandler
    {
        public List<(string Method, Uri Uri, string? ApiKey, string? Body)> Calls { get; } = [];

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string? apiKey = request.Headers.TryGetValues("X-API-Key", out IEnumerable<string>? vals)
                ? vals.FirstOrDefault()
                : null;
            string? body = request.Content is not null
                ? await request.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)
                : null;
            Calls.Add((request.Method.Method, request.RequestUri!, apiKey, body));
            return handler(request);
        }
    }

    private sealed class HandlerClientFactory(HttpMessageHandler handler) : IHttpClientFactory
    {
        public HttpClient CreateClient(string name) => new(handler, disposeHandler: false);
    }

    [Theory]
    [InlineData("/media/Anime/ep1.mkv", "/media", "/mnt/nas/media", "/mnt/nas/media/Anime/ep1.mkv")]
    [InlineData("/media/Anime/ep1.mkv", "/media", @"Z:\Media", @"Z:\Media\Anime\ep1.mkv")]
    [InlineData(@"D:\Media\Movies\film.mkv", @"D:\Media", "/media", "/media/Movies/film.mkv")]
    [InlineData("/media2/file.mkv", "/media", "/mnt/nas/media", "/media2/file.mkv")]
    public void WorkerPathMapping_TranslatesAcrossLinuxAndWindowsRespectingBoundaries(
        string input,
        string fromPrefix,
        string toPrefix,
        string expected)
    {
        List<WorkerPathMapping> mappings = [new() { FromPrefix = fromPrefix, ToPrefix = toPrefix }];
        Assert.Equal(expected, WorkerPathMapping.TranslatePath(input, mappings));
    }

    [Fact]
    public void WorkerPathMapping_PrefersLongestMatchingPrefix()
    {
        List<WorkerPathMapping> mappings =
        [
            new() { FromPrefix = "/media", ToPrefix = "/mnt/general" },
            new() { FromPrefix = "/media/anime", ToPrefix = "/mnt/fast-ssd/anime" }
        ];

        Assert.Equal(
            "/mnt/fast-ssd/anime/show/ep1.mkv",
            WorkerPathMapping.TranslatePath("/media/anime/show/ep1.mkv", mappings));
        Assert.Equal(
            "/mnt/general/movies/a.mkv",
            WorkerPathMapping.TranslatePath("/media/movies/a.mkv", mappings));
    }

    [Fact]
    public async Task WorkerPoolRouter_SelectsByLoadAndCapacityAndProbesAuthDetails()
    {
        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            if (req.RequestUri.AbsolutePath == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern","tensorrt_version":"10.8","cache_free_gb":150.0}""");
            }

            if (req.RequestUri.AbsolutePath == "/gpu")
            {
                string? key = req.Headers.TryGetValues("X-API-Key", out IEnumerable<string>? k) ? k.FirstOrDefault() : null;
                if (host == "host-b" && key != "key-host-b")
                {
                    return new HttpResponseMessage(HttpStatusCode.Unauthorized);
                }

                string gpuName = host == "host-a" ? "RTX 3080" : "RTX 4090";
                return JsonResponse(
                    $$"""{"runtime_tier":"modern","gpus":[{"index":0,"name":"{{gpuName}}","compute_major":8,"compute_minor":6,"tier_compatible":true}],"warnings":[]}""");
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            WorkerApiKey = "shared-key",
            Workers =
            [
                new WorkerNodeConfig { Name = "Host A", Url = "http://host-a:7865", Priority = 0, MaxConcurrentJobs = 1, AllowBatch = true, AllowRealtime = true },
                new WorkerNodeConfig { Name = "Host B", Url = "http://host-b:7865", ApiKey = "key-host-b", Priority = 1, MaxConcurrentJobs = 2, AllowBatch = true, AllowRealtime = true }
            ]
        };

        var router = new WorkerPoolRouter(new HandlerClientFactory(handler), () => config, NullLogger<WorkerPoolRouter>.Instance);

        // Detailed probe verifies API key and discovers GPUs
        List<WorkerPoolNodeStatus> details = await router.GetPoolStatusAsync(forceRefresh: true, includeDetails: true);
        Assert.Equal(2, details.Count);
        Assert.All(details, d => Assert.True(d.Online));
        Assert.All(details, d => Assert.True(d.AuthValid));
        Assert.Contains("RTX 3080", details.Single(d => d.Name == "Host A").GpuNames);
        Assert.Contains("RTX 4090", details.Single(d => d.Name == "Host B").GpuNames);

        // Bad API key reports AuthValid = false
        WorkerPoolNodeStatus badAuth = await router.ProbeNodeAsync(
            new WorkerNodeConfig { Name = "BadKey", Url = "http://host-b:7865", ApiKey = "wrong-key" },
            includeDetails: true);
        Assert.True(badAuth.Online);
        Assert.False(badAuth.AuthValid);

        // Capacity-aware batch routing:
        // Both idle -> Host A (Priority 0) chosen first
        var active = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        WorkerNodeConfig? pick1 = await router.SelectBatchWorkerAsync(active);
        Assert.Equal("Host A", pick1?.Name);

        // Host A now at 1/1 -> Host B (0/2) chosen next
        active["http://host-a:7865"] = 1;
        WorkerNodeConfig? pick2 = await router.SelectBatchWorkerAsync(active);
        Assert.Equal("Host B", pick2?.Name);

        // Host B at 1/2 still has capacity -> Host B chosen again
        active["http://host-b:7865"] = 1;
        WorkerNodeConfig? pick3 = await router.SelectBatchWorkerAsync(active);
        Assert.Equal("Host B", pick3?.Name);

        // Both hosts at capacity (1/1 and 2/2) -> returns null
        active["http://host-b:7865"] = 2;
        WorkerNodeConfig? pick4 = await router.SelectBatchWorkerAsync(active);
        Assert.Null(pick4);
    }

    [Fact]
    public async Task WorkerClient_PinsRealtimeSessionsAndBatchJobsToAssignedHostWithPathMappingAndFailover()
    {
        string? capturedSessionBodyHostB = null;
        string? capturedJobBodyHostB = null;

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;

            if (path == "/health")
            {
                if (host == "host-offline")
                {
                    throw new HttpRequestException("Connection refused");
                }

                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern","port":7865}""");
            }

            if (host == "host-offline")
            {
                throw new HttpRequestException("Connection refused");
            }

            // Host A rejects new real-time session with 429 capacity -> must fail over to Host B!
            if (host == "host-a" && path == "/sessions" && req.Method == HttpMethod.Post)
            {
                return new HttpResponseMessage(HttpStatusCode.TooManyRequests)
                {
                    Content = new StringContent("""{"detail":"Maximum concurrent real-time sessions reached."}""")
                };
            }

            if (host == "host-b" && path == "/sessions" && req.Method == HttpMethod.Post)
            {
                capturedSessionBodyHostB = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                return JsonResponse(
                    """{"session_id":"sess-b-1","model_id":"2x_anime","output_width":1920,"output_height":1080,"start_seconds":0,"state":"streaming"}""",
                    HttpStatusCode.Created);
            }

            if (host == "host-b" && path == "/sessions/sess-b-1/seek")
            {
                return JsonResponse("""{"session_id":"sess-b-1","start_seconds":42.0,"state":"streaming"}""");
            }

            if (host == "host-b" && path == "/sessions/sess-b-1/seg_00001.m4s")
            {
                var content = new ByteArrayContent("segment-from-host-b"u8.ToArray());
                content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("video/iso.segment");
                return new HttpResponseMessage(HttpStatusCode.OK) { Content = content };
            }

            if (host == "host-b" && path == "/sessions/sess-b-1" && req.Method == HttpMethod.Delete)
            {
                return JsonResponse("""{"session_id":"sess-b-1","stopped":true}""");
            }

            if (host == "host-b" && path == "/jobs" && req.Method == HttpMethod.Post)
            {
                capturedJobBodyHostB = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                return JsonResponse(
                    """{"job_id":"job-b-1","state":"processing","output_path":"Z:\\Media\\ep1 - AI 1080p.mkv"}""",
                    HttpStatusCode.Accepted);
            }

            if (host == "host-b" && path == "/jobs/job-b-1/pause")
            {
                return JsonResponse("""{"job_id":"job-b-1","state":"paused"}""");
            }

            if (host == "host-b" && path == "/jobs/job-b-1" && req.Method == HttpMethod.Delete)
            {
                return JsonResponse("""{"job_id":"job-b-1","cancelled":true}""");
            }

            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return host == "host-a"
                    ? JsonResponse("""{"jobs":[{"job_id":"job-a-1","state":"processing","progress_percent":25.0}]}""")
                    : JsonResponse("""{"jobs":[{"job_id":"job-b-1","state":"processing","progress_percent":60.0}]}""");
            }

            if (path == "/models" && req.Method == HttpMethod.Get)
            {
                string modelId = host == "host-a" ? "model_on_a" : "model_on_b";
                return JsonResponse($$"""{"models":[{"spec":{"id":"{{modelId}}","name":"{{modelId}}"},"installed":true}]}""");
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var hostB = new WorkerNodeConfig
        {
            Name = "Windows Gaming PC",
            Url = "http://host-b:7865",
            ApiKey = "secret-b",
            Priority = 1,
            AllowRealtime = true,
            AllowBatch = true,
            PathMappings = [new() { FromPrefix = "/media", ToPrefix = @"Z:\Media" }]
        };

        var config = new PluginConfiguration
        {
            WorkerApiKey = "secret-a",
            Workers =
            [
                new WorkerNodeConfig { Name = "Host A", Url = "http://host-a:7865", Priority = 0, AllowRealtime = true, AllowBatch = true },
                hostB,
                new WorkerNodeConfig { Name = "Offline Box", Url = "http://host-offline:7865", Priority = 2, AllowRealtime = true, AllowBatch = true }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);

        // Pool is healthy even though host-offline is down
        Assert.True(await client.IsHealthyAsync());

        // 1. Real-time session fails over from Host A (429) to Host B, translating /media -> Z:\Media
        WorkerRealtimeSessionInfo rt = await client.StartRealtimeSessionAsync(new WorkerStartSessionRequest
        {
            SourcePath = "/media/Anime/ep1.mkv",
            ModelId = "2x_anime",
            TargetHeight = 1080
        });
        Assert.Equal("sess-b-1", rt.SessionId);
        Assert.Equal("Windows Gaming PC", rt.WorkerName);
        Assert.Equal("http://host-b:7865", rt.WorkerUrl);
        Assert.NotNull(capturedSessionBodyHostB);
        using (JsonDocument doc = JsonDocument.Parse(capturedSessionBodyHostB!))
        {
            Assert.Equal(@"Z:\Media\Anime\ep1.mkv", doc.RootElement.GetProperty("source_path").GetString());
        }

        // Subsequent seek, HLS stream fetch, and stop MUST hit host-b with secret-b!
        WorkerRealtimeSessionInfo? sought = await client.SeekRealtimeSessionAsync("sess-b-1", 42.0);
        Assert.NotNull(sought);
        Assert.Equal(42.0, sought!.StartSeconds);

        await using WorkerStreamResponse? seg = await client.OpenRealtimeStreamAssetAsync("sess-b-1", "seg_00001.m4s");
        Assert.NotNull(seg);
        using var ms = new MemoryStream();
        await seg!.Stream.CopyToAsync(ms);
        Assert.Equal("segment-from-host-b", Encoding.UTF8.GetString(ms.ToArray()));

        Assert.True(await client.StopRealtimeSessionAsync("sess-b-1"));
        Assert.Contains(handler.Calls, c => c.Uri.Host == "host-b" && c.Uri.AbsolutePath == "/sessions/sess-b-1/seek" && c.ApiKey == "secret-b");
        Assert.Contains(handler.Calls, c => c.Uri.Host == "host-b" && c.Uri.AbsolutePath == "/sessions/sess-b-1/seg_00001.m4s" && c.ApiKey == "secret-b");
        Assert.Contains(handler.Calls, c => c.Uri.Host == "host-b" && c.Method == "DELETE" && c.Uri.AbsolutePath == "/sessions/sess-b-1" && c.ApiKey == "secret-b");

        // 2. Batch job submitted explicitly to Host B translates both source_path and output_path,
        //    and subsequent pause/cancel stick to Host B!
        WorkerJobManifest job = await client.SubmitBatchJobAsync(
            new WorkerCreateJobRequest
            {
                JobId = "job-b-1",
                SourcePath = "/media/Anime/ep1.mkv",
                OutputPath = "/media/Anime/ep1 - AI 1080p.mkv"
            },
            hostB);
        Assert.Equal("Windows Gaming PC", job.WorkerName);
        Assert.Equal("http://host-b:7865", job.WorkerUrl);
        using (JsonDocument doc = JsonDocument.Parse(capturedJobBodyHostB!))
        {
            Assert.Equal(@"Z:\Media\Anime\ep1.mkv", doc.RootElement.GetProperty("source_path").GetString());
            Assert.Equal(@"Z:\Media\Anime\ep1 - AI 1080p.mkv", doc.RootElement.GetProperty("output_path").GetString());
        }

        WorkerJobManifest? paused = await client.PauseBatchJobAsync("job-b-1");
        Assert.NotNull(paused);
        Assert.Equal("paused", paused!.State);
        Assert.True(await client.CancelBatchJobAsync("job-b-1", deleteCache: true));
        Assert.Contains(handler.Calls, c => c.Uri.Host == "host-b" && c.Uri.AbsolutePath == "/jobs/job-b-1/pause");
        Assert.Contains(handler.Calls, c => c.Uri.Host == "host-b" && c.Method == "DELETE" && c.Uri.AbsolutePath == "/jobs/job-b-1");

        // 3. GetBatchJobsSnapshotAsync aggregates across all online hosts and tracks offline hosts
        WorkerPoolJobsSnapshot snapshot = await client.GetBatchJobsSnapshotAsync();
        Assert.Equal(2, snapshot.Jobs.Count);
        Assert.Contains(snapshot.Jobs, j => j.JobId == "job-a-1" && j.WorkerUrl == "http://host-a:7865");
        Assert.Contains(snapshot.Jobs, j => j.JobId == "job-b-1" && j.WorkerUrl == "http://host-b:7865");
        Assert.Contains("http://host-a:7865", snapshot.OnlineWorkerUrls);
        Assert.Contains("http://host-b:7865", snapshot.OnlineWorkerUrls);
        Assert.Contains("http://host-offline:7865", snapshot.OfflineWorkerUrls);

        // 4. Per-worker model listing targets the exact requested host
        List<WorkerModelStatus> modelsA = await client.GetModelsAsync("http://host-a:7865");
        List<WorkerModelStatus> modelsB = await client.GetModelsAsync("http://host-b:7865");
        Assert.Equal("model_on_a", Assert.Single(modelsA).Spec.Id);
        Assert.Equal("model_on_b", Assert.Single(modelsB).Spec.Id);
    }

    [Fact]
    public async Task JobManager_DistributesJobsAcrossMultipleHostsRespectsPerHostCapacityAndAvoidsSplitBrain()
    {
        bool hostAOffline = false;
        var hostAJobs = new Dictionary<string, WorkerJobManifest>(StringComparer.Ordinal);
        var hostBJobs = new Dictionary<string, WorkerJobManifest>(StringComparer.Ordinal);

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;

            if (host == "host-a" && hostAOffline)
            {
                throw new HttpRequestException("Host A temporarily offline");
            }

            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern"}""");
            }

            Dictionary<string, WorkerJobManifest> store = host == "host-a" ? hostAJobs : hostBJobs;

            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = store.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                string outPath = doc.RootElement.GetProperty("output_path").GetString()!;
                var manifest = new WorkerJobManifest
                {
                    JobId = jid,
                    State = "processing",
                    OutputPath = outPath,
                    ProgressPercent = 5.0
                };
                store[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            MaxConcurrentJobs = 1, // Deliberately 1 globally; pool has 1 + 2 = 3 total capacity!
            Workers =
            [
                new WorkerNodeConfig { Name = "NAS Box", Url = "http://host-a:7865", Priority = 0, MaxConcurrentJobs = 1, AllowBatch = true },
                new WorkerNodeConfig { Name = "GPU Rig", Url = "http://host-b:7865", Priority = 1, MaxConcurrentJobs = 2, AllowBatch = true }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "multihost.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        UpscaleJob j1 = manager.EnqueueJob(Guid.NewGuid(), "Ep 1", "/media/ep1.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j2 = manager.EnqueueJob(Guid.NewGuid(), "Ep 2", "/media/ep2.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j3 = manager.EnqueueJob(Guid.NewGuid(), "Ep 3", "/media/ep3.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j4 = manager.EnqueueJob(Guid.NewGuid(), "Ep 4", "/media/ep4.mkv", Guid.NewGuid(), new EnqueueJobRequest());

        await manager.ReconcileAndDispatchAsync();

        // 3 of 4 jobs dispatched simultaneously: 1 on NAS Box (cap 1) and 2 on GPU Rig (cap 2); 4th remains Queued
        Assert.Single(hostAJobs);
        Assert.Equal(2, hostBJobs.Count);

        UpscaleJob persisted1 = manager.GetJob(j1.Id)!;
        UpscaleJob persisted2 = manager.GetJob(j2.Id)!;
        UpscaleJob persisted3 = manager.GetJob(j3.Id)!;
        UpscaleJob persisted4 = manager.GetJob(j4.Id)!;

        Assert.Equal(UpscaleJobState.Processing, persisted1.State);
        Assert.Equal("NAS Box", persisted1.WorkerName);
        Assert.Equal("http://host-a:7865", persisted1.WorkerUrl);

        Assert.Equal(UpscaleJobState.Processing, persisted2.State);
        Assert.Equal("GPU Rig", persisted2.WorkerName);
        Assert.Equal("http://host-b:7865", persisted2.WorkerUrl);

        Assert.Equal(UpscaleJobState.Processing, persisted3.State);
        Assert.Equal("GPU Rig", persisted3.WorkerName);

        Assert.Equal(UpscaleJobState.Queued, persisted4.State);
        Assert.Null(persisted4.WorkerUrl);

        // Simulate NAS Box going temporarily unreachable: job 1 MUST NOT be marked Interrupted or double-submitted to GPU Rig!
        hostAOffline = true;
        router.InvalidateCache();
        await manager.ReconcileAndDispatchAsync();

        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(j1.Id)!.State);
        Assert.DoesNotContain(j1.Id, hostBJobs.Keys);

        // Simulate NAS Box coming back online after a restart (its in-memory job list is empty):
        // Now NAS Box responds to GET /jobs without job 1 -> job 1 is marked Interrupted and re-dispatched!
        hostAOffline = false;
        hostAJobs.Clear();
        router.InvalidateCache();
        await manager.ReconcileAndDispatchAsync();

        Assert.Contains(j1.Id, hostAJobs.Keys);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(j1.Id)!.State);
    }

    [Fact]
    public void TestWorkerNodeEndpoint_RequiresAdministratorElevation()
    {
        MethodInfo? method = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.TestWorkerNode));
        Assert.NotNull(method);
        AuthorizeAttribute? auth = method!.GetCustomAttribute<AuthorizeAttribute>();
        Assert.NotNull(auth);
        Assert.Equal("RequiresElevation", auth!.Policy);
    }

    private static HttpResponseMessage JsonResponse(string json, HttpStatusCode status = HttpStatusCode.OK)
        => new(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
            {
                Directory.Delete(_tempDir, recursive: true);
            }
        }
        catch
        {
            // Ignore locked SQLite handles on Windows temp cleanup
        }
    }
}
