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
            PrefetchNextBatchJobs = false,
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
    public async Task RealtimeOnlyWorker_IsStrictlyBlockedFromBatchQueueEvenWhenOnlyOnlineHost()
    {
        var rtHostJobs = new Dictionary<string, WorkerJobManifest>(StringComparer.Ordinal);
        var handler = new StubHttpMessageHandler(req =>
        {
            string path = req.RequestUri!.AbsolutePath;
            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern"}""");
            }

            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = rtHostJobs.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                var manifest = new WorkerJobManifest { JobId = jid, State = "processing" };
                rtHostJobs[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            Workers =
            [
                new WorkerNodeConfig
                {
                    Name = "Living Room RT Box",
                    Url = "http://rt-only:7865",
                    Priority = 0,
                    MaxConcurrentJobs = 2,
                    AllowRealtime = true,
                    AllowBatch = false,
                    Enabled = true
                }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "rt_only.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        Assert.True(config.Workers[0].IsRealtimeOnly);
        Assert.Empty(router.GetBatchCapableNodes());
        Assert.Null(await router.SelectBatchWorkerAsync(new Dictionary<string, int>()));

        // Pinning a job directly to a Real-Time Only worker must be rejected!
        Assert.Throws<InvalidOperationException>(() =>
            manager.EnqueueJob(
                Guid.NewGuid(),
                "Blocked Ep",
                "/media/ep1.mkv",
                Guid.NewGuid(),
                new EnqueueJobRequest { PreferredWorkerUrl = "http://rt-only:7865" }));

        UpscaleJob queued = manager.EnqueueJob(Guid.NewGuid(), "Ep 1", "/media/ep1.mkv", Guid.NewGuid(), new EnqueueJobRequest());

        // Assigning via AssignJobWorkerAsync must also reject Real-Time Only hosts
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            manager.AssignJobWorkerAsync(queued.Id, "http://rt-only:7865"));

        // Reconcile & dispatch must NEVER submit batch work to the Real-Time Only host!
        await manager.ReconcileAndDispatchAsync();
        Assert.Empty(rtHostJobs);
        Assert.Equal(UpscaleJobState.Queued, manager.GetJob(queued.Id)!.State);

        // DistributeQueuedJobsAsync reports the host in RealtimeOnlyBlockedWorkers and assigns 0 jobs to it
        QueueDistributionResult dist = await manager.DistributeQueuedJobsAsync("split_round_robin");
        Assert.Equal(0, dist.DistributedCount);
        Assert.Contains("Living Room RT Box", dist.RealtimeOnlyBlockedWorkers);
        Assert.Empty(rtHostJobs);
    }

    [Fact]
    public async Task DistributeQueuedJobsAsync_SplitsQueueAcrossBatchWorkersSkippingRealtimeOnlyHost()
    {
        var jobsByHost = new Dictionary<string, Dictionary<string, WorkerJobManifest>>(StringComparer.OrdinalIgnoreCase)
        {
            ["rt-only"] = new(StringComparer.Ordinal),
            ["batch-a"] = new(StringComparer.Ordinal),
            ["batch-b"] = new(StringComparer.Ordinal)
        };

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;
            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern"}""");
            }

            Dictionary<string, WorkerJobManifest> hostStore = jobsByHost[host];
            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = hostStore.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                var manifest = new WorkerJobManifest { JobId = jid, State = "processing" };
                hostStore[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            QueueDistributionMode = "split_weighted",
            PrefetchNextBatchJobs = false,
            Workers =
            [
                new WorkerNodeConfig { Name = "RT Dedicated", Url = "http://rt-only:7865", Priority = 0, MaxConcurrentJobs = 4, AllowRealtime = true, AllowBatch = false },
                new WorkerNodeConfig { Name = "Batch A", Url = "http://batch-a:7865", Priority = 1, MaxConcurrentJobs = 1, AllowRealtime = false, AllowBatch = true },
                new WorkerNodeConfig { Name = "Batch B", Url = "http://batch-b:7865", Priority = 2, MaxConcurrentJobs = 2, AllowRealtime = true, AllowBatch = true }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "split_queue.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        List<UpscaleJob> created = [];
        for (int i = 1; i <= 6; i++)
        {
            created.Add(manager.EnqueueJob(Guid.NewGuid(), $"Episode {i}", $"/media/ep{i}.mkv", Guid.NewGuid(), new EnqueueJobRequest()));
        }

        // 1. Weighted split: Batch A (cap 1) gets 2 of 6 jobs, Batch B (cap 2) gets 4 of 6 jobs, RT Dedicated gets 0!
        QueueDistributionResult weighted = await manager.DistributeQueuedJobsAsync("split_weighted");
        Assert.Equal(6, weighted.DistributedCount);
        Assert.Equal(2, weighted.AssignmentsByWorker["Batch A"]);
        Assert.Equal(4, weighted.AssignmentsByWorker["Batch B"]);
        Assert.False(weighted.AssignmentsByWorker.ContainsKey("RT Dedicated"));
        Assert.Contains("RT Dedicated", weighted.RealtimeOnlyBlockedWorkers);

        // Immediate dispatch respects per-host capacity: 1 active on Batch A, 2 active on Batch B, 0 on RT Dedicated!
        Assert.Empty(jobsByHost["rt-only"]);
        Assert.Single(jobsByHost["batch-a"]);
        Assert.Equal(2, jobsByHost["batch-b"].Count);

        // Remaining 3 queued jobs are still visibly pre-assigned across Batch A & Batch B in SQLite
        List<UpscaleJob> stillQueued = manager.GetJobs().Where(j => j.State == UpscaleJobState.Queued).ToList();
        Assert.Equal(3, stillQueued.Count);
        Assert.All(stillQueued, j => Assert.NotNull(j.PreferredWorkerUrl));
        Assert.DoesNotContain(stillQueued, j => j.PreferredWorkerUrl == "http://rt-only:7865");

        // 2. Manual reassignment of a queued job from Batch B to Batch A persists cleanly
        UpscaleJob queuedOnB = stillQueued.First(j => j.PreferredWorkerUrl == "http://batch-b:7865");
        UpscaleJob? reassigned = await manager.AssignJobWorkerAsync(queuedOnB.Id, "http://batch-a:7865");
        Assert.NotNull(reassigned);
        Assert.Equal("http://batch-a:7865", reassigned!.PreferredWorkerUrl);
        Assert.Equal("Batch A", reassigned.PreferredWorkerName);

        // 3. Clearing pins resets queued jobs back to Auto
        QueueDistributionResult cleared = await manager.DistributeQueuedJobsAsync("auto");
        Assert.Equal("auto", cleared.Mode);
        Assert.All(
            manager.GetJobs().Where(j => j.State == UpscaleJobState.Queued),
            j => Assert.Null(j.PreferredWorkerUrl));
    }

    [Fact]
    public async Task PerWorkerFlexibleOverrides_ApplyCodecPrecisionGpuChunkAndRespectMaxTargetHeightAndRealtimeCap()
    {
        var submittedPayloadsByHost = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase)
        {
            ["pascal-1080"] = [],
            ["ada-4k"] = []
        };
        var jobsByHost = new Dictionary<string, Dictionary<string, WorkerJobManifest>>(StringComparer.OrdinalIgnoreCase)
        {
            ["pascal-1080"] = new(StringComparer.Ordinal),
            ["ada-4k"] = new(StringComparer.Ordinal)
        };
        int sessionSeq = 0;

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;

            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern"}""");
            }

            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = jobsByHost[host].Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                submittedPayloadsByHost[host].Add(body);
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                var manifest = new WorkerJobManifest { JobId = jid, State = "processing" };
                jobsByHost[host][jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            if (path == "/sessions" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                submittedPayloadsByHost[host].Add(body);
                return JsonResponse(
                    $$"""{"session_id":"rt-{{++sessionSeq}}","model_id":"2x_anime","output_width":1920,"output_height":1080,"start_seconds":0,"state":"streaming"}""",
                    HttpStatusCode.Created);
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            DefaultCodec = "hevc_nvenc",
            Precision = "auto",
            ChunkSeconds = 45,
            AllowCpuEncodeFallback = true,
            Workers =
            [
                new WorkerNodeConfig
                {
                    Name = "Pascal Box",
                    Url = "http://pascal-1080:7865",
                    Priority = 0,
                    MaxConcurrentJobs = 2,
                    MaxRealtimeSessions = 1,
                    MaxTargetHeight = 1080,
                    GpuIndex = 1,
                    Precision = "fp32",
                    PreferredCodec = "h264_nvenc",
                    PreferredPreset = "p2",
                    ChunkSeconds = 30,
                    AllowCpuEncodeFallback = false,
                    AllowRealtime = true,
                    AllowBatch = true
                },
                new WorkerNodeConfig
                {
                    Name = "RTX 4090 Rig",
                    Url = "http://ada-4k:7865",
                    Priority = 1,
                    MaxConcurrentJobs = 2,
                    MaxRealtimeSessions = 2,
                    MaxTargetHeight = 2160,
                    GpuIndex = 0,
                    Precision = "fp16",
                    PreferredCodec = "av1_nvenc",
                    PreferredPreset = "p6",
                    ChunkSeconds = 60,
                    AllowCpuEncodeFallback = true,
                    AllowRealtime = true,
                    AllowBatch = true
                }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "per_worker_overrides.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        // 1. Pinning a 4K (2160p) job to Pascal Box (MaxTargetHeight=1080) is rejected
        Assert.Throws<InvalidOperationException>(() =>
            manager.EnqueueJob(
                Guid.NewGuid(),
                "4K Movie",
                "/media/movie4k.mkv",
                Guid.NewGuid(),
                new EnqueueJobRequest { TargetHeight = 2160, PreferredWorkerUrl = "http://pascal-1080:7865" }));

        // 2. Enqueue a 4K job and a 1080p job -> 4K MUST go to RTX 4090 Rig with its AV1/FP16/p6/60s overrides,
        //    while 1080p goes to Pascal Box (Priority 0) with its H264/FP32/p2/30s/GPU#1/no-CPU overrides!
        UpscaleJob job4k = manager.EnqueueJob(Guid.NewGuid(), "4K Movie", "/media/movie4k.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 2160 });
        UpscaleJob job1080 = manager.EnqueueJob(Guid.NewGuid(), "1080p Show", "/media/show1080.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080 });

        await manager.ReconcileAndDispatchAsync();

        Assert.Equal("RTX 4090 Rig", manager.GetJob(job4k.Id)!.WorkerName);
        Assert.Equal("Pascal Box", manager.GetJob(job1080.Id)!.WorkerName);

        using (JsonDocument adaDoc = JsonDocument.Parse(Assert.Single(submittedPayloadsByHost["ada-4k"])))
        {
            JsonElement settings = adaDoc.RootElement.GetProperty("settings");
            Assert.Equal("av1_nvenc", settings.GetProperty("codec").GetString());
            Assert.Equal("fp16", settings.GetProperty("precision").GetString());
            Assert.Equal("p6", settings.GetProperty("preset").GetString());
            Assert.Equal(60, settings.GetProperty("chunk_seconds").GetInt32());
            Assert.Equal(0, settings.GetProperty("gpu_index").GetInt32());
            Assert.True(settings.GetProperty("allow_cpu_fallback").GetBoolean());
        }

        using (JsonDocument pascalDoc = JsonDocument.Parse(Assert.Single(submittedPayloadsByHost["pascal-1080"])))
        {
            JsonElement settings = pascalDoc.RootElement.GetProperty("settings");
            Assert.Equal("h264_nvenc", settings.GetProperty("codec").GetString());
            Assert.Equal("fp32", settings.GetProperty("precision").GetString());
            Assert.Equal("p2", settings.GetProperty("preset").GetString());
            Assert.Equal(30, settings.GetProperty("chunk_seconds").GetInt32());
            Assert.Equal(1, settings.GetProperty("gpu_index").GetInt32());
            Assert.False(settings.GetProperty("allow_cpu_fallback").GetBoolean());
        }

        // 3. Per-host MaxRealtimeSessions cap:
        //    Pascal Box has MaxRealtimeSessions=1 -> 1st session lands on Pascal Box (or Ada); 2nd spills over!
        WorkerRealtimeSessionInfo s1 = await client.StartRealtimeSessionAsync(new WorkerStartSessionRequest
        {
            SourcePath = "/media/live1.mkv",
            ModelId = "2x_anime",
            TargetHeight = 1080
        });
        WorkerRealtimeSessionInfo s2 = await client.StartRealtimeSessionAsync(new WorkerStartSessionRequest
        {
            SourcePath = "/media/live2.mkv",
            ModelId = "2x_anime",
            TargetHeight = 1080
        });
        WorkerRealtimeSessionInfo s3 = await client.StartRealtimeSessionAsync(new WorkerStartSessionRequest
        {
            SourcePath = "/media/live3.mkv",
            ModelId = "2x_anime",
            TargetHeight = 1080
        });

        string[] sessionHosts = [s1.WorkerUrl!, s2.WorkerUrl!, s3.WorkerUrl!];
        Assert.Equal(1, sessionHosts.Count(u => u == "http://pascal-1080:7865"));
        Assert.Equal(2, sessionHosts.Count(u => u == "http://ada-4k:7865"));
    }

    [Fact]
    public async Task AssignJobWorkerAsync_MigratesActiveRunningJobToAnotherWorkerAndIgnoresStaleEvents()
    {
        var cancelledOnHostA = new List<string>();
        var jobsByHost = new Dictionary<string, Dictionary<string, WorkerJobManifest>>(StringComparer.OrdinalIgnoreCase)
        {
            ["worker-a"] = new(StringComparer.Ordinal),
            ["worker-b"] = new(StringComparer.Ordinal)
        };
        bool hostAOffline = false;

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;

            if (host == "worker-a" && hostAOffline)
            {
                throw new HttpRequestException("Worker A is unreachable");
            }

            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern"}""");
            }

            Dictionary<string, WorkerJobManifest> hostStore = jobsByHost[host];
            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = hostStore.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                var manifest = new WorkerJobManifest { JobId = jid, State = "processing", ProgressPercent = 12.0 };
                hostStore[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            if (path.StartsWith("/jobs/", StringComparison.Ordinal) && req.Method == HttpMethod.Delete)
            {
                string jid = path["/jobs/".Length..];
                if (host == "worker-a")
                {
                    cancelledOnHostA.Add(jid);
                }

                if (hostStore.TryGetValue(jid, out WorkerJobManifest? existing))
                {
                    existing.State = "cancelled";
                }

                return JsonResponse($$"""{"job_id":"{{jid}}","cancelled":true}""");
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            Workers =
            [
                new WorkerNodeConfig { Name = "Worker A", Url = "http://worker-a:7865", Priority = 0, MaxConcurrentJobs = 2, AllowBatch = true },
                new WorkerNodeConfig { Name = "Worker B", Url = "http://worker-b:7865", Priority = 1, MaxConcurrentJobs = 2, AllowBatch = true }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "live_reassign.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        // Start a job pinned on Worker A
        UpscaleJob job = manager.EnqueueJob(
            Guid.NewGuid(),
            "Live Move Episode",
            "/media/ep_move.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest { PreferredWorkerUrl = "http://worker-a:7865" });
        await manager.ReconcileAndDispatchAsync();

        UpscaleJob runningOnA = manager.GetJob(job.Id)!;
        Assert.Equal(UpscaleJobState.Processing, runningOnA.State);
        Assert.Equal("http://worker-a:7865", runningOnA.WorkerUrl);

        // Reassign the actively running job from Worker A to Worker B
        UpscaleJob? migrated = await manager.AssignJobWorkerAsync(job.Id, "http://worker-b:7865");
        Assert.NotNull(migrated);
        Assert.Contains(job.Id, cancelledOnHostA);
        Assert.Equal(UpscaleJobState.Processing, migrated!.State);
        Assert.Equal("Worker B", migrated.WorkerName);
        Assert.Equal("http://worker-b:7865", migrated.WorkerUrl);
        Assert.Equal("http://worker-b:7865", migrated.PreferredWorkerUrl);
        Assert.Contains(job.Id, jobsByHost["worker-b"].Keys);

        // Late stale WebSocket event from Worker A (e.g. job_cancelled) must be ignored!
        bool appliedStale = await manager.ApplyWorkerEventAsync(new WorkerEventMessage
        {
            Event = "job_cancelled",
            JobId = job.Id,
            State = "cancelled",
            WorkerName = "Worker A",
            WorkerUrl = "http://worker-a:7865"
        });
        Assert.False(appliedStale);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(job.Id)!.State);

        // Rescue scenario: start another job on Worker A, then Worker A goes offline -> reassign to Worker B still succeeds!
        UpscaleJob rescueJob = manager.EnqueueJob(
            Guid.NewGuid(),
            "Rescue Episode",
            "/media/ep_rescue.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest { PreferredWorkerUrl = "http://worker-a:7865" });
        await manager.ReconcileAndDispatchAsync();
        Assert.Equal("http://worker-a:7865", manager.GetJob(rescueJob.Id)!.WorkerUrl);

        hostAOffline = true;
        router.InvalidateCache();
        UpscaleJob? rescued = await manager.AssignJobWorkerAsync(rescueJob.Id, "http://worker-b:7865");
        Assert.NotNull(rescued);
        Assert.Equal(UpscaleJobState.Processing, rescued!.State);
        Assert.Equal("http://worker-b:7865", rescued.WorkerUrl);
    }

    [Fact]
    public async Task ReassignJobsWorkerAsync_BulkReassignsQueuedAndOptionallyRunningRespectingLimits()
    {
        var jobsByHost = new Dictionary<string, Dictionary<string, WorkerJobManifest>>(StringComparer.OrdinalIgnoreCase)
        {
            ["worker-a"] = new(StringComparer.Ordinal),
            ["worker-b"] = new(StringComparer.Ordinal)
        };

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;
            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.0","runtime_tier":"modern"}""");
            }

            Dictionary<string, WorkerJobManifest> hostStore = jobsByHost[host];
            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = hostStore.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                var manifest = new WorkerJobManifest { JobId = jid, State = "processing" };
                hostStore[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            if (path.StartsWith("/jobs/", StringComparison.Ordinal) && req.Method == HttpMethod.Delete)
            {
                string jid = path["/jobs/".Length..];
                if (hostStore.TryGetValue(jid, out WorkerJobManifest? existing))
                {
                    existing.State = "cancelled";
                }

                return JsonResponse($$"""{"job_id":"{{jid}}","cancelled":true}""");
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            PrefetchNextBatchJobs = false,
            Workers =
            [
                new WorkerNodeConfig { Name = "Worker A (4K)", Url = "http://worker-a:7865", Priority = 0, MaxConcurrentJobs = 1, MaxTargetHeight = 2160, AllowBatch = true },
                new WorkerNodeConfig { Name = "Worker B (1080p)", Url = "http://worker-b:7865", Priority = 1, MaxConcurrentJobs = 2, MaxTargetHeight = 1080, AllowBatch = true },
                new WorkerNodeConfig { Name = "RT Box", Url = "http://rt-only:7865", Priority = 2, AllowRealtime = true, AllowBatch = false }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "bulk_reassign.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        UpscaleJob runningA = manager.EnqueueJob(Guid.NewGuid(), "Running 1080p", "/media/r1.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080, PreferredWorkerUrl = "http://worker-a:7865" });
        UpscaleJob queued1080 = manager.EnqueueJob(Guid.NewGuid(), "Queued 1080p", "/media/q1.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080, PreferredWorkerUrl = "http://worker-a:7865" });
        UpscaleJob queued4k = manager.EnqueueJob(Guid.NewGuid(), "Queued 4K", "/media/q4k.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 2160, PreferredWorkerUrl = "http://worker-a:7865" });

        await manager.ReconcileAndDispatchAsync();
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(runningA.Id)!.State);
        Assert.Equal(UpscaleJobState.Queued, manager.GetJob(queued1080.Id)!.State);

        // Bulk reassign to Real-Time Only host must be rejected
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            manager.ReassignJobsWorkerAsync("http://rt-only:7865"));

        // Bulk reassign queued jobs from Worker A -> Worker B (1080p max):
        // queued1080 moves & starts on Worker B; queued4k is skipped (exceeds 1080p); runningA stays on Worker A because includeActive=false
        BulkReassignWorkerResult queuedOnly = await manager.ReassignJobsWorkerAsync(
            targetWorkerUrl: "http://worker-b:7865",
            sourceWorkerUrl: "http://worker-a:7865",
            includeActive: false);
        Assert.Equal(1, queuedOnly.ReassignedCount);
        Assert.Equal(0, queuedOnly.MigratedActiveCount);
        Assert.Equal(1, queuedOnly.SkippedCount);
        Assert.Equal("http://worker-b:7865", manager.GetJob(queued1080.Id)!.WorkerUrl);
        Assert.Equal("http://worker-a:7865", manager.GetJob(runningA.Id)!.WorkerUrl);

        // Now bulk reassign with includeActive=true -> runningA migrates from Worker A to Worker B!
        BulkReassignWorkerResult withActive = await manager.ReassignJobsWorkerAsync(
            targetWorkerUrl: "http://worker-b:7865",
            sourceWorkerUrl: "http://worker-a:7865",
            includeActive: true);
        Assert.Equal(1, withActive.ReassignedCount);
        Assert.Equal(1, withActive.MigratedActiveCount);
        Assert.Equal("http://worker-b:7865", manager.GetJob(runningA.Id)!.WorkerUrl);
    }

    [Fact]
    public void TestWorkerNodeEndpoint_RequiresAdministratorElevation()
    {
        MethodInfo? testMethod = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.TestWorkerNode));
        Assert.NotNull(testMethod);
        Assert.Equal("RequiresElevation", testMethod!.GetCustomAttribute<AuthorizeAttribute>()?.Policy);

        MethodInfo? distributeMethod = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.DistributeQueuedJobs));
        Assert.NotNull(distributeMethod);
        Assert.Equal("RequiresElevation", distributeMethod!.GetCustomAttribute<AuthorizeAttribute>()?.Policy);

        MethodInfo? assignMethod = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.AssignJobWorker));
        Assert.NotNull(assignMethod);
        Assert.Equal("RequiresElevation", assignMethod!.GetCustomAttribute<AuthorizeAttribute>()?.Policy);

        MethodInfo? bulkReassignMethod = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.ReassignJobsWorker));
        Assert.NotNull(bulkReassignMethod);
        Assert.Equal("RequiresElevation", bulkReassignMethod!.GetCustomAttribute<AuthorizeAttribute>()?.Policy);
    }

    [Fact]
    public async Task WorkerPoolRouter_AndWorkerClient_HonorPreferredRealtimeWorkerAndFetchLiveFps()
    {
        var startedOnHosts = new List<string>();
        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;
            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.1","runtime_tier":"modern"}""");
            }

            if (path == "/sessions" && req.Method == HttpMethod.Post)
            {
                startedOnHosts.Add(host);
                return JsonResponse(
                    """{"session_id":"rt-live-1","model_id":"2x_liveaction_span","backend":"tensorrt","precision":"fp16","state":"streaming","start_seconds":0.0,"source_width":1280,"source_height":720,"output_width":1920,"output_height":1080,"fps":23.98,"frames_processed":30,"frames_reused":2,"avg_fps":42.5,"live_fps":47.3}""",
                    HttpStatusCode.Created);
            }

            if (path == "/sessions/rt-live-1" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(
                    """{"session_id":"rt-live-1","model_id":"2x_liveaction_span","backend":"tensorrt","precision":"fp16","state":"streaming","start_seconds":0.0,"source_width":1280,"source_height":720,"output_width":1920,"output_height":1080,"fps":23.98,"frames_processed":120,"frames_reused":8,"avg_fps":44.1,"live_fps":51.4}""");
            }

            if (path == "/sessions/rt-live-1/heartbeat" && req.Method == HttpMethod.Post)
            {
                return JsonResponse(
                    """{"session_id":"rt-live-1","alive":true,"paused":false,"state":"streaming","backend":"tensorrt","fps":23.98,"avg_fps":45.0,"live_fps":52.8,"frames_processed":180,"frames_reused":12}""");
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var workerA = new WorkerNodeConfig { Name = "Worker A", Url = "http://worker-a:7865", Priority = 0, AllowRealtime = true, AllowBatch = true };
        var workerB = new WorkerNodeConfig { Name = "Worker B", Url = "http://worker-b:7865", Priority = 1, AllowRealtime = true, AllowBatch = false };
        var workerC = new WorkerNodeConfig { Name = "Batch Box", Url = "http://worker-c:7865", Priority = 2, AllowRealtime = false, AllowBatch = true };

        var config = new PluginConfiguration
        {
            PreferredRealtimeWorkerUrl = workerB.Url,
            Workers = [workerA, workerB, workerC]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);

        // PreferredRealtimeWorkerUrl puts Worker B first while excluding Batch-Only Worker C
        List<WorkerNodeConfig> candidates = await router.SelectRealtimeWorkerCandidatesAsync();
        Assert.Equal(2, candidates.Count);
        Assert.Equal("Worker B", candidates[0].Name);
        Assert.Equal("Worker A", candidates[1].Name);

        // Explicit opaque worker ID routes directly to Worker A
        WorkerRealtimeSessionInfo started = await client.StartRealtimeSessionAsync(
            new WorkerStartSessionRequest { SourcePath = "/media/test.mkv", ModelId = "2x_liveaction_span", TargetHeight = 1080 },
            preferredWorker: workerA.GetWorkerId());
        Assert.Equal("Worker A", started.WorkerName);
        Assert.Equal("http://worker-a:7865", started.WorkerUrl);
        Assert.Equal(47.3, started.LiveFps);
        Assert.Equal(["worker-a"], startedOnHosts);

        // Selecting a Batch-Only worker explicitly for real-time must fail cleanly
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            client.StartRealtimeSessionAsync(
                new WorkerStartSessionRequest { SourcePath = "/media/test.mkv", ModelId = "2x_liveaction_span", TargetHeight = 1080 },
                preferredWorker: workerC.GetWorkerId()));

        // Sticky GET /sessions/{id} and POST /sessions/{id}/heartbeat return live FPS telemetry
        WorkerRealtimeSessionInfo? polled = await client.GetRealtimeSessionInfoAsync("rt-live-1");
        Assert.NotNull(polled);
        Assert.Equal(51.4, polled!.LiveFps);
        Assert.Equal(120, polled.FramesProcessed);

        (bool alive, WorkerRealtimeSessionInfo? hbInfo) = await client.HeartbeatRealtimeSessionWithInfoAsync("rt-live-1", isPaused: false);
        Assert.True(alive);
        Assert.NotNull(hbInfo);
        Assert.Equal(52.8, hbInfo!.LiveFps);
        Assert.Equal(45.0, hbInfo.AvgFps);
        Assert.Equal(180, hbInfo.FramesProcessed);
    }

    [Fact]
    public async Task AssignJobWorkerAsync_AndBulkReassign_MoveChunkCacheAcrossWorkersPreservingProgress()
    {
        byte[] fakeTarPayload = Encoding.UTF8.GetBytes("PAX-TAR-CACHE-STREAM-WITH-COMPLETED-CHUNKS");
        var exportedByHost = new Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase);
        var importedByHost = new Dictionary<string, (string Query, byte[] Body)>(StringComparer.OrdinalIgnoreCase);
        var deletedCaches = new List<(string Host, string PathAndQuery)>();
        var jobsByHost = new Dictionary<string, Dictionary<string, WorkerJobManifest>>(StringComparer.OrdinalIgnoreCase)
        {
            ["worker-a"] = new(StringComparer.Ordinal),
            ["worker-b"] = new(StringComparer.Ordinal)
        };

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;

            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.2","runtime_tier":"modern"}""");
            }

            Dictionary<string, WorkerJobManifest> hostStore = jobsByHost[host];
            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = hostStore.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                bool hasImportedCache = importedByHost.ContainsKey($"{host}:{jid}");
                var manifest = new WorkerJobManifest
                {
                    JobId = jid,
                    State = "processing",
                    ProgressPercent = hasImportedCache ? 50.0 : 0.0,
                    Chunks = hasImportedCache
                        ? Enumerable.Range(0, 24).Select(i => new WorkerChunkSpec
                        {
                            Index = i,
                            Status = i < 12 ? "done" : "pending"
                        }).ToList()
                        : []
                };
                hostStore[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            if (path.StartsWith("/jobs/", StringComparison.Ordinal) && req.Method == HttpMethod.Delete)
            {
                string jid = path["/jobs/".Length..];
                if (hostStore.TryGetValue(jid, out WorkerJobManifest? existing))
                {
                    existing.State = "cancelled";
                }

                return JsonResponse($$"""{"job_id":"{{jid}}","cancelled":true}""");
            }

            if (path.StartsWith("/cache/", StringComparison.Ordinal) && path.EndsWith("/export", StringComparison.Ordinal) && req.Method == HttpMethod.Get)
            {
                string jid = path["/cache/".Length..^"/export".Length];
                if (exportedByHost.TryGetValue($"{host}:{jid}", out byte[]? tar))
                {
                    return new HttpResponseMessage(HttpStatusCode.OK)
                    {
                        Content = new ByteArrayContent(tar)
                    };
                }

                return new HttpResponseMessage(HttpStatusCode.NotFound);
            }

            if (path.StartsWith("/cache/", StringComparison.Ordinal) && path.EndsWith("/import", StringComparison.Ordinal) && req.Method == HttpMethod.Post)
            {
                string jid = path["/cache/".Length..^"/import".Length];
                byte[] received = req.Content!.ReadAsByteArrayAsync().GetAwaiter().GetResult();
                importedByHost[$"{host}:{jid}"] = (req.RequestUri.Query, received);
                return JsonResponse($$"""
                    {
                      "job_id": "{{jid}}",
                      "state": "interrupted",
                      "completed_chunks": 12,
                      "total_chunks": 24,
                      "progress_percent": 50.0,
                      "transferred_files": 13,
                      "transferred_bytes": {{received.Length}},
                      "transfer_nonce": "nonce-{{host}}-{{jid}}"
                    }
                    """);
            }

            if (path.StartsWith("/cache/", StringComparison.Ordinal) && req.Method == HttpMethod.Delete)
            {
                string jid = path["/cache/".Length..];
                exportedByHost.Remove($"{host}:{jid}");
                deletedCaches.Add((host, req.RequestUri.PathAndQuery));
                return JsonResponse($$"""{"job_id":"{{jid}}","deleted":true}""");
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            Workers =
            [
                new WorkerNodeConfig
                {
                    Name = "Worker A",
                    Url = "http://worker-a:7865",
                    Priority = 0,
                    MaxConcurrentJobs = 2,
                    AllowBatch = true,
                    PathMappings = [new WorkerPathMapping { FromPrefix = "/media", ToPrefix = "/mnt/a" }]
                },
                new WorkerNodeConfig
                {
                    Name = "Worker B",
                    Url = "http://worker-b:7865",
                    Priority = 1,
                    MaxConcurrentJobs = 2,
                    AllowBatch = true,
                    PathMappings = [new WorkerPathMapping { FromPrefix = "/media", ToPrefix = "/mnt/b" }]
                }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "cache_move.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        // 1. Single running job on Worker A with 12/24 cached chunks -> reassign to Worker B moves cache & preserves progress
        UpscaleJob runningJob = manager.EnqueueJob(
            Guid.NewGuid(),
            "Cache Move Ep 1",
            "/media/shows/ep1.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest { TargetHeight = 1080, PreferredWorkerUrl = "http://worker-a:7865" });
        await manager.ReconcileAndDispatchAsync();
        exportedByHost[$"worker-a:{runningJob.Id}"] = fakeTarPayload;

        UpscaleJob? migrated = await manager.AssignJobWorkerAsync(runningJob.Id, "http://worker-b:7865");
        Assert.NotNull(migrated);
        Assert.Equal("http://worker-b:7865", migrated!.WorkerUrl);
        Assert.Equal(UpscaleJobState.Processing, migrated.State);
        Assert.Equal(12, migrated.CompletedChunks);
        Assert.Equal(24, migrated.TotalChunks);
        Assert.Equal(50.0, migrated.ProgressPercent);

        // Worker B received exact tar bytes and translated /mnt/b paths; Worker A cache was cleaned with exclude_nonce
        Assert.True(importedByHost.TryGetValue($"worker-b:{runningJob.Id}", out (string Query, byte[] Body) imported1));
        Assert.Equal(fakeTarPayload, imported1.Body);
        Assert.Contains(Uri.EscapeDataString("/mnt/b/shows/ep1.mkv"), imported1.Query, StringComparison.Ordinal);
        Assert.Contains(
            deletedCaches,
            d => d.Host == "worker-a" && d.PathAndQuery.Contains($"exclude_nonce=nonce-worker-b-{runningJob.Id}", StringComparison.Ordinal));

        // 2. Bulk reassign paused job with cached chunks on Worker A -> moves cache and reports CacheMovedCount
        UpscaleJob pausedJob = manager.EnqueueJob(
            Guid.NewGuid(),
            "Paused Cached Ep 2",
            "/media/shows/ep2.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest { TargetHeight = 1080, PreferredWorkerUrl = "http://worker-a:7865" });
        pausedJob.State = UpscaleJobState.Paused;
        pausedJob.WorkerUrl = "http://worker-a:7865";
        pausedJob.WorkerName = "Worker A";
        pausedJob.CompletedChunks = 12;
        pausedJob.TotalChunks = 24;
        pausedJob.ProgressPercent = 50.0;
        store.Upsert(pausedJob);
        exportedByHost[$"worker-a:{pausedJob.Id}"] = fakeTarPayload;

        BulkReassignWorkerResult bulk = await manager.ReassignJobsWorkerAsync(
            targetWorkerUrl: "http://worker-b:7865",
            sourceWorkerUrl: "http://worker-a:7865",
            includeActive: false);
        Assert.Equal(1, bulk.ReassignedCount);
        Assert.Equal(1, bulk.CacheMovedCount);
        Assert.Equal(fakeTarPayload.Length, bulk.CacheTransferredBytes);
        Assert.Empty(bulk.CacheTransferNotes);
        Assert.True(importedByHost.ContainsKey($"worker-b:{pausedJob.Id}"));
        Assert.Equal("http://worker-b:7865", manager.GetJob(pausedJob.Id)!.WorkerUrl);
    }

    [Fact]
    public async Task MultiHostPool_PrefetchesDoubleBatchSizePerWorkerAndPromotesOnMuxing()
    {
        var jobsByHost = new Dictionary<string, Dictionary<string, WorkerJobManifest>>(StringComparer.OrdinalIgnoreCase)
        {
            ["worker-a"] = new(StringComparer.Ordinal)
        };

        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            string path = req.RequestUri.AbsolutePath;
            if (path == "/health")
            {
                return JsonResponse("""{"status":"ok","version":"0.2.3","runtime_tier":"modern"}""");
            }

            Dictionary<string, WorkerJobManifest> hostStore = jobsByHost[host];
            if (path == "/jobs" && req.Method == HttpMethod.Get)
            {
                return JsonResponse(JsonSerializer.Serialize(new { jobs = hostStore.Values.ToList() }));
            }

            if (path == "/jobs" && req.Method == HttpMethod.Post)
            {
                string body = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
                using JsonDocument doc = JsonDocument.Parse(body);
                string jid = doc.RootElement.GetProperty("job_id").GetString()!;
                bool stageOnly = doc.RootElement.TryGetProperty("stage_only", out JsonElement so) && so.GetBoolean();
                bool autoStart = !doc.RootElement.TryGetProperty("auto_start", out JsonElement a) || a.GetBoolean();
                var manifest = new WorkerJobManifest
                {
                    JobId = jid,
                    State = stageOnly && !autoStart ? "staged" : "processing"
                };
                hostStore[jid] = manifest;
                return JsonResponse(JsonSerializer.Serialize(manifest), HttpStatusCode.Accepted);
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            PrefetchNextBatchJobs = true,
            Workers =
            [
                new WorkerNodeConfig { Name = "Worker A", Url = "http://worker-a:7865", Priority = 0, MaxConcurrentJobs = 2, AllowBatch = true }
            ]
        };

        var factory = new HandlerClientFactory(handler);
        var router = new WorkerPoolRouter(factory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var client = new WorkerClient(factory, () => config, NullLogger<WorkerClient>.Instance, router);
        var store = new JobStore(Path.Combine(_tempDir, "pool_prefetch_mux.db"));
        var manager = new JobManager(
            store,
            client,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            poolRouter: router);

        UpscaleJob[] jobs = Enumerable.Range(1, 5)
            .Select(i => manager.EnqueueJob(
                Guid.NewGuid(),
                $"Ep {i}",
                $"/media/ep{i}.mkv",
                Guid.NewGuid(),
                new EnqueueJobRequest { PreferredWorkerUrl = "http://worker-a:7865" }))
            .ToArray();

        await manager.ReconcileAndDispatchAsync();

        // Worker A batch size = 2 -> pulls 4 jobs (2 processing + 2 staged), leaves 5th queued
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(jobs[0].Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(jobs[1].Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(jobs[2].Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(jobs[3].Id)!.State);
        Assert.Equal(UpscaleJobState.Queued, manager.GetJob(jobs[4].Id)!.State);

        // When Job 1 enters Muxing, Worker A frees its GPU slot -> promotes Staged Job 3 and stages Job 5!
        jobsByHost["worker-a"][jobs[0].Id].State = "muxing";
        await manager.ApplyWorkerEventAsync(new WorkerEventMessage
        {
            Event = "job_muxing",
            JobId = jobs[0].Id,
            State = "muxing",
            WorkerName = "Worker A",
            WorkerUrl = "http://worker-a:7865"
        });

        Assert.Equal(UpscaleJobState.Muxing, manager.GetJob(jobs[0].Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(jobs[1].Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(jobs[2].Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(jobs[3].Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(jobs[4].Id)!.State);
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
