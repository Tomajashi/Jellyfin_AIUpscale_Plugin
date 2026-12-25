using System.Net;
using System.Text;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Worker;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class WorkerClientTests
{
    private sealed class StubHttpMessageHandler(Func<HttpRequestMessage, HttpResponseMessage> handler) : HttpMessageHandler
    {
        public List<HttpRequestMessage> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request);
            return Task.FromResult(handler(request));
        }
    }

    private sealed class HandlerClientFactory(HttpMessageHandler handler) : IHttpClientFactory
    {
        public HttpClient CreateClient(string name) => new(handler, disposeHandler: false);
    }

    [Fact]
    public async Task WorkerClient_SendsApiKeyAndParsesHealthAndGpuStatus()
    {
        var handler = new StubHttpMessageHandler(req =>
        {
            if (req.RequestUri!.AbsolutePath == "/health")
            {
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(
                        """{"status":"ok","version":"0.1.0","runtime_tier":"legacy","port":7865,"tensorrt_version":"8.6.1"}""",
                        Encoding.UTF8,
                        "application/json")
                };
            }

            if (req.RequestUri.AbsolutePath == "/gpu")
            {
                Assert.True(req.Headers.TryGetValues("X-API-Key", out IEnumerable<string>? keys));
                Assert.Equal("secret-7865", keys!.Single());
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(
                        """{"runtime_tier":"legacy","gpus":[{"index":0,"name":"Tesla P40","compute_major":6,"compute_minor":1,"recommended_precision":"fp32","tier_compatible":true}],"warnings":[]}""",
                        Encoding.UTF8,
                        "application/json")
                };
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            WorkerUrl = "http://aiupscale-worker:7865",
            WorkerApiKey = "secret-7865"
        };
        var client = new WorkerClient(
            new HandlerClientFactory(handler),
            () => config,
            NullLogger<WorkerClient>.Instance);

        WorkerHealthResponse health = await client.GetHealthAsync();
        Assert.Equal("ok", health.Status);
        Assert.Equal("legacy", health.RuntimeTier);
        Assert.Equal(7865, health.Port);

        WorkerGpuStatusResponse gpu = await client.GetGpuStatusAsync();
        Assert.Single(gpu.Gpus);
        Assert.Equal("Tesla P40", gpu.Gpus[0].Name);
        Assert.Equal("fp32", gpu.Gpus[0].RecommendedPrecision);

        Assert.Null(await client.GetBatchJobAsync("nonexistent-job"));
    }

    [Fact]
    public async Task OpenRealtimeStreamAssetAsync_StreamsSegmentDirectlyAndReturnsNullOn404()
    {
        byte[] segmentPayload = "fake-fmp4-segment-bytes"u8.ToArray();
        var handler = new StubHttpMessageHandler(req =>
        {
            if (req.RequestUri!.AbsolutePath == "/sessions/sess-1/seg_00001.m4s")
            {
                var content = new ByteArrayContent(segmentPayload);
                content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("video/iso.segment");
                return new HttpResponseMessage(HttpStatusCode.OK) { Content = content };
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            WorkerUrl = "http://aiupscale-worker:7865",
            WorkerApiKey = "secret-worker-key-0123456789"
        };
        var client = new WorkerClient(
            new HandlerClientFactory(handler),
            () => config,
            NullLogger<WorkerClient>.Instance);

        await using WorkerStreamResponse? streamResp = await client.OpenRealtimeStreamAssetAsync("sess-1", "seg_00001.m4s");
        Assert.NotNull(streamResp);
        Assert.Equal("video/iso.segment", streamResp!.ContentType);
        Assert.Equal(segmentPayload.Length, streamResp.ContentLength);
        using var copy = new MemoryStream();
        await streamResp.Stream.CopyToAsync(copy);
        Assert.Equal(segmentPayload, copy.ToArray());

        Assert.Null(await client.OpenRealtimeStreamAssetAsync("sess-1", "missing.m4s"));
    }

    [Theory]
    [InlineData("http://aiupscale-worker:7865", "ws://aiupscale-worker:7865/events")]
    [InlineData("https://gpu.example.com:7865/", "wss://gpu.example.com:7865/events")]
    public void WorkerEventListener_BuildsExpectedWebSocketUri(string workerUrl, string expectedWsUri)
    {
        Assert.Equal(expectedWsUri, WorkerEventListener.BuildEventsWebSocketUri(workerUrl).ToString());
    }

    [Fact]
    public async Task WorkerPoolRouter_RoutesRealtimeToOnlineNodeAndLoadBalancesBatch()
    {
        var handler = new StubHttpMessageHandler(req =>
        {
            string host = req.RequestUri!.Host;
            if (host == "offline-node")
            {
                throw new HttpRequestException("Connection refused");
            }

            if (req.RequestUri.AbsolutePath == "/health")
            {
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(
                        """{"status":"ok","version":"1.0.0","runtime_tier":"modern","port":7865,"cache_free_gb":120.5}""",
                        Encoding.UTF8,
                        "application/json")
                };
            }

            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });

        var config = new PluginConfiguration
        {
            Workers =
            [
                new WorkerNodeConfig { Name = "Offline", Url = "http://offline-node:7865", Priority = 0, AllowRealtime = true, AllowBatch = true },
                new WorkerNodeConfig { Name = "RealtimeBox", Url = "http://rt-node:7865", Priority = 1, AllowRealtime = true, AllowBatch = false },
                new WorkerNodeConfig { Name = "BatchA", Url = "http://batch-a:7865", Priority = 1, AllowRealtime = false, AllowBatch = true },
                new WorkerNodeConfig { Name = "BatchB", Url = "http://batch-b:7865", Priority = 2, AllowRealtime = false, AllowBatch = true }
            ]
        };

        var router = new WorkerPoolRouter(
            new HandlerClientFactory(handler),
            () => config,
            NullLogger<WorkerPoolRouter>.Instance);

        List<WorkerPoolNodeStatus> statuses = await router.GetPoolStatusAsync();
        Assert.Equal(4, statuses.Count);
        Assert.False(statuses.Single(s => s.Name == "Offline").Online);
        Assert.True(statuses.Single(s => s.Name == "RealtimeBox").Online);

        WorkerNodeConfig rtSelected = await router.SelectRealtimeWorkerAsync();
        Assert.Equal("RealtimeBox", rtSelected.Name);

        WorkerNodeConfig batch1 = await router.SelectBatchWorkerAsync();
        WorkerNodeConfig batch2 = await router.SelectBatchWorkerAsync();
        Assert.Equal("BatchA", batch1.Name);
        Assert.Equal("BatchB", batch2.Name);
    }
}
