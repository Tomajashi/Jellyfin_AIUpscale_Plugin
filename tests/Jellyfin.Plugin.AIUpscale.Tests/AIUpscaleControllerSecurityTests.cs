using System.Reflection;
using System.Security.Claims;
using System.Text.Json;
using Jellyfin.Database.Implementations.Entities;
using Jellyfin.Plugin.AIUpscale.Api;
using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Detection;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Library;
using Jellyfin.Plugin.AIUpscale.Sessions;
using Jellyfin.Plugin.AIUpscale.Worker;
using MediaBrowser.Controller;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Library;
using MediaBrowser.Controller.MediaEncoding;
using MediaBrowser.Controller.Session;
using MediaBrowser.Model.Entities;
using MediaBrowser.Model.Session;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class AIUpscaleControllerSecurityTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"aiupscale_sec_{Guid.NewGuid():N}");

    private sealed class TestMovie : Movie
    {
        private readonly HashSet<Guid> _allowedUserIds;

        public TestMovie(Guid id, string name, string path, params Guid[] allowedUserIds)
        {
            Id = id;
            Name = name;
            Path = path;
            Width = 1280;
            Height = 720;
            _allowedUserIds = [.. allowedUserIds];
        }

        public override bool IsVisible(User user, bool includeHidden = false)
            => _allowedUserIds.Contains(user.Id);

        public override List<MediaStream> GetMediaStreams() =>
        [
            new() { Index = 0, Type = MediaStreamType.Video, Width = 1280, Height = 720, AverageFrameRate = 24f },
            new() { Index = 1, Type = MediaStreamType.Subtitle, Codec = "ass", Language = "eng" }
        ];
    }

    private sealed class StubWorker : IWorkerClient
    {
        private int _sessionSeq;
        public bool FailHealth { get; set; }
        public double StubLiveFps { get; set; }
        public double StubAvgFps { get; set; }
        public string StubBackend { get; set; } = "tensorrt";
        public string? StubWorkerName { get; set; }
        public string? StubWorkerUrl { get; set; }

        public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken ct = default)
        {
            if (FailHealth)
            {
                throw new HttpRequestException("Connection refused to http://internal-worker:7865");
            }

            return Task.FromResult(new WorkerHealthResponse { Status = "ok", Version = "1.0.0", RuntimeTier = "modern" });
        }

        public Task<bool> IsHealthyAsync(CancellationToken ct = default) => Task.FromResult(!FailHealth);
        public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(bool probeEncoders = false, CancellationToken ct = default) => Task.FromResult(new WorkerGpuStatusResponse());
        public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerModelStatus>());
        public Task InstallModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task DeleteModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;
        public Task BuildEngineAsync(string modelId, int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.CompletedTask;
        public Task<WorkerBenchmarkResult> BenchmarkModelAsync(string modelId, string inputProfile = "720p", int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.FromResult(new WorkerBenchmarkResult());
        public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerBenchmarkResult>());
        public Task<WorkerJobManifest> SubmitBatchJobAsync(WorkerCreateJobRequest request, CancellationToken ct = default)
            => Task.FromResult(new WorkerJobManifest { JobId = request.JobId, OutputPath = request.OutputPath, State = "processing" });
        public Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken ct = default) => Task.FromResult(new List<WorkerJobManifest>());
        public Task<WorkerJobManifest?> GetBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> PauseBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<WorkerJobManifest?> ResumeBatchJobAsync(string jobId, CancellationToken ct = default) => Task.FromResult<WorkerJobManifest?>(null);
        public Task<bool> CancelBatchJobAsync(string jobId, bool deleteCache = false, CancellationToken ct = default) => Task.FromResult(true);
        public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(string videoPath, int numSamples = 8, CancellationToken ct = default)
            => Task.FromResult(new WorkerVisualClassificationResult { Classification = "live_action", AnimationProbability = 0.1 });

        public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(WorkerStartSessionRequest request, CancellationToken ct = default)
            => Task.FromResult(new WorkerRealtimeSessionInfo
            {
                SessionId = $"rt-{++_sessionSeq}",
                ModelId = request.ModelId,
                Backend = StubBackend,
                OutputWidth = request.TargetWidth ?? 1920,
                OutputHeight = request.TargetHeight,
                StartSeconds = request.StartSeconds,
                Fps = 23.98,
                AvgFps = StubAvgFps,
                LiveFps = StubLiveFps,
                FramesProcessed = StubLiveFps > 0 ? 48 : 0,
                WorkerName = StubWorkerName,
                WorkerUrl = StubWorkerUrl,
                State = "streaming"
            });

        public Task<WorkerRealtimeSessionInfo?> GetRealtimeSessionInfoAsync(string sessionId, CancellationToken ct = default)
            => Task.FromResult<WorkerRealtimeSessionInfo?>(new WorkerRealtimeSessionInfo
            {
                SessionId = sessionId,
                Backend = StubBackend,
                Fps = 23.98,
                AvgFps = StubAvgFps,
                LiveFps = StubLiveFps,
                FramesProcessed = StubLiveFps > 0 ? 96 : 0,
                WorkerName = StubWorkerName,
                WorkerUrl = StubWorkerUrl,
                State = "streaming"
            });

        public Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(string sessionId, double positionSeconds, CancellationToken ct = default)
            => Task.FromResult<WorkerRealtimeSessionInfo?>(new WorkerRealtimeSessionInfo
            {
                SessionId = sessionId,
                StartSeconds = positionSeconds,
                State = "streaming"
            });

        public Task<bool> StopRealtimeSessionAsync(string sessionId, CancellationToken ct = default) => Task.FromResult(true);

        public Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(string sessionId, string filename, CancellationToken ct = default)
            => Task.FromResult<WorkerStreamAsset?>(new WorkerStreamAsset
            {
                Content = "#EXTM3U\n"u8.ToArray(),
                ContentType = "application/vnd.apple.mpegurl"
            });

        public Task<WorkerPreviewResult> PreviewFrameAsync(WorkerPreviewRequest request, CancellationToken ct = default)
            => Task.FromResult(new WorkerPreviewResult
            {
                ModelId = request.ModelId,
                SourceWidth = 1280,
                SourceHeight = 720,
                OutputWidth = 1920,
                OutputHeight = request.TargetHeight,
                MimeType = "image/png",
                OriginalBase64 = "iVBORw0KGgo=",
                UpscaledBase64 = "iVBORw0KGgo=",
                InferenceMs = 12.5
            });
    }

    private class SimpleDispatchProxy : DispatchProxy
    {
        private Func<MethodInfo, object?[]?, object?> _handler = (_, _) => null;

        public static T Create<T>(Func<MethodInfo, object?[]?, object?> handler) where T : class
        {
            object proxy = Create<T, SimpleDispatchProxy>();
            ((SimpleDispatchProxy)proxy)._handler = handler;
            return (T)proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            ArgumentNullException.ThrowIfNull(targetMethod);
            return _handler(targetMethod, args);
        }
    }

    private (AIUpscaleController Controller, StubWorker Worker, JobManager JobManager, RealtimeSessionManager SessionManager) CreateHarness(
        Dictionary<Guid, BaseItem> items,
        Dictionary<Guid, User> users,
        PluginConfiguration? config = null)
    {
        config ??= new PluginConfiguration
        {
            RealtimeEnabled = true,
            MaxRealtimeSessions = 4,
            PreUpscaleAdminsOnly = false,
            WorkerUrl = "http://internal-worker:7865"
        };

        var worker = new StubWorker();
        var classifier = new ContentClassifier();
        var recommender = new ModelRecommender();
        var store = new JobStore(Path.Combine(_tempDir, $"jobs_{Guid.NewGuid():N}.db"));
        var jobManager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);
        var sessionManager = new RealtimeSessionManager(
            worker,
            classifier,
            recommender,
            () => config,
            NullLogger<RealtimeSessionManager>.Instance);
        var scanner = new MediaScanner(classifier, recommender);

        ILibraryManager libraryManager = SimpleDispatchProxy.Create<ILibraryManager>((method, args) =>
        {
            if (method.Name == nameof(ILibraryManager.GetItemById) && args?.Length == 1 && args[0] is Guid g)
            {
                return items.GetValueOrDefault(g);
            }

            return null;
        });

        IUserManager userManager = SimpleDispatchProxy.Create<IUserManager>((method, args) =>
        {
            if (method.Name == nameof(IUserManager.GetUserById) && args?.Length == 1 && args[0] is Guid g)
            {
                return users.GetValueOrDefault(g);
            }

            return null;
        });

        ISessionManager jellyfinSessions = SimpleDispatchProxy.Create<ISessionManager>((method, _) =>
        {
            if (method.Name == $"get_{nameof(ISessionManager.Sessions)}")
            {
                return Array.Empty<SessionInfo>();
            }

            return Task.CompletedTask;
        });

        ISubtitleEncoder subtitleEncoder = SimpleDispatchProxy.Create<ISubtitleEncoder>((_, _) =>
            Task.FromResult<Stream>(new MemoryStream("WEBVTT\n\n"u8.ToArray())));

        IServerApplicationHost appHost = SimpleDispatchProxy.Create<IServerApplicationHost>((_, _) =>
            "http://localhost:8096");

        var controller = new AIUpscaleController(
            worker,
            jobManager,
            sessionManager,
            classifier,
            recommender,
            scanner,
            libraryManager,
            userManager,
            jellyfinSessions,
            subtitleEncoder,
            appHost,
            NullLogger<AIUpscaleController>.Instance);

        return (controller, worker, jobManager, sessionManager);
    }

    private static void SetUser(ControllerBase controller, Guid userId, bool isAdmin, bool authenticated = true)
    {
        var claims = new List<Claim>();
        if (userId != Guid.Empty)
        {
            claims.Add(new Claim("Jellyfin-UserId", userId.ToString("N")));
        }

        if (isAdmin)
        {
            claims.Add(new Claim(ClaimTypes.Role, "Administrator"));
            claims.Add(new Claim("Jellyfin-IsAdministrator", "true"));
        }

        var identity = authenticated
            ? new ClaimsIdentity(claims, "JellyfinAuth")
            : new ClaimsIdentity();

        controller.ControllerContext = new ControllerContext
        {
            HttpContext = new DefaultHttpContext
            {
                User = new ClaimsPrincipal(identity)
            }
        };
    }

    private static User CreateTestUser(string name)
        => new(name, "DefaultAuth", "DefaultReset");

    [Fact]
    public void ScannerEndpoint_RequiresElevationPolicy()
    {
        MethodInfo? method = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.ScanMediaLibrary));
        Assert.NotNull(method);
        AuthorizeAttribute? auth = method!.GetCustomAttribute<AuthorizeAttribute>();
        Assert.NotNull(auth);
        Assert.Equal("RequiresElevation", auth!.Policy);
    }

    [Fact]
    public async Task StatusEndpoint_RedactsWorkerUrlAndErrorForNonAdmins()
    {
        User regular = CreateTestUser("alice");
        User admin = CreateTestUser("admin");
        var (controller, worker, _, _) = CreateHarness(
            [],
            new Dictionary<Guid, User> { [regular.Id] = regular, [admin.Id] = admin });
        worker.FailHealth = true;

        SetUser(controller, regular.Id, isAdmin: false);
        ActionResult<PluginStatusDto> nonAdminRes = await controller.GetStatus(CancellationToken.None);
        PluginStatusDto nonAdminDto = Assert.IsType<PluginStatusDto>(Assert.IsType<OkObjectResult>(nonAdminRes.Result).Value);
        Assert.Equal(string.Empty, nonAdminDto.WorkerUrl);
        Assert.Null(nonAdminDto.WorkerError);

        SetUser(controller, admin.Id, isAdmin: true);
        ActionResult<PluginStatusDto> adminRes = await controller.GetStatus(CancellationToken.None);
        PluginStatusDto adminDto = Assert.IsType<PluginStatusDto>(Assert.IsType<OkObjectResult>(adminRes.Result).Value);
        Assert.NotEmpty(adminDto.WorkerUrl);
        Assert.NotNull(adminDto.WorkerError);
    }

    [Fact]
    public async Task ParentalRestrictedItem_IsRejectedAcrossRecommendJobsBulkAndRealtimeEndpoints()
    {
        User adult = CreateTestUser("adult");
        User child = CreateTestUser("child");
        Guid restrictedId = Guid.NewGuid();
        var restrictedMovie = new TestMovie(restrictedId, "Restricted Film", "/media/adult/film.mkv", adult.Id);

        var (controller, _, _, _) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [restrictedId] = restrictedMovie },
            new Dictionary<Guid, User> { [adult.Id] = adult, [child.Id] = child });

        SetUser(controller, child.Id, isAdmin: false);

        // RecommendModel must return NotFound for hidden item
        ActionResult<ModelRecommendationResult> recRes = await controller.RecommendModel(restrictedId, "preupscale", false);
        Assert.IsType<NotFoundObjectResult>(recRes.Result);

        // CreateJob must return NotFound for hidden item
        ActionResult<UpscaleJob> createRes = await controller.CreateJob(
            new EnqueueJobRequest { ItemId = restrictedId, ModelId = "lanczos_2x" },
            CancellationToken.None);
        Assert.IsType<NotFoundObjectResult>(createRes.Result);

        // BulkEnqueueFromScanner must skip hidden item without leaking its title
        ActionResult<BulkEnqueueResultDto> bulkRes = await controller.BulkEnqueueFromScanner(
            new BulkEnqueueRequest { ItemIds = [restrictedId], ModelId = "lanczos_2x", TargetHeight = 1080 },
            CancellationToken.None);
        BulkEnqueueResultDto bulkDto = Assert.IsType<BulkEnqueueResultDto>(Assert.IsType<AcceptedResult>(bulkRes.Result).Value);
        Assert.Empty(bulkDto.Queued);
        SkippedScanItemDto skipped = Assert.Single(bulkDto.Skipped);
        Assert.DoesNotContain("Restricted Film", skipped.ItemName, StringComparison.OrdinalIgnoreCase);

        // StartRealtimeSession must return NotFound for hidden item
        ActionResult<StartRealtimeSessionResultDto> rtRes = await controller.StartRealtimeSession(
            new StartRealtimeUpscaleRequest { ItemId = restrictedId, ModelId = "lanczos_2x" },
            CancellationToken.None);
        Assert.IsType<NotFoundObjectResult>(rtRes.Result);

        // SwitchRealtimePlayback must return NotFound for hidden item
        ActionResult<SwitchPlaybackResultDto> switchRes = await controller.SwitchRealtimePlayback(
            new SwitchRealtimePlaybackRequest { ItemId = restrictedId, ModelId = "lanczos_2x" },
            CancellationToken.None);
        Assert.IsType<NotFoundObjectResult>(switchRes.Result);

        // Allowed adult user succeeds on RecommendModel
        SetUser(controller, adult.Id, isAdmin: false);
        ActionResult<ModelRecommendationResult> allowedRec = await controller.RecommendModel(restrictedId, "preupscale", false);
        Assert.IsType<OkObjectResult>(allowedRec.Result);
    }

    [Fact]
    public async Task JobsEndpoints_EnforcePerUserOwnershipPathRedactionAndJobIdValidation()
    {
        User alice = CreateTestUser("alice");
        User bob = CreateTestUser("bob");
        User admin = CreateTestUser("admin");
        Guid movieId = Guid.NewGuid();
        var movie = new TestMovie(movieId, "Shared Movie", "/media/movies/shared.mkv", alice.Id, bob.Id, admin.Id);

        var (controller, _, _, _) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [movieId] = movie },
            new Dictionary<Guid, User> { [alice.Id] = alice, [bob.Id] = bob, [admin.Id] = admin });

        // Alice creates a job; returned paths are redacted for non-admin
        SetUser(controller, alice.Id, isAdmin: false);
        ActionResult<UpscaleJob> created = await controller.CreateJob(
            new EnqueueJobRequest { ItemId = movieId, ModelId = "lanczos_2x", TargetHeight = 1080 },
            CancellationToken.None);
        UpscaleJob aliceJob = Assert.IsType<UpscaleJob>(Assert.IsType<AcceptedResult>(created.Result).Value);
        Assert.Equal(string.Empty, aliceJob.SourcePath);
        Assert.Equal(string.Empty, aliceJob.OutputPath);

        // Bob cannot list, view, pause, resume, retry, or cancel Alice's job
        SetUser(controller, bob.Id, isAdmin: false);
        List<UpscaleJob> bobList = Assert.IsType<List<UpscaleJob>>(Assert.IsType<OkObjectResult>(controller.GetJobs().Result).Value);
        Assert.Empty(bobList);
        Assert.IsType<ForbidResult>(controller.GetJob(aliceJob.Id).Result);
        Assert.IsType<ForbidResult>((await controller.PauseJob(aliceJob.Id, CancellationToken.None)).Result);
        Assert.IsType<ForbidResult>((await controller.ResumeJob(aliceJob.Id, true, CancellationToken.None)).Result);
        Assert.IsType<ForbidResult>((await controller.RetryJob(aliceJob.Id, true, CancellationToken.None)).Result);
        Assert.IsType<ForbidResult>(await controller.CancelJob(aliceJob.Id, false, CancellationToken.None));

        // Path-traversal jobId is rejected with 400 BadRequest
        Assert.IsType<BadRequestObjectResult>(controller.GetJob("../secret").Result);

        // Admin sees all jobs with full filesystem paths
        SetUser(controller, admin.Id, isAdmin: true);
        List<UpscaleJob> adminList = Assert.IsType<List<UpscaleJob>>(Assert.IsType<OkObjectResult>(controller.GetJobs().Result).Value);
        UpscaleJob adminView = Assert.Single(adminList);
        Assert.Equal("/media/movies/shared.mkv", adminView.SourcePath);
        Assert.NotEmpty(adminView.OutputPath);
    }

    [Fact]
    public async Task RealtimeSessionsAndStreams_EnforceOwnershipAndHideTokensInListResponses()
    {
        User alice = CreateTestUser("alice");
        User bob = CreateTestUser("bob");
        User admin = CreateTestUser("admin");
        Guid movieId = Guid.NewGuid();
        var movie = new TestMovie(movieId, "Anime Ep 1", "/media/anime/ep1.mkv", alice.Id, bob.Id, admin.Id);

        var (controller, _, _, sessionManager) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [movieId] = movie },
            new Dictionary<Guid, User> { [alice.Id] = alice, [bob.Id] = bob, [admin.Id] = admin });

        // Alice starts a real-time session and receives PlaylistUrl in direct start DTO
        SetUser(controller, alice.Id, isAdmin: false);
        ActionResult<StartRealtimeSessionResultDto> startRes = await controller.StartRealtimeSession(
            new StartRealtimeUpscaleRequest { ItemId = movieId, ModelId = "lanczos_2x", TargetHeight = 1080 },
            CancellationToken.None);
        StartRealtimeSessionResultDto startedDto = Assert.IsType<StartRealtimeSessionResultDto>(
            Assert.IsType<CreatedResult>(startRes.Result).Value);
        Assert.Contains("?st=", startedDto.PlaylistUrl, StringComparison.Ordinal);

        RealtimeSessionRecord stored = sessionManager.GetSession(startedDto.SessionId)!;
        string serializedRecord = JsonSerializer.Serialize(stored);
        Assert.DoesNotContain(stored.StreamToken, serializedRecord, StringComparison.Ordinal);
        Assert.DoesNotContain("StreamToken", serializedRecord, StringComparison.Ordinal);
        Assert.DoesNotContain("PlaylistUrl", serializedRecord, StringComparison.Ordinal);

        // Bob cannot list, seek, stop, or fetch stream/subtitles for Alice's session
        SetUser(controller, bob.Id, isAdmin: false);
        ActionResult<IReadOnlyList<RealtimeSessionRecord>> bobSessionsRes = await controller.GetRealtimeSessions(CancellationToken.None);
        IReadOnlyList<RealtimeSessionRecord> bobSessions = Assert.IsAssignableFrom<IReadOnlyList<RealtimeSessionRecord>>(
            Assert.IsType<OkObjectResult>(bobSessionsRes.Result).Value);
        Assert.Empty(bobSessions);
        Assert.IsType<ForbidResult>((await controller.SeekRealtimeSession(stored.SessionId, new SeekRealtimeRequest { PositionSeconds = 10 }, CancellationToken.None)).Result);
        Assert.IsType<ForbidResult>(await controller.StopRealtimeSession(stored.SessionId, CancellationToken.None));
        Assert.IsType<ForbidResult>(await controller.ProxyRealtimeStream(stored.SessionId, "index.m3u8", st: null));
        Assert.IsType<ForbidResult>(await controller.GetRealtimeSubtitles(stored.SessionId, 1, "ass", st: null));

        // Unauthenticated caller without token is rejected with 401
        SetUser(controller, Guid.Empty, isAdmin: false, authenticated: false);
        Assert.IsType<UnauthorizedResult>(await controller.ProxyRealtimeStream(stored.SessionId, "index.m3u8", st: null));
        Assert.IsType<UnauthorizedResult>(await controller.GetRealtimeSubtitles(stored.SessionId, 1, "ass", st: null));

        // Unauthenticated caller WITH valid stream token succeeds (e.g. JMP mpv)
        Assert.IsType<FileStreamResult>(await controller.ProxyRealtimeStream(stored.SessionId, "index.m3u8", st: stored.StreamToken));
        Assert.IsType<FileStreamResult>(await controller.GetRealtimeSubtitles(stored.SessionId, 1, "ass", st: stored.StreamToken));

        // Alice (owner) succeeds without token
        SetUser(controller, alice.Id, isAdmin: false);
        Assert.IsType<FileStreamResult>(await controller.ProxyRealtimeStream(stored.SessionId, "index.m3u8", st: null));

        // Admin succeeds without token and can stop the session
        SetUser(controller, admin.Id, isAdmin: true);
        Assert.IsType<FileStreamResult>(await controller.ProxyRealtimeStream(stored.SessionId, "index.m3u8", st: null));
        Assert.IsType<OkObjectResult>(await controller.StopRealtimeSession(stored.SessionId, CancellationToken.None));
    }

    [Fact]
    public void WorkersPoolEndpoint_RequiresElevationPolicy()
    {
        MethodInfo? method = typeof(AIUpscaleController).GetMethod(nameof(AIUpscaleController.GetWorkerPoolStatus));
        Assert.NotNull(method);
        AuthorizeAttribute? auth = method!.GetCustomAttribute<AuthorizeAttribute>();
        Assert.NotNull(auth);
        Assert.Equal("RequiresElevation", auth!.Policy);
    }

    [Fact]
    public async Task PreviewEndpoint_EnforcesItemVisibilityAndReturnsPreviewForAllowedUser()
    {
        User adult = CreateTestUser("adult");
        User child = CreateTestUser("child");
        Guid movieId = Guid.NewGuid();
        var restricted = new TestMovie(movieId, "Restricted Preview", "/media/adult/movie.mkv", adult.Id);

        var (controller, _, _, _) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [movieId] = restricted },
            new Dictionary<Guid, User> { [adult.Id] = adult, [child.Id] = child });

        SetUser(controller, child.Id, isAdmin: false);
        ActionResult<WorkerPreviewResult> denied = await controller.PreviewFrame(
            new PreviewFrameRequest { ItemId = movieId, ModelId = "lanczos_2x", TargetHeight = 1080 },
            CancellationToken.None);
        Assert.IsType<NotFoundObjectResult>(denied.Result);

        SetUser(controller, adult.Id, isAdmin: false);
        ActionResult<WorkerPreviewResult> allowed = await controller.PreviewFrame(
            new PreviewFrameRequest { ItemId = movieId, ModelId = "lanczos_2x", TargetHeight = 1080 },
            CancellationToken.None);
        WorkerPreviewResult dto = Assert.IsType<WorkerPreviewResult>(Assert.IsType<OkObjectResult>(allowed.Result).Value);
        Assert.Equal("lanczos_2x", dto.ModelId);
        Assert.Equal(1080, dto.OutputHeight);
    }

    [Fact]
    public async Task SwitchInPlaceAndFallbackSwitch_PreserveTimelineAndEnforceOwnership()
    {
        User alice = CreateTestUser("alice");
        User bob = CreateTestUser("bob");
        Guid movieId = Guid.NewGuid();
        var movie = new TestMovie(movieId, "Seamless Movie", "/media/movies/seamless.mkv", alice.Id, bob.Id)
        {
            RunTimeTicks = TimeSpan.FromMinutes(30).Ticks
        };

        var (controller, _, _, sessionManager) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [movieId] = movie },
            new Dictionary<Guid, User> { [alice.Id] = alice, [bob.Id] = bob });

        SetUser(controller, alice.Id, isAdmin: false);
        long startTicks = TimeSpan.FromMinutes(12).Ticks;
        ActionResult<SwitchPlaybackResultDto> switchRes = await controller.SwitchRealtimePlayback(
            new SwitchRealtimePlaybackRequest
            {
                ItemId = movieId,
                ModelId = "lanczos_2x",
                TargetHeight = 1080,
                PositionTicks = startTicks,
                PositionIsAbsolute = true,
                PreferInPlaceSwap = true,
                AudioPolicy = "none",
                SupportedCodecs = ["h264_nvenc"]
            },
            CancellationToken.None);

        SwitchPlaybackResultDto switchDto = Assert.IsType<SwitchPlaybackResultDto>(
            Assert.IsType<OkObjectResult>(switchRes.Result).Value);
        Assert.True(switchDto.InPlaceSwapReady);
        Assert.True(switchDto.VideoOnlyOverlay);
        Assert.False(switchDto.HasAudio);
        Assert.False(switchDto.SwitchedViaSession);
        Assert.Equal("h264_nvenc", switchDto.Codec);
        Assert.Equal(startTicks, switchDto.PositionTicks);
        Assert.Equal(720.0, switchDto.StartSeconds);
        Assert.Equal(movie.RunTimeTicks, switchDto.RunTimeTicks);
        Assert.Contains("?st=", switchDto.PlaylistUrl, StringComparison.Ordinal);

        RealtimeSessionRecord stored = sessionManager.GetSession(switchDto.SessionId)!;
        Assert.True(stored.UsesInPlacePlayer);
        Assert.Equal("none", stored.AudioPolicy);

        // Changing options mid-stream while in-place must NOT double-add StartSeconds
        long secondPos = TimeSpan.FromMinutes(15).Ticks;
        ActionResult<SwitchPlaybackResultDto> secondSwitch = await controller.SwitchRealtimePlayback(
            new SwitchRealtimePlaybackRequest
            {
                ItemId = movieId,
                ModelId = "lanczos_2x",
                TargetHeight = 1440,
                PositionTicks = secondPos,
                PositionIsAbsolute = true,
                PreferInPlaceSwap = true
            },
            CancellationToken.None);
        SwitchPlaybackResultDto secondDto = Assert.IsType<SwitchPlaybackResultDto>(
            Assert.IsType<OkObjectResult>(secondSwitch.Result).Value);
        Assert.Equal(secondPos, secondDto.PositionTicks);
        Assert.Equal(900.0, secondDto.StartSeconds);

        // Bob cannot trigger FallbackSwitch on Alice's active session
        SetUser(controller, bob.Id, isAdmin: false);
        ActionResult<SwitchPlaybackResultDto> bobFallback = await controller.FallbackSwitchRealtimePlayback(
            new FallbackSwitchRequest { ItemId = movieId, SessionId = secondDto.SessionId },
            CancellationToken.None);
        Assert.IsType<ForbidResult>(bobFallback.Result);

        // Alice can restore in-place without SendPlayCommand and without double-adding StartSeconds
        SetUser(controller, alice.Id, isAdmin: false);
        IActionResult restoreRes = await controller.RestoreOriginalPlayback(
            new RestorePlaybackRequest
            {
                ItemId = movieId,
                PositionTicks = TimeSpan.FromMinutes(18).Ticks,
                PositionIsAbsolute = true,
                SkipSessionCommand = true
            },
            CancellationToken.None);
        Assert.IsType<OkObjectResult>(restoreRes);
        Assert.Null(sessionManager.GetActiveSessionForItem(movieId, alice.Id));
    }

    [Fact]
    public async Task BeaconStop_Heartbeat_GoneAfterStop_ConflictWhenIdle_AndCommitSwitchQueuePreservation()
    {
        User alice = CreateTestUser("alice");
        User bob = CreateTestUser("bob");
        Guid movieId = Guid.NewGuid();
        Guid nextEpId = Guid.NewGuid();
        var movie = new TestMovie(movieId, "VOD Movie", "/media/movies/vod.mkv", alice.Id, bob.Id)
        {
            RunTimeTicks = TimeSpan.FromMinutes(30).Ticks
        };

        var (controller, _, _, sessionManager) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [movieId] = movie },
            new Dictionary<Guid, User> { [alice.Id] = alice, [bob.Id] = bob });

        // 1. SwitchRealtimePlayback with !PreferInPlaceSwap on visible item returns 409 Conflict when no active playback exists
        SetUser(controller, alice.Id, isAdmin: false);
        ActionResult<SwitchPlaybackResultDto> idleSwitch = await controller.SwitchRealtimePlayback(
            new SwitchRealtimePlaybackRequest
            {
                ItemId = movieId,
                ModelId = "lanczos_2x",
                TargetHeight = 1080,
                PreferInPlaceSwap = false
            },
            CancellationToken.None);
        Assert.IsType<ConflictObjectResult>(idleSwitch.Result);

        // 2. Start a session, verify Heartbeat & BeaconStop auth, and verify 410 Gone when stopped
        RealtimeSessionRecord rec = await sessionManager.StartSessionAsync(
            movieId,
            movie.Path,
            alice.Id,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest { ItemId = movieId, ModelId = "lanczos_2x" });

        // Unauthenticated without token is rejected with 401
        SetUser(controller, Guid.Empty, isAdmin: false, authenticated: false);
        Assert.IsType<UnauthorizedResult>(await controller.HeartbeatRealtimeSession(rec.SessionId, st: null, new HeartbeatRealtimeRequest { IsPaused = true }));
        Assert.IsType<UnauthorizedResult>(await controller.BeaconStopRealtimeSession(rec.SessionId, st: null));

        // Bob without token is forbidden
        SetUser(controller, bob.Id, isAdmin: false);
        Assert.IsType<ForbidResult>(await controller.HeartbeatRealtimeSession(rec.SessionId, st: null, new HeartbeatRealtimeRequest { IsPaused = true }));
        Assert.IsType<ForbidResult>(await controller.BeaconStopRealtimeSession(rec.SessionId, st: null));

        // Valid stream token succeeds on Heartbeat
        SetUser(controller, Guid.Empty, isAdmin: false, authenticated: false);
        Assert.IsType<OkObjectResult>(await controller.HeartbeatRealtimeSession(rec.SessionId, st: rec.StreamToken, new HeartbeatRealtimeRequest { IsPaused = true }));

        // Stopped record returns 410 Gone on ProxyRealtimeStream and HeartbeatRealtimeSession
        rec.State = RealtimeSessionState.Stopped;
        var goneStream = Assert.IsType<StatusCodeResult>(await controller.ProxyRealtimeStream(rec.SessionId, "index.m3u8", st: rec.StreamToken));
        Assert.Equal(StatusCodes.Status410Gone, goneStream.StatusCode);
        var goneHb = Assert.IsType<ObjectResult>(await controller.HeartbeatRealtimeSession(rec.SessionId, st: rec.StreamToken));
        Assert.Equal(StatusCodes.Status410Gone, goneHb.StatusCode);

        // BeaconStop succeeds with valid token and removes session
        Assert.IsType<OkObjectResult>(await controller.BeaconStopRealtimeSession(rec.SessionId, st: rec.StreamToken));
        Assert.Null(sessionManager.GetSession(rec.SessionId));

        // 3. CommitRealtimeSwitch preserves NowPlayingQueue and sets StartPositionTicks = absoluteTicks on VOD sessions
        PlayRequest? capturedPlay = null;
        var activeSession = new SessionInfo(null!, NullLogger.Instance)
        {
            Id = "jf-sess-1",
            UserId = alice.Id,
            DeviceId = "dev-jmp",
            Client = "Jellyfin Media Player",
            LastPlaybackCheckIn = DateTime.UtcNow,
            NowPlayingItem = new MediaBrowser.Model.Dto.BaseItemDto { Id = movieId, Name = "VOD Movie" },
            NowPlayingQueue =
            [
                new QueueItem { Id = movieId, PlaylistItemId = "q0" },
                new QueueItem { Id = nextEpId, PlaylistItemId = "q1" }
            ],
            PlayState = new PlayerStateInfo { PositionTicks = TimeSpan.FromMinutes(10).Ticks }
        };

        ISessionManager fakeSessions = SimpleDispatchProxy.Create<ISessionManager>((method, args) =>
        {
            if (method.Name == $"get_{nameof(ISessionManager.Sessions)}")
            {
                return new[] { activeSession };
            }
            if (method.Name == nameof(ISessionManager.SendPlayCommand) && args?.Length >= 3 && args[2] is PlayRequest pr)
            {
                capturedPlay = pr;
                return Task.CompletedTask;
            }
            return Task.CompletedTask;
        });

        var worker2 = new StubWorker();
        var config2 = new PluginConfiguration { RealtimeEnabled = true, MaxRealtimeSessions = 4, WorkerUrl = "http://internal-worker:7865" };
        var mgr2 = new RealtimeSessionManager(worker2, new ContentClassifier(), new ModelRecommender(), () => config2, NullLogger<RealtimeSessionManager>.Instance);
        var ctrl2 = new AIUpscaleController(
            worker2,
            new JobManager(new JobStore(Path.Combine(_tempDir, $"jobs_{Guid.NewGuid():N}.db")), worker2, () => config2, (_, _) => Task.CompletedTask, NullLogger<JobManager>.Instance),
            mgr2,
            new ContentClassifier(),
            new ModelRecommender(),
            new MediaScanner(new ContentClassifier(), new ModelRecommender()),
            SimpleDispatchProxy.Create<ILibraryManager>((m, a) => m.Name == nameof(ILibraryManager.GetItemById) && a?.Length == 1 && a[0] is Guid g && g == movieId ? movie : null),
            SimpleDispatchProxy.Create<IUserManager>((m, a) => m.Name == nameof(IUserManager.GetUserById) && a?.Length == 1 && a[0] is Guid g && g == alice.Id ? alice : null),
            fakeSessions,
            SimpleDispatchProxy.Create<ISubtitleEncoder>((_, _) => Task.FromResult<Stream>(new MemoryStream())),
            SimpleDispatchProxy.Create<IServerApplicationHost>((_, _) => "http://localhost:8096"),
            NullLogger<AIUpscaleController>.Instance);
        SetUser(ctrl2, alice.Id, isAdmin: false);

        long absTicks = TimeSpan.FromMinutes(10).Ticks;
        RealtimeSessionRecord vodRec = await mgr2.StartSessionAsync(
            movieId,
            movie.Path,
            alice.Id,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = movieId,
                ModelId = "lanczos_2x",
                DeviceId = "dev-jmp",
                PositionTicks = absTicks,
                RunTimeTicks = movie.RunTimeTicks!.Value,
                Mode = RealtimeSessionMode.SessionSwitch
            });
        // Mark as VOD timeline via reflection only if init-only (or test via StubWorker returning VodTimeline=true)
        Assert.NotNull(vodRec);

        ActionResult<SwitchPlaybackResultDto> commitRes = await ctrl2.CommitRealtimeSwitch(
            new CommitSwitchRequest { ItemId = movieId, DeviceId = "dev-jmp", SessionId = vodRec.SessionId, PositionTicks = absTicks },
            CancellationToken.None);
        SwitchPlaybackResultDto commitDto = Assert.IsType<SwitchPlaybackResultDto>(Assert.IsType<OkObjectResult>(commitRes.Result).Value);
        Assert.True(commitDto.SwitchedViaSession);
        Assert.NotNull(capturedPlay);
        Assert.Equal([movieId, nextEpId], capturedPlay!.ItemIds);
        Assert.Equal(0, capturedPlay.StartIndex);
        Assert.Equal(vodRec.UsesVodTimeline ? absTicks : 0L, capturedPlay.StartPositionTicks);
    }

    [Fact]
    public async Task RealtimeWorkersAndPlaybackCurrent_ExposeLiveServiceFpsAndRedactInternalUrlsForNonAdmins()
    {
        Guid movieId = Guid.NewGuid();
        var alice = new User("alice", "default", "default");
        var admin = new User("admin", "default", "default");
        var movie = new TestMovie(movieId, "Anime Show", "/media/anime.mkv", alice.Id, admin.Id)
        {
            RunTimeTicks = TimeSpan.FromMinutes(24).Ticks
        };

        var activeSession = new SessionInfo(null!, NullLogger.Instance)
        {
            Id = "jf-sess-fps",
            UserId = alice.Id,
            DeviceId = "dev-web",
            Client = "Jellyfin Web",
            LastPlaybackCheckIn = DateTime.UtcNow,
            NowPlayingItem = new MediaBrowser.Model.Dto.BaseItemDto { Id = movieId, Name = "Anime Show" },
            PlayState = new PlayerStateInfo { PositionTicks = TimeSpan.FromMinutes(5).Ticks }
        };

        ISessionManager fakeSessions = SimpleDispatchProxy.Create<ISessionManager>((method, _) =>
        {
            if (method.Name == $"get_{nameof(ISessionManager.Sessions)}")
            {
                return new[] { activeSession };
            }

            return Task.CompletedTask;
        });

        var worker = new StubWorker
        {
            StubLiveFps = 48.6,
            StubAvgFps = 45.2,
            StubBackend = "tensorrt",
            StubWorkerName = "GPU Node 1",
            StubWorkerUrl = "http://10.0.0.50:7865"
        };
        var config = new PluginConfiguration
        {
            RealtimeEnabled = true,
            MaxRealtimeSessions = 4,
            WorkerUrl = "http://10.0.0.50:7865",
            PreferredRealtimeWorkerUrl = "http://10.0.0.50:7865",
            Workers =
            [
                new WorkerNodeConfig { Name = "GPU Node 1", Url = "http://10.0.0.50:7865", AllowRealtime = true, AllowBatch = true, Enabled = true },
                new WorkerNodeConfig { Name = "Batch Box", Url = "http://10.0.0.51:7865", AllowRealtime = false, AllowBatch = true, Enabled = true }
            ]
        };
        var httpClientFactory = SimpleDispatchProxy.Create<IHttpClientFactory>((_, _) =>
            new HttpClient(new StubStatusHttpHandler()));
        var poolRouter = new WorkerPoolRouter(httpClientFactory, () => config, NullLogger<WorkerPoolRouter>.Instance);
        var sessionMgr = new RealtimeSessionManager(worker, new ContentClassifier(), new ModelRecommender(), () => config, NullLogger<RealtimeSessionManager>.Instance);
        var ctrl = new AIUpscaleController(
            worker,
            new JobManager(new JobStore(Path.Combine(_tempDir, $"jobs_fps_{Guid.NewGuid():N}.db")), worker, () => config, (_, _) => Task.CompletedTask, NullLogger<JobManager>.Instance),
            sessionMgr,
            new ContentClassifier(),
            new ModelRecommender(),
            new MediaScanner(new ContentClassifier(), new ModelRecommender()),
            SimpleDispatchProxy.Create<ILibraryManager>((m, a) => m.Name == nameof(ILibraryManager.GetItemById) && a?.Length == 1 && a[0] is Guid g && g == movieId ? movie : null),
            SimpleDispatchProxy.Create<IUserManager>((m, a) =>
            {
                if (m.Name == nameof(IUserManager.GetUserById) && a?.Length == 1 && a[0] is Guid g)
                {
                    if (g == alice.Id) return alice;
                    if (g == admin.Id) return admin;
                }

                return null;
            }),
            fakeSessions,
            SimpleDispatchProxy.Create<ISubtitleEncoder>((_, _) => Task.FromResult<Stream>(new MemoryStream())),
            SimpleDispatchProxy.Create<IServerApplicationHost>((_, _) => "http://localhost:8096"),
            NullLogger<AIUpscaleController>.Instance,
            poolRouter);

        RealtimeSessionRecord started = await sessionMgr.StartSessionAsync(
            movieId,
            movie.Path,
            alice.Id,
            new ContentMetadataSnapshot(),
            new SourceVideoMetrics { Width = 1280, Height = 720, Fps = 23.98 },
            new StartRealtimeUpscaleRequest
            {
                ItemId = movieId,
                ModelId = "lanczos_2x",
                DeviceId = "dev-web",
                TargetHeight = 1080,
                UsesInPlacePlayer = true,
                Mode = RealtimeSessionMode.WebOverlay
            });

        // Non-admin Playback/Current receives live ServiceFps and opaque WorkerId without leaking internal WorkerUrl
        SetUser(ctrl, alice.Id, isAdmin: false);
        ActionResult<CurrentPlaybackStateDto> pbRes = await ctrl.GetCurrentPlayback("dev-web", CancellationToken.None);
        CurrentPlaybackStateDto pbDto = Assert.IsType<CurrentPlaybackStateDto>(Assert.IsType<OkObjectResult>(pbRes.Result).Value);
        Assert.True(pbDto.IsAiUpscaleActive);
        Assert.Equal(48.6, pbDto.ServiceFps);
        Assert.Equal(45.2, pbDto.AvgFps);
        Assert.Equal(23.98, pbDto.SourceFps);
        Assert.Equal("tensorrt", pbDto.ActiveBackend);
        Assert.Equal("GPU Node 1", pbDto.WorkerName);
        Assert.False(string.IsNullOrWhiteSpace(pbDto.WorkerId));
        Assert.NotNull(pbDto.ActiveRealtimeSession);
        Assert.Null(pbDto.ActiveRealtimeSession!.WorkerUrl);

        // Non-admin GET /AIUpscale/Realtime/Workers returns ONLY RT-capable worker with opaque WorkerId + empty Url
        ActionResult<List<RealtimeWorkerOptionDto>> rtWorkersUserRes = await ctrl.GetRealtimeWorkers(movieId, "dev-web", refresh: true, CancellationToken.None);
        List<RealtimeWorkerOptionDto> rtWorkersUser = Assert.IsType<List<RealtimeWorkerOptionDto>>(Assert.IsType<OkObjectResult>(rtWorkersUserRes.Result).Value);
        Assert.Single(rtWorkersUser);
        Assert.Equal("GPU Node 1", rtWorkersUser[0].Name);
        Assert.True(rtWorkersUser[0].Available);
        Assert.True(rtWorkersUser[0].IsDefault);
        Assert.True(rtWorkersUser[0].IsActiveForCurrentItem);
        Assert.Equal(string.Empty, rtWorkersUser[0].Url);
        Assert.StartsWith("w_", rtWorkersUser[0].WorkerId, StringComparison.Ordinal);

        // Admin GET /AIUpscale/Realtime/Workers includes Url
        SetUser(ctrl, admin.Id, isAdmin: true);
        ActionResult<List<RealtimeWorkerOptionDto>> rtWorkersAdminRes = await ctrl.GetRealtimeWorkers(movieId, "dev-web", refresh: false, CancellationToken.None);
        List<RealtimeWorkerOptionDto> rtWorkersAdmin = Assert.IsType<List<RealtimeWorkerOptionDto>>(Assert.IsType<OkObjectResult>(rtWorkersAdminRes.Result).Value);
        Assert.Single(rtWorkersAdmin);
        Assert.Equal("http://10.0.0.50:7865", rtWorkersAdmin[0].Url);

        // Heartbeat response includes live serviceFps
        worker.StubLiveFps = 53.1;
        OkObjectResult hbOk = Assert.IsType<OkObjectResult>(
            await ctrl.HeartbeatRealtimeSession(started.SessionId, st: started.StreamToken, new HeartbeatRealtimeRequest { IsPaused = false }, CancellationToken.None));
        string hbJson = JsonSerializer.Serialize(hbOk.Value);
        Assert.Contains("53.1", hbJson, StringComparison.Ordinal);
    }

    [Fact]
    public async Task CompletedJobsEndpoints_EnforceOwnershipAndRejectNonCompletedRemoval()
    {
        User alice = CreateTestUser("alice");
        User bob = CreateTestUser("bob");
        User admin = CreateTestUser("admin");
        Guid movieId = Guid.NewGuid();
        var movie = new TestMovie(movieId, "Shared Movie", "/media/movies/shared.mkv", alice.Id, bob.Id, admin.Id);

        var (controller, _, jobManager, _) = CreateHarness(
            new Dictionary<Guid, BaseItem> { [movieId] = movie },
            new Dictionary<Guid, User> { [alice.Id] = alice, [bob.Id] = bob, [admin.Id] = admin });

        UpscaleJob aliceQueued = jobManager.EnqueueJob(movieId, "Alice Queued", "/media/movies/shared.mkv", alice.Id, new EnqueueJobRequest());
        UpscaleJob aliceDone = jobManager.EnqueueJob(movieId, "Alice Done", "/media/movies/shared.mkv", alice.Id, new EnqueueJobRequest());
        UpscaleJob bobDone = jobManager.EnqueueJob(movieId, "Bob Done", "/media/movies/shared.mkv", bob.Id, new EnqueueJobRequest());

        await jobManager.ApplyWorkerEventAsync(new WorkerEventMessage { Event = "job_completed", JobId = aliceDone.Id, State = "completed" });
        await jobManager.ApplyWorkerEventAsync(new WorkerEventMessage { Event = "job_completed", JobId = bobDone.Id, State = "completed" });

        // Bob cannot remove Alice's completed job
        SetUser(controller, bob.Id, isAdmin: false);
        Assert.IsType<ForbidResult>(await controller.RemoveCompletedJob(aliceDone.Id, CancellationToken.None));

        // Alice cannot remove her own non-completed job via Completed endpoint
        SetUser(controller, alice.Id, isAdmin: false);
        Assert.IsType<BadRequestObjectResult>(await controller.RemoveCompletedJob(aliceQueued.Id, CancellationToken.None));

        // Alice can remove her own completed job
        Assert.IsType<OkObjectResult>(await controller.RemoveCompletedJob(aliceDone.Id, CancellationToken.None));
        Assert.Null(jobManager.GetJob(aliceDone.Id));
        Assert.NotNull(jobManager.GetJob(bobDone.Id));

        // Admin can clear remaining completed jobs across all users without touching queued jobs
        SetUser(controller, admin.Id, isAdmin: true);
        Assert.IsType<OkObjectResult>(await controller.ClearCompletedJobs(CancellationToken.None));
        Assert.Null(jobManager.GetJob(bobDone.Id));
        Assert.NotNull(jobManager.GetJob(aliceQueued.Id));
    }

    private sealed class StubStatusHttpHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string path = request.RequestUri?.AbsolutePath ?? string.Empty;
            string json = path == "/gpu"
                ? """{"runtime_tier":"modern","gpus":[{"index":0,"name":"NVIDIA RTX 4090","uuid":"gpu-0","compute_major":8,"compute_minor":9,"architecture":"Ada","required_runtime_tier":"modern","tier_compatible":true,"total_vram_mb":24576,"free_vram_mb":20000,"recommended_precision":"fp16","nvenc_codecs":["h264_nvenc","hevc_nvenc"]}],"warnings":[]}"""
                : """{"status":"ok","version":"0.2.1","runtime_tier":"modern"}""";
            return Task.FromResult(new HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent(json, System.Text.Encoding.UTF8, "application/json")
            });
        }
    }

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
