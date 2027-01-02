using Jellyfin.Plugin.AIUpscale.Configuration;
using Jellyfin.Plugin.AIUpscale.Jobs;
using Jellyfin.Plugin.AIUpscale.Worker;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Jellyfin.Plugin.AIUpscale.Tests;

public class JobManagerTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"aiupscale_jm_{Guid.NewGuid():N}");

    private sealed class FakeWorkerClient : IWorkerClient
    {
        public bool Healthy { get; set; } = true;
        public Dictionary<string, WorkerJobManifest> Jobs { get; } = [];
        public List<WorkerCreateJobRequest> SubmittedRequests { get; } = [];

        public Task<WorkerHealthResponse> GetHealthAsync(CancellationToken ct = default)
            => Task.FromResult(new WorkerHealthResponse { Status = Healthy ? "ok" : "error", RuntimeTier = "modern", Port = 7865 });

        public Task<bool> IsHealthyAsync(CancellationToken ct = default) => Task.FromResult(Healthy);

        public Task<WorkerGpuStatusResponse> GetGpuStatusAsync(bool probeEncoders = false, CancellationToken ct = default)
            => Task.FromResult(new WorkerGpuStatusResponse());

        public Task<List<WorkerModelStatus>> GetModelsAsync(CancellationToken ct = default)
            => Task.FromResult(new List<WorkerModelStatus>());

        public Task InstallModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;

        public Task DeleteModelAsync(string modelId, CancellationToken ct = default) => Task.CompletedTask;

        public Task BuildEngineAsync(string modelId, int gpuIndex = 0, string precision = "auto", CancellationToken ct = default) => Task.CompletedTask;

        public Task<WorkerBenchmarkResult> BenchmarkModelAsync(string modelId, string inputProfile = "720p", int gpuIndex = 0, string precision = "auto", CancellationToken ct = default)
            => Task.FromResult(new WorkerBenchmarkResult { ModelId = modelId, Fps = 60 });

        public Task<List<WorkerBenchmarkResult>> GetBenchmarksAsync(CancellationToken ct = default)
            => Task.FromResult(new List<WorkerBenchmarkResult>());

        public Task<WorkerJobManifest> SubmitBatchJobAsync(WorkerCreateJobRequest request, CancellationToken ct = default)
        {
            SubmittedRequests.Add(request);
            Jobs.TryGetValue(request.JobId, out WorkerJobManifest? existing);
            var manifest = new WorkerJobManifest
            {
                JobId = request.JobId,
                OutputPath = request.OutputPath,
                State = request.StageOnly && !request.AutoStart ? "staged" : "processing",
                ProgressPercent = existing?.ProgressPercent ?? 0.0,
                Chunks = existing?.Chunks ?? []
            };
            Jobs[request.JobId] = manifest;
            return Task.FromResult(manifest);
        }

        public Task<List<WorkerJobManifest>> GetBatchJobsAsync(CancellationToken ct = default)
            => Task.FromResult(Jobs.Values.ToList());

        public Task<WorkerJobManifest?> GetBatchJobAsync(string jobId, CancellationToken ct = default)
            => Task.FromResult(Jobs.GetValueOrDefault(jobId));

        public Task<WorkerJobManifest?> PauseBatchJobAsync(string jobId, CancellationToken ct = default)
        {
            if (Jobs.TryGetValue(jobId, out WorkerJobManifest? j))
            {
                j.State = "paused";
                return Task.FromResult<WorkerJobManifest?>(j);
            }

            return Task.FromResult<WorkerJobManifest?>(null);
        }

        public Task<WorkerJobManifest?> ResumeBatchJobAsync(string jobId, CancellationToken ct = default)
        {
            if (Jobs.TryGetValue(jobId, out WorkerJobManifest? j))
            {
                j.State = "processing";
                return Task.FromResult<WorkerJobManifest?>(j);
            }

            return Task.FromResult<WorkerJobManifest?>(null);
        }

        public Task<bool> CancelBatchJobAsync(string jobId, bool deleteCache = false, CancellationToken ct = default)
            => Task.FromResult(Jobs.Remove(jobId));

        public Task<WorkerVisualClassificationResult> ClassifyVisualAsync(string videoPath, int numSamples = 8, CancellationToken ct = default)
            => Task.FromResult(new WorkerVisualClassificationResult { Classification = "uncertain", AnimationProbability = 0.5 });

        public Task<WorkerRealtimeSessionInfo> StartRealtimeSessionAsync(WorkerStartSessionRequest request, CancellationToken ct = default)
            => Task.FromResult(new WorkerRealtimeSessionInfo { SessionId = "rt-1", ModelId = request.ModelId, OutputWidth = request.TargetWidth ?? 1920, OutputHeight = request.TargetHeight, State = "streaming" });

        public Task<WorkerRealtimeSessionInfo?> SeekRealtimeSessionAsync(string sessionId, double positionSeconds, CancellationToken ct = default)
            => Task.FromResult<WorkerRealtimeSessionInfo?>(new WorkerRealtimeSessionInfo { SessionId = sessionId, StartSeconds = positionSeconds, State = "streaming" });

        public Task<bool> StopRealtimeSessionAsync(string sessionId, CancellationToken ct = default)
            => Task.FromResult(true);

        public Task<WorkerStreamAsset?> GetRealtimeStreamAssetAsync(string sessionId, string filename, CancellationToken ct = default)
            => Task.FromResult<WorkerStreamAsset?>(null);
    }

    [Fact]
    public void Permissions_EnforceAdminsOnlyAndAllowList()
    {
        Guid allowedUser = Guid.NewGuid();
        Guid deniedUser = Guid.NewGuid();
        var config = new PluginConfiguration
        {
            PreUpscaleAdminsOnly = true,
            AllowedUserIds = [allowedUser]
        };

        var store = new JobStore(Path.Combine(_tempDir, "perm.db"));
        var manager = new JobManager(
            store,
            new FakeWorkerClient(),
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        Assert.True(manager.CanUserPreUpscale(deniedUser, isAdministrator: true));
        Assert.True(manager.CanUserPreUpscale(allowedUser, isAdministrator: false));
        Assert.False(manager.CanUserPreUpscale(deniedUser, isAdministrator: false));

        config.PreUpscaleAdminsOnly = false;
        Assert.True(manager.CanUserPreUpscale(deniedUser, isAdministrator: false));
    }

    [Fact]
    public async Task Reconcile_DispatchesRespectingConcurrencyAndRefreshesLibraryOnCompletion()
    {
        string dbPath = Path.Combine(_tempDir, "reconcile.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 1, PrefetchNextBatchJobs = false };
        List<Guid> refreshedItems = [];

        var manager = new JobManager(
            store,
            worker,
            () => config,
            (itemId, _) =>
            {
                refreshedItems.Add(itemId);
                return Task.CompletedTask;
            },
            NullLogger<JobManager>.Instance);

        Guid item1 = Guid.NewGuid();
        Guid item2 = Guid.NewGuid();
        UpscaleJob job1 = manager.EnqueueJob(item1, "Episode 1", "/media/ep1.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080 });
        UpscaleJob job2 = manager.EnqueueJob(item2, "Episode 2", "/media/ep2.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080 });

        await manager.ReconcileAndDispatchAsync();

        // Only 1 job dispatched due to MaxConcurrentJobs = 1
        Assert.Single(worker.SubmittedRequests);
        Assert.Equal(job1.Id, worker.SubmittedRequests[0].JobId);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(job1.Id)!.State);
        Assert.Equal(UpscaleJobState.Queued, manager.GetJob(job2.Id)!.State);

        // Simulate job 1 completing on the worker
        worker.Jobs[job1.Id].State = "completed";
        worker.Jobs[job1.Id].ProgressPercent = 100.0;

        await manager.ReconcileAndDispatchAsync();

        Assert.Equal(UpscaleJobState.Completed, manager.GetJob(job1.Id)!.State);
        Assert.True(manager.GetJob(job1.Id)!.LibraryRefreshed);
        Assert.Contains(item1, refreshedItems);

        // And job 2 is automatically dispatched now that slot freed up
        Assert.Equal(2, worker.SubmittedRequests.Count);
        Assert.Equal(job2.Id, worker.SubmittedRequests[1].JobId);
    }

    [Fact]
    public async Task ApplyWorkerEventAsync_UpdatesProgressRefreshesItemAndDispatchesNextJobImmediately()
    {
        string dbPath = Path.Combine(_tempDir, "ws_events.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 1, PrefetchNextBatchJobs = false };
        List<Guid> refreshedItems = [];

        var manager = new JobManager(
            store,
            worker,
            () => config,
            (itemId, _) =>
            {
                refreshedItems.Add(itemId);
                return Task.CompletedTask;
            },
            NullLogger<JobManager>.Instance);

        Guid item1 = Guid.NewGuid();
        Guid item2 = Guid.NewGuid();
        UpscaleJob job1 = manager.EnqueueJob(item1, "Ep 1", "/media/ep1.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080 });
        UpscaleJob job2 = manager.EnqueueJob(item2, "Ep 2", "/media/ep2.mkv", Guid.NewGuid(), new EnqueueJobRequest { TargetHeight = 1080 });

        await manager.ReconcileAndDispatchAsync();
        Assert.Single(worker.SubmittedRequests);

        // Chunk progress event updates SQLite immediately
        bool appliedChunk = await manager.ApplyWorkerEventAsync(new WorkerEventMessage
        {
            Event = "chunk_completed",
            JobId = job1.Id,
            State = "processing",
            ProgressPercent = 50.0,
            CompletedChunks = 2,
            TotalChunks = 4,
            AvgFps = 48.5,
            EtaSeconds = 12.0
        });
        Assert.True(appliedChunk);
        UpscaleJob mid = manager.GetJob(job1.Id)!;
        Assert.Equal(50.0, mid.ProgressPercent);
        Assert.Equal(2, mid.CompletedChunks);
        Assert.Equal(4, mid.TotalChunks);

        // Completion event marks completed, triggers targeted refresh, and dispatches job 2 immediately
        worker.Jobs[job1.Id].State = "completed";
        worker.Jobs[job1.Id].ProgressPercent = 100.0;

        bool appliedDone = await manager.ApplyWorkerEventAsync(new WorkerEventMessage
        {
            Event = "job_completed",
            JobId = job1.Id,
            State = "completed",
            ProgressPercent = 100.0,
            CompletedChunks = 4,
            TotalChunks = 4
        });
        Assert.True(appliedDone);

        UpscaleJob done = manager.GetJob(job1.Id)!;
        Assert.Equal(UpscaleJobState.Completed, done.State);
        Assert.True(done.LibraryRefreshed);
        Assert.Contains(item1, refreshedItems);
        Assert.Equal(2, worker.SubmittedRequests.Count);
        Assert.Equal(job2.Id, worker.SubmittedRequests[1].JobId);
    }

    [Fact]
    public async Task BatchScheduleWindow_DefersScheduledJobsOutsideWindowWhileAllowingManualRunNow()
    {
        string dbPath = Path.Combine(_tempDir, "schedule.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration
        {
            MaxConcurrentJobs = 4,
            BatchScheduleWindow = new BatchScheduleWindow
            {
                Enabled = true,
                StartHour = 23,
                EndHour = 6
            }
        };

        // Daytime (14:00) is outside overnight 23:00..06:00 window
        DateTime fakeLocalNow = new(2026, 6, 1, 14, 0, 0);
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance,
            localNowProvider: () => fakeLocalNow);

        UpscaleJob scheduledJob = manager.EnqueueJob(
            Guid.NewGuid(),
            "Watch Rule Episode",
            "/media/watch_ep.mkv",
            Guid.Empty,
            new EnqueueJobRequest { TargetHeight = 1080, BypassScheduleWindow = false });

        UpscaleJob manualJob = manager.EnqueueJob(
            Guid.NewGuid(),
            "Manual Run Now Movie",
            "/media/manual_movie.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest { TargetHeight = 1080, BypassScheduleWindow = true });

        await manager.ReconcileAndDispatchAsync();

        // Only the manual "Run Now" job runs during daytime; scheduled watch-rule job stays queued
        Assert.Single(worker.SubmittedRequests);
        Assert.Equal(manualJob.Id, worker.SubmittedRequests[0].JobId);
        Assert.Equal(UpscaleJobState.Queued, manager.GetJob(scheduledJob.Id)!.State);

        // Once server clock enters overnight window (02:00), scheduled job dispatches
        fakeLocalNow = new DateTime(2026, 6, 2, 2, 0, 0);
        await manager.ReconcileAndDispatchAsync();

        Assert.Equal(2, worker.SubmittedRequests.Count);
        Assert.Equal(scheduledJob.Id, worker.SubmittedRequests[1].JobId);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(scheduledJob.Id)!.State);
    }

    [Fact]
    public async Task ClearFailedAndCancelledJobsAsync_RemovesOnlyFailedAndCancelledWithUserScoping()
    {
        string dbPath = Path.Combine(_tempDir, "clear_queue.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 4 };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        Guid userA = Guid.NewGuid();
        Guid userB = Guid.NewGuid();

        UpscaleJob failedA = manager.EnqueueJob(Guid.NewGuid(), "Failed A", "/media/fa.mkv", userA, new EnqueueJobRequest());
        UpscaleJob cancelledA = manager.EnqueueJob(Guid.NewGuid(), "Cancelled A", "/media/ca.mkv", userA, new EnqueueJobRequest());
        UpscaleJob queuedA = manager.EnqueueJob(Guid.NewGuid(), "Queued A", "/media/qa.mkv", userA, new EnqueueJobRequest());
        UpscaleJob completedA = manager.EnqueueJob(Guid.NewGuid(), "Completed A", "/media/done.mkv", userA, new EnqueueJobRequest());
        UpscaleJob failedB = manager.EnqueueJob(Guid.NewGuid(), "Failed B", "/media/fb.mkv", userB, new EnqueueJobRequest());

        failedA.State = UpscaleJobState.Failed;
        cancelledA.State = UpscaleJobState.Cancelled;
        completedA.State = UpscaleJobState.Completed;
        failedB.State = UpscaleJobState.Failed;
        store.Upsert(failedA);
        store.Upsert(cancelledA);
        store.Upsert(completedA);
        store.Upsert(failedB);

        // Non-admin userA clears only their own Failed + Cancelled jobs
        int removedA = await manager.ClearFailedAndCancelledJobsAsync(onlyForUserId: userA);
        Assert.Equal(2, removedA);
        Assert.Null(manager.GetJob(failedA.Id));
        Assert.Null(manager.GetJob(cancelledA.Id));
        Assert.NotNull(manager.GetJob(queuedA.Id));
        Assert.NotNull(manager.GetJob(completedA.Id));
        Assert.NotNull(manager.GetJob(failedB.Id));

        // Admin clears remaining Failed/Cancelled jobs across all users without touching Queued/Completed
        int removedAll = await manager.ClearFailedAndCancelledJobsAsync();
        Assert.Equal(1, removedAll);
        Assert.Null(manager.GetJob(failedB.Id));
        Assert.Equal(2, manager.GetJobs().Count);
    }

    [Fact]
    public async Task CancelAllActiveJobsAsync_StopsAllActiveAndQueuedJobsWithoutTouchingCompleted()
    {
        string dbPath = Path.Combine(_tempDir, "stop_all.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 4 };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        Guid userA = Guid.NewGuid();
        Guid userB = Guid.NewGuid();

        UpscaleJob runningA = manager.EnqueueJob(Guid.NewGuid(), "Running A", "/media/ra.mkv", userA, new EnqueueJobRequest());
        UpscaleJob queuedA = manager.EnqueueJob(Guid.NewGuid(), "Queued A", "/media/qa.mkv", userA, new EnqueueJobRequest());
        UpscaleJob pausedA = manager.EnqueueJob(Guid.NewGuid(), "Paused A", "/media/pa.mkv", userA, new EnqueueJobRequest());
        UpscaleJob completedA = manager.EnqueueJob(Guid.NewGuid(), "Completed A", "/media/ca.mkv", userA, new EnqueueJobRequest());
        UpscaleJob runningB = manager.EnqueueJob(Guid.NewGuid(), "Running B", "/media/rb.mkv", userB, new EnqueueJobRequest());

        runningA.State = UpscaleJobState.Processing;
        pausedA.State = UpscaleJobState.Paused;
        completedA.State = UpscaleJobState.Completed;
        runningB.State = UpscaleJobState.Processing;
        store.Upsert(runningA);
        store.Upsert(pausedA);
        store.Upsert(completedA);
        store.Upsert(runningB);

        // Non-admin userA stops only their own non-terminal jobs
        int stoppedA = await manager.CancelAllActiveJobsAsync(onlyForUserId: userA);
        Assert.Equal(3, stoppedA);
        Assert.Equal(UpscaleJobState.Cancelled, manager.GetJob(runningA.Id)!.State);
        Assert.Equal(UpscaleJobState.Cancelled, manager.GetJob(queuedA.Id)!.State);
        Assert.Equal(UpscaleJobState.Cancelled, manager.GetJob(pausedA.Id)!.State);
        Assert.Equal(UpscaleJobState.Completed, manager.GetJob(completedA.Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(runningB.Id)!.State);

        // Admin stops remaining active jobs across all users
        int stoppedRest = await manager.CancelAllActiveJobsAsync();
        Assert.Equal(1, stoppedRest);
        Assert.Equal(UpscaleJobState.Cancelled, manager.GetJob(runningB.Id)!.State);
        Assert.Equal(UpscaleJobState.Completed, manager.GetJob(completedA.Id)!.State);
    }

    [Fact]
    public async Task ResumeJobAndResumeAll_ResumesCancelledJobsWithUpdatedOptionsAndHonorsConcurrency()
    {
        string dbPath = Path.Combine(_tempDir, "resume_cancelled.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration
        {
            MaxConcurrentJobs = 4,
            PrefetchNextBatchJobs = false,
            DefaultTargetHeight = 1080,
            DefaultCodec = "hevc_nvenc",
            DefaultCq = 20
        };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        Guid userA = Guid.NewGuid();
        UpscaleJob job1 = manager.EnqueueJob(Guid.NewGuid(), "Ep 1", "/media/ep1.mkv", userA, new EnqueueJobRequest { ModelId = "4x_animesharp", TargetHeight = 1080 });
        UpscaleJob job2 = manager.EnqueueJob(Guid.NewGuid(), "Ep 2", "/media/ep2.mkv", userA, new EnqueueJobRequest { ModelId = "4x_animesharp", TargetHeight = 1080 });
        UpscaleJob doneJob = manager.EnqueueJob(Guid.NewGuid(), "Ep 0", "/media/ep0.mkv", userA, new EnqueueJobRequest { ModelId = "4x_animesharp", TargetHeight = 1080 });
        doneJob.State = UpscaleJobState.Completed;
        store.Upsert(doneJob);

        // Simulate both jobs having been cancelled on both Jellyfin and the worker
        job1.State = UpscaleJobState.Cancelled;
        job2.State = UpscaleJobState.Cancelled;
        store.Upsert(job1);
        store.Upsert(job2);
        worker.Jobs[job1.Id] = new WorkerJobManifest { JobId = job1.Id, State = "cancelled" };
        worker.Jobs[job2.Id] = new WorkerJobManifest { JobId = job2.Id, State = "cancelled" };

        // User changes settings (MaxConcurrentJobs = 1, 1440p, CQ 18, 2x model) and clicks Resume All!
        config.MaxConcurrentJobs = 1;
        config.DefaultTargetHeight = 1440;
        config.DefaultCq = 18;

        int resumed = await manager.ResumeAllJobsAsync(
            applyCurrentOptions: true,
            modelResolver: (_j, _ct) => Task.FromResult<string?>("2x_hfa2k_span"));

        Assert.Equal(2, resumed);
        // Only 1 job dispatched due to new MaxConcurrentJobs = 1!
        Assert.Single(worker.SubmittedRequests);
        Assert.Equal("2x_hfa2k_span", worker.SubmittedRequests[0].Settings.ModelId);
        Assert.Equal(1440, worker.SubmittedRequests[0].Settings.TargetHeight);
        Assert.Equal(18, worker.SubmittedRequests[0].Settings.Cq);

        UpscaleJob updated1 = manager.GetJob(job1.Id)!;
        UpscaleJob updated2 = manager.GetJob(job2.Id)!;
        Assert.Equal(UpscaleJobState.Processing, updated1.State);
        Assert.Equal("2x_hfa2k_span", updated1.ModelId);
        Assert.Equal(1440, updated1.TargetHeight);
        // Second job stays Queued (NOT clobbered back to Cancelled by stale workerMap!)
        Assert.Equal(UpscaleJobState.Queued, updated2.State);
        Assert.Equal("2x_hfa2k_span", updated2.ModelId);
        Assert.Equal(UpscaleJobState.Completed, manager.GetJob(doneJob.Id)!.State);
    }

    [Fact]
    public async Task PauseAndResume_PreservesExactSavedSettingsAndProgressEvenAfterGlobalConfigChanges()
    {
        string dbPath = Path.Combine(_tempDir, "preserve_settings.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration
        {
            MaxConcurrentJobs = 2,
            DefaultTargetHeight = 1080,
            DefaultCodec = "hevc_nvenc",
            DefaultCq = 20,
            Precision = "fp16",
            ChunkSeconds = 45,
            AllowCpuEncodeFallback = false,
            TrashFolderName = ".custom-trash",
            TrashRetentionDays = 14,
            OutputMode = OutputMode.AlongsideAsVersion
        };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        UpscaleJob job = manager.EnqueueJob(
            Guid.NewGuid(),
            "Rebel Spirit / The Southern Lights",
            "/media/korra_s02e01.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest
            {
                ModelId = "3x_realcugan_conservative",
                TargetHeight = 2160,
                Codec = "hevc_nvenc",
                Cq = 18,
                Precision = "fp16",
                Deinterlace = "off",
                BitDepth = "10"
            });

        await manager.ReconcileAndDispatchAsync();
        Assert.Single(worker.SubmittedRequests);

        // Simulate 12 of 58 chunks completed before user pauses to update worker/plugin
        worker.Jobs[job.Id].Chunks = Enumerable.Range(0, 58)
            .Select(i => new WorkerChunkSpec { Index = i, Status = i < 12 ? "done" : "pending" })
            .ToList();
        worker.Jobs[job.Id].ProgressPercent = 20.69;
        await manager.ReconcileAndDispatchAsync();

        await manager.PauseJobAsync(job.Id);
        UpscaleJob paused = manager.GetJob(job.Id)!;
        Assert.Equal(UpscaleJobState.Paused, paused.State);
        Assert.Equal(12, paused.CompletedChunks);
        Assert.Equal(58, paused.TotalChunks);

        // User changes global defaults while paused (different model, resolution, codec, CQ, trash, fallback)
        config.DefaultTargetHeight = 1080;
        config.DefaultCodec = "h264_nvenc";
        config.DefaultCq = 26;
        config.Precision = "fp32";
        config.ChunkSeconds = 90;
        config.AllowCpuEncodeFallback = true;
        config.TrashFolderName = ".other-trash";
        config.TrashRetentionDays = 3;

        // Default Resume (and ResumeAll) MUST preserve EVERY saved setting and chunk progress!
        UpscaleJob resumed = (await manager.ResumeJobAsync(job.Id))!;
        Assert.Equal("3x_realcugan_conservative", resumed.ModelId);
        Assert.Equal(2160, resumed.TargetHeight);
        Assert.Equal("hevc_nvenc", resumed.Codec);
        Assert.Equal(18, resumed.Cq);
        Assert.Equal("fp16", resumed.Precision);
        Assert.Equal("off", resumed.Deinterlace);
        Assert.Equal("10", resumed.BitDepth);
        Assert.Equal(45, resumed.ChunkSeconds);
        Assert.False(resumed.AllowCpuFallback);
        Assert.Equal(".custom-trash", resumed.TrashFolderName);
        Assert.Equal(14, resumed.TrashRetentionDays);
        Assert.Equal(12, resumed.CompletedChunks);
        Assert.Equal(58, resumed.TotalChunks);

        // Verify the re-dispatched worker request matches the exact original settings_hash inputs
        WorkerCreateJobRequest reDispatched = worker.SubmittedRequests[^1];
        Assert.Equal("3x_realcugan_conservative", reDispatched.Settings.ModelId);
        Assert.Equal(2160, reDispatched.Settings.TargetHeight);
        Assert.Equal("hevc_nvenc", reDispatched.Settings.Codec);
        Assert.Equal(18, reDispatched.Settings.Cq);
        Assert.Equal("fp16", reDispatched.Settings.Precision);
        Assert.Equal(45, reDispatched.Settings.ChunkSeconds);
        Assert.False(reDispatched.Settings.AllowCpuFallback);
        Assert.Equal(".custom-trash", reDispatched.Settings.TrashFolderName);
        Assert.Equal(14, reDispatched.Settings.TrashRetentionDays);

        // Also verify ResumeAllJobsAsync defaults to preserving saved settings
        await manager.PauseJobAsync(job.Id);
        int resumedAll = await manager.ResumeAllJobsAsync();
        Assert.Equal(1, resumedAll);
        UpscaleJob afterAll = manager.GetJob(job.Id)!;
        Assert.Equal("3x_realcugan_conservative", afterAll.ModelId);
        Assert.Equal(2160, afterAll.TargetHeight);
        Assert.Equal(18, afterAll.Cq);
    }

    [Fact]
    public async Task ResumeFromWorkerCacheAsync_RestoresOrphanedCacheWithExactSettingsAndPinsWorker()
    {
        string dbPath = Path.Combine(_tempDir, "resume_cache.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 2 };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        var cacheEntry = new WorkerCacheEntry
        {
            JobId = "443ba2d1947d45d688793b1fabc1bc55",
            WorkerName = "PC (RTX 3080)",
            WorkerUrl = "http://192.168.0.50:7865",
            SourcePath = "/mnt/tank/shows/korra_s02e01.mkv",
            OutputPath = "/mnt/tank/shows/korra_s02e01 - AI 2160p.mkv",
            JellyfinSourcePath = "/media/shows/korra_s02e01.mkv",
            JellyfinOutputPath = "/media/shows/korra_s02e01 - AI 2160p.mkv",
            SourceExists = true,
            State = "interrupted",
            CompletedChunks = 24,
            TotalChunks = 58,
            ProgressPercent = 41.38,
            CacheSizeBytes = 512_000_000,
            IsRunning = false,
            Resumable = true,
            Settings = new WorkerJobSettings
            {
                ModelId = "3x_realcugan_conservative",
                Backend = "auto",
                Precision = "fp16",
                TargetHeight = 2160,
                Codec = "hevc_nvenc",
                Cq = 19,
                Preset = "p5",
                ChunkSeconds = 45,
                AllowCpuFallback = false,
                GpuIndex = 0,
                Deinterlace = "off",
                BitDepth = "10",
                ReplaceOriginal = false,
                TrashFolderName = ".aiupscale-trash",
                TrashRetentionDays = 7
            }
        };

        Guid itemId = Guid.NewGuid();
        UpscaleJob restored = await manager.ResumeFromWorkerCacheAsync(
            cacheEntry,
            itemId,
            "Rebel Spirit / The Southern Lights",
            Guid.NewGuid());

        Assert.Equal("443ba2d1947d45d688793b1fabc1bc55", restored.Id);
        Assert.Equal(itemId, restored.ItemId);
        Assert.Equal("3x_realcugan_conservative", restored.ModelId);
        Assert.Equal(2160, restored.TargetHeight);
        Assert.Equal("hevc_nvenc", restored.Codec);
        Assert.Equal(19, restored.Cq);
        Assert.Equal("p5", restored.Preset);
        Assert.Equal("fp16", restored.Precision);
        Assert.Equal("off", restored.Deinterlace);
        Assert.Equal("10", restored.BitDepth);
        Assert.False(restored.AllowCpuFallback);
        Assert.Equal("http://192.168.0.50:7865", restored.PreferredWorkerUrl);
        Assert.Equal("PC (RTX 3080)", restored.PreferredWorkerName);
        Assert.Single(worker.SubmittedRequests);
        Assert.Equal("443ba2d1947d45d688793b1fabc1bc55", worker.SubmittedRequests[0].JobId);
        Assert.Equal("3x_realcugan_conservative", worker.SubmittedRequests[0].Settings.ModelId);
        Assert.Equal(2160, worker.SubmittedRequests[0].Settings.TargetHeight);
    }

    [Fact]
    public async Task ClearCompletedJobsAsync_RemovesOnlyCompletedWithUserScoping()
    {
        string dbPath = Path.Combine(_tempDir, "clear_completed.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 4 };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        Guid userA = Guid.NewGuid();
        Guid userB = Guid.NewGuid();

        UpscaleJob doneA = manager.EnqueueJob(Guid.NewGuid(), "Done A", "/media/da.mkv", userA, new EnqueueJobRequest());
        UpscaleJob queuedA = manager.EnqueueJob(Guid.NewGuid(), "Queued A", "/media/qa.mkv", userA, new EnqueueJobRequest());
        UpscaleJob failedA = manager.EnqueueJob(Guid.NewGuid(), "Failed A", "/media/fa.mkv", userA, new EnqueueJobRequest());
        UpscaleJob doneB = manager.EnqueueJob(Guid.NewGuid(), "Done B", "/media/db.mkv", userB, new EnqueueJobRequest());

        doneA.State = UpscaleJobState.Completed;
        doneA.CompletedAtUtc = DateTime.UtcNow;
        failedA.State = UpscaleJobState.Failed;
        doneB.State = UpscaleJobState.Completed;
        doneB.CompletedAtUtc = DateTime.UtcNow;
        store.Upsert(doneA);
        store.Upsert(failedA);
        store.Upsert(doneB);

        // Non-admin userA clears only their own Completed jobs
        int removedA = await manager.ClearCompletedJobsAsync(onlyForUserId: userA);
        Assert.Equal(1, removedA);
        Assert.Null(manager.GetJob(doneA.Id));
        Assert.NotNull(manager.GetJob(queuedA.Id));
        Assert.NotNull(manager.GetJob(failedA.Id));
        Assert.NotNull(manager.GetJob(doneB.Id));

        // Admin clears remaining Completed jobs without touching Queued/Failed
        int removedAll = await manager.ClearCompletedJobsAsync();
        Assert.Equal(1, removedAll);
        Assert.Null(manager.GetJob(doneB.Id));
        Assert.Equal(2, manager.GetJobs().Count);
    }

    [Fact]
    public async Task RemoveCompletedJobAsync_DeletesCompletedAndRejectsNonCompleted()
    {
        string dbPath = Path.Combine(_tempDir, "remove_completed.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 4 };
        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        UpscaleJob queued = manager.EnqueueJob(Guid.NewGuid(), "Still Queued", "/media/q.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob done = manager.EnqueueJob(Guid.NewGuid(), "Finished", "/media/d.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        done.State = UpscaleJobState.Completed;
        done.CompletedAtUtc = DateTime.UtcNow;
        store.Upsert(done);

        await Assert.ThrowsAsync<InvalidOperationException>(() => manager.RemoveCompletedJobAsync(queued.Id));
        Assert.NotNull(manager.GetJob(queued.Id));

        bool removed = await manager.RemoveCompletedJobAsync(done.Id);
        Assert.True(removed);
        Assert.Null(manager.GetJob(done.Id));
        Assert.False(await manager.RemoveCompletedJobAsync("nonexistent-job"));
    }

    [Fact]
    public async Task Reconcile_TransfersQueuedJobToCompletedWhenWorkerAlreadyCompleted()
    {
        string dbPath = Path.Combine(_tempDir, "already_completed_worker.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration { MaxConcurrentJobs = 2 };
        List<Guid> refreshed = [];

        var manager = new JobManager(
            store,
            worker,
            () => config,
            (itemId, _) =>
            {
                refreshed.Add(itemId);
                return Task.CompletedTask;
            },
            NullLogger<JobManager>.Instance);

        Guid itemId = Guid.NewGuid();
        UpscaleJob job = manager.EnqueueJob(
            itemId,
            "Already Done Episode",
            "/media/done_ep.mkv",
            Guid.NewGuid(),
            new EnqueueJobRequest { TargetHeight = 1080, PreferredWorkerUrl = "http://worker-b:7865" });

        // Worker A already finished this job ID earlier
        worker.Jobs[job.Id] = new WorkerJobManifest
        {
            JobId = job.Id,
            OutputPath = job.OutputPath,
            State = "completed",
            ProgressPercent = 99.5,
            AvgFps = 42.3,
            WorkerName = "Worker A",
            WorkerUrl = "http://worker-a:7865"
        };

        await manager.ReconcileAndDispatchAsync();

        UpscaleJob synced = manager.GetJob(job.Id)!;
        Assert.Equal(UpscaleJobState.Completed, synced.State);
        Assert.Equal(100.0, synced.ProgressPercent);
        Assert.Equal(0.0, synced.EtaSeconds);
        Assert.NotNull(synced.CompletedAtUtc);
        Assert.True(synced.LibraryRefreshed);
        Assert.Contains(itemId, refreshed);
        Assert.Empty(worker.SubmittedRequests);
    }

    [Fact]
    public async Task Reconcile_PrefetchesDoubleBatchSizeAndPromotesStagedJobImmediatelyOnMuxing()
    {
        string dbPath = Path.Combine(_tempDir, "mux_prefetch.db");
        var store = new JobStore(dbPath);
        var worker = new FakeWorkerClient();
        var config = new PluginConfiguration
        {
            MaxConcurrentJobs = 2,
            PrefetchNextBatchJobs = true
        };

        var manager = new JobManager(
            store,
            worker,
            () => config,
            (_, _) => Task.CompletedTask,
            NullLogger<JobManager>.Instance);

        UpscaleJob j1 = manager.EnqueueJob(Guid.NewGuid(), "Ep 1", "/media/ep1.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j2 = manager.EnqueueJob(Guid.NewGuid(), "Ep 2", "/media/ep2.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j3 = manager.EnqueueJob(Guid.NewGuid(), "Ep 3", "/media/ep3.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j4 = manager.EnqueueJob(Guid.NewGuid(), "Ep 4", "/media/ep4.mkv", Guid.NewGuid(), new EnqueueJobRequest());
        UpscaleJob j5 = manager.EnqueueJob(Guid.NewGuid(), "Ep 5", "/media/ep5.mkv", Guid.NewGuid(), new EnqueueJobRequest());

        await manager.ReconcileAndDispatchAsync();

        // Batch size = 2 -> 2 actively processing + 2 pre-staged = 4 pulled (2x batch size), 5th remains queued
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(j1.Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(j2.Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(j3.Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(j4.Id)!.State);
        Assert.Equal(UpscaleJobState.Queued, manager.GetJob(j5.Id)!.State);
        Assert.Equal(2, worker.SubmittedRequests.Count(r => r.AutoStart && !r.StageOnly));
        Assert.Equal(2, worker.SubmittedRequests.Count(r => !r.AutoStart && r.StageOnly));

        // Job 1 finishes GPU upscaling and moves into Muxing -> GPU slot opens immediately!
        worker.Jobs[j1.Id].State = "muxing";
        bool appliedMux = await manager.ApplyWorkerEventAsync(new WorkerEventMessage
        {
            Event = "job_muxing",
            JobId = j1.Id,
            State = "muxing",
            ProgressPercent = 99.0
        });
        Assert.True(appliedMux);

        // Job 1 is still muxing, Job 3 immediately promoted from Staged -> Processing, and Job 5 staged ahead!
        Assert.Equal(UpscaleJobState.Muxing, manager.GetJob(j1.Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(j2.Id)!.State);
        Assert.Equal(UpscaleJobState.Processing, manager.GetJob(j3.Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(j4.Id)!.State);
        Assert.Equal(UpscaleJobState.Staged, manager.GetJob(j5.Id)!.State);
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
