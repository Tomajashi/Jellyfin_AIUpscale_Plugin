using Jellyfin.Plugin.AIUpscale.Configuration;
using Microsoft.Data.Sqlite;

namespace Jellyfin.Plugin.AIUpscale.Jobs;

/// <summary>
/// Thread-safe SQLite store persisting pre-upscaling jobs across Jellyfin server restarts.
/// </summary>
public sealed class JobStore
{
    private readonly string _connectionString;
    private readonly object _lock = new();
    private bool _initialized;

    /// <summary>
    /// Initializes a new instance of the <see cref="JobStore"/> class backed by <paramref name="databasePath"/>.
    /// </summary>
    public JobStore(string databasePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(databasePath);
        DatabasePath = databasePath;
        var builder = new SqliteConnectionStringBuilder
        {
            DataSource = databasePath,
            Mode = SqliteOpenMode.ReadWriteCreate,
            Cache = SqliteCacheMode.Shared
        };
        _connectionString = builder.ToString();
    }

    public string DatabasePath { get; }

    private SqliteConnection OpenConnection()
    {
        string? dir = Path.GetDirectoryName(DatabasePath);
        if (!string.IsNullOrWhiteSpace(dir))
        {
            Directory.CreateDirectory(dir);
        }

        var conn = new SqliteConnection(_connectionString);
        conn.Open();

        if (!_initialized)
        {
            EnsureSchema(conn);
            _initialized = true;
        }

        return conn;
    }

    private static void EnsureSchema(SqliteConnection conn)
    {
        using SqliteCommand cmd = conn.CreateCommand();
        cmd.CommandText = """
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS upscale_jobs (
                id TEXT PRIMARY KEY,
                item_id TEXT NOT NULL,
                item_name TEXT NOT NULL,
                requested_by_user_id TEXT NOT NULL,
                source_path TEXT NOT NULL,
                output_path TEXT NOT NULL,
                model_id TEXT NOT NULL,
                backend TEXT NOT NULL,
                precision TEXT NOT NULL,
                target_height INTEGER NOT NULL,
                target_width INTEGER NULL,
                codec TEXT NOT NULL,
                cq INTEGER NOT NULL,
                preset TEXT NOT NULL,
                chunk_seconds INTEGER NOT NULL,
                gpu_index INTEGER NOT NULL,
                deinterlace TEXT NOT NULL DEFAULT 'auto',
                bit_depth TEXT NOT NULL DEFAULT 'auto',
                allow_cpu_fallback INTEGER NOT NULL DEFAULT 1,
                output_mode INTEGER NOT NULL DEFAULT 0,
                replace_original INTEGER NOT NULL DEFAULT 0,
                trash_folder_name TEXT NOT NULL DEFAULT '.aiupscale-trash',
                trash_retention_days INTEGER NOT NULL DEFAULT 7,
                bypass_schedule_window INTEGER NOT NULL DEFAULT 1,
                state INTEGER NOT NULL,
                progress_percent REAL NOT NULL,
                completed_chunks INTEGER NOT NULL,
                total_chunks INTEGER NOT NULL,
                avg_fps REAL NOT NULL,
                eta_seconds REAL NULL,
                active_backend TEXT NULL,
                active_device TEXT NULL,
                active_precision TEXT NULL,
                active_encoder TEXT NULL,
                backend_warning TEXT NULL,
                error TEXT NULL,
                worker_name TEXT NULL,
                worker_url TEXT NULL,
                preferred_worker_name TEXT NULL,
                preferred_worker_url TEXT NULL,
                library_refreshed INTEGER NOT NULL,
                cache_cleaned INTEGER NOT NULL DEFAULT 0,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                completed_at_utc TEXT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_upscale_jobs_state ON upscale_jobs(state);
            CREATE INDEX IF NOT EXISTS idx_upscale_jobs_item ON upscale_jobs(item_id);
            """;
        cmd.ExecuteNonQuery();
        EnsureMigrations(conn);
    }

    private static void EnsureMigrations(SqliteConnection conn)
    {
        var existingColumns = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        using (SqliteCommand pragma = conn.CreateCommand())
        {
            pragma.CommandText = "PRAGMA table_info(upscale_jobs);";
            using SqliteDataReader reader = pragma.ExecuteReader();
            while (reader.Read())
            {
                existingColumns.Add(reader.GetString(1));
            }
        }

        if (!existingColumns.Contains("cache_cleaned"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN cache_cleaned INTEGER NOT NULL DEFAULT 0;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("deinterlace"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN deinterlace TEXT NOT NULL DEFAULT 'auto';";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("bit_depth"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN bit_depth TEXT NOT NULL DEFAULT 'auto';";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("replace_original"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN replace_original INTEGER NOT NULL DEFAULT 0;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("bypass_schedule_window"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN bypass_schedule_window INTEGER NOT NULL DEFAULT 1;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("worker_name"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN worker_name TEXT NULL;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("worker_url"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN worker_url TEXT NULL;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("preferred_worker_name"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN preferred_worker_name TEXT NULL;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("preferred_worker_url"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN preferred_worker_url TEXT NULL;";
            alter.ExecuteNonQuery();
        }

        foreach (string col in new[] { "active_backend", "active_device", "active_precision", "active_encoder", "backend_warning" })
        {
            if (!existingColumns.Contains(col))
            {
                using SqliteCommand alter = conn.CreateCommand();
                alter.CommandText = $"ALTER TABLE upscale_jobs ADD COLUMN {col} TEXT NULL;";
                alter.ExecuteNonQuery();
            }
        }

        if (!existingColumns.Contains("allow_cpu_fallback"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN allow_cpu_fallback INTEGER NOT NULL DEFAULT 1;";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("output_mode"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN output_mode INTEGER NOT NULL DEFAULT 0;";
            alter.ExecuteNonQuery();
            using SqliteCommand backfill = conn.CreateCommand();
            backfill.CommandText = $"UPDATE upscale_jobs SET output_mode = {(int)OutputMode.ReplaceOriginalWithTrash} WHERE replace_original != 0;";
            backfill.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("trash_folder_name"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN trash_folder_name TEXT NOT NULL DEFAULT '.aiupscale-trash';";
            alter.ExecuteNonQuery();
        }

        if (!existingColumns.Contains("trash_retention_days"))
        {
            using SqliteCommand alter = conn.CreateCommand();
            alter.CommandText = "ALTER TABLE upscale_jobs ADD COLUMN trash_retention_days INTEGER NOT NULL DEFAULT 7;";
            alter.ExecuteNonQuery();
        }
    }

    public void Upsert(UpscaleJob job)
    {
        job.UpdatedAtUtc = DateTime.UtcNow;
        lock (_lock)
        {
            using SqliteConnection conn = OpenConnection();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = """
                INSERT INTO upscale_jobs (
                    id, item_id, item_name, requested_by_user_id, source_path, output_path,
                    model_id, backend, precision, target_height, target_width, codec, cq, preset,
                    chunk_seconds, gpu_index, deinterlace, bit_depth, allow_cpu_fallback, output_mode, replace_original, trash_folder_name, trash_retention_days, bypass_schedule_window,
                    state, progress_percent, completed_chunks, total_chunks,
                    avg_fps, eta_seconds, active_backend, active_device, active_precision, active_encoder, backend_warning, error, worker_name, worker_url, preferred_worker_name, preferred_worker_url, library_refreshed, cache_cleaned, created_at_utc, updated_at_utc, completed_at_utc
                ) VALUES (
                    $id, $item_id, $item_name, $requested_by_user_id, $source_path, $output_path,
                    $model_id, $backend, $precision, $target_height, $target_width, $codec, $cq, $preset,
                    $chunk_seconds, $gpu_index, $deinterlace, $bit_depth, $allow_cpu_fallback, $output_mode, $replace_original, $trash_folder_name, $trash_retention_days, $bypass_schedule_window,
                    $state, $progress_percent, $completed_chunks, $total_chunks,
                    $avg_fps, $eta_seconds, $active_backend, $active_device, $active_precision, $active_encoder, $backend_warning, $error, $worker_name, $worker_url, $preferred_worker_name, $preferred_worker_url, $library_refreshed, $cache_cleaned, $created_at_utc, $updated_at_utc, $completed_at_utc
                )
                ON CONFLICT(id) DO UPDATE SET
                    item_id = excluded.item_id,
                    item_name = excluded.item_name,
                    source_path = excluded.source_path,
                    output_path = excluded.output_path,
                    model_id = excluded.model_id,
                    backend = excluded.backend,
                    precision = excluded.precision,
                    target_height = excluded.target_height,
                    target_width = excluded.target_width,
                    codec = excluded.codec,
                    cq = excluded.cq,
                    preset = excluded.preset,
                    chunk_seconds = excluded.chunk_seconds,
                    gpu_index = excluded.gpu_index,
                    deinterlace = excluded.deinterlace,
                    bit_depth = excluded.bit_depth,
                    allow_cpu_fallback = excluded.allow_cpu_fallback,
                    output_mode = excluded.output_mode,
                    replace_original = excluded.replace_original,
                    trash_folder_name = excluded.trash_folder_name,
                    trash_retention_days = excluded.trash_retention_days,
                    bypass_schedule_window = excluded.bypass_schedule_window,
                    state = excluded.state,
                    progress_percent = excluded.progress_percent,
                    completed_chunks = excluded.completed_chunks,
                    total_chunks = excluded.total_chunks,
                    avg_fps = excluded.avg_fps,
                    eta_seconds = excluded.eta_seconds,
                    active_backend = excluded.active_backend,
                    active_device = excluded.active_device,
                    active_precision = excluded.active_precision,
                    active_encoder = excluded.active_encoder,
                    backend_warning = excluded.backend_warning,
                    error = excluded.error,
                    worker_name = excluded.worker_name,
                    worker_url = excluded.worker_url,
                    preferred_worker_name = excluded.preferred_worker_name,
                    preferred_worker_url = excluded.preferred_worker_url,
                    library_refreshed = excluded.library_refreshed,
                    cache_cleaned = excluded.cache_cleaned,
                    updated_at_utc = excluded.updated_at_utc,
                    completed_at_utc = excluded.completed_at_utc;
                """;
            BindJobParameters(cmd, job);
            cmd.ExecuteNonQuery();
        }
    }

    public UpscaleJob? GetById(string jobId)
    {
        lock (_lock)
        {
            using SqliteConnection conn = OpenConnection();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = "SELECT * FROM upscale_jobs WHERE id = $id;";
            cmd.Parameters.AddWithValue("$id", jobId);

            using SqliteDataReader reader = cmd.ExecuteReader();
            return reader.Read() ? ReadJob(reader) : null;
        }
    }

    public List<UpscaleJob> GetAll()
    {
        lock (_lock)
        {
            using SqliteConnection conn = OpenConnection();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = "SELECT * FROM upscale_jobs ORDER BY created_at_utc ASC;";
            using SqliteDataReader reader = cmd.ExecuteReader();
            var list = new List<UpscaleJob>();
            while (reader.Read())
            {
                list.Add(ReadJob(reader));
            }

            return list;
        }
    }

    public bool Delete(string jobId)
    {
        lock (_lock)
        {
            using SqliteConnection conn = OpenConnection();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = "DELETE FROM upscale_jobs WHERE id = $id;";
            cmd.Parameters.AddWithValue("$id", jobId);
            return cmd.ExecuteNonQuery() > 0;
        }
    }

    /// <summary>
    /// Marks an expired job's worker chunk cache as cleaned so daily cleanup does not re-delete it.
    /// </summary>
    public bool MarkCacheCleaned(string jobId)
    {
        lock (_lock)
        {
            using SqliteConnection conn = OpenConnection();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = "UPDATE upscale_jobs SET cache_cleaned = 1, updated_at_utc = $now WHERE id = $id;";
            cmd.Parameters.AddWithValue("$id", jobId);
            cmd.Parameters.AddWithValue("$now", DateTime.UtcNow.ToString("O"));
            return cmd.ExecuteNonQuery() > 0;
        }
    }

    /// <summary>
    /// Prunes old terminal job rows whose completion/update timestamp is at or before <paramref name="cutoffUtc"/>.
    /// </summary>
    public int PruneTerminalJobsOlderThan(DateTime cutoffUtc)
    {
        lock (_lock)
        {
            using SqliteConnection conn = OpenConnection();
            using SqliteCommand cmd = conn.CreateCommand();
            cmd.CommandText = """
                DELETE FROM upscale_jobs
                WHERE state IN ($completed, $failed, $cancelled)
                  AND cache_cleaned = 1
                  AND COALESCE(completed_at_utc, updated_at_utc) <= $cutoff;
                """;
            cmd.Parameters.AddWithValue("$completed", (int)UpscaleJobState.Completed);
            cmd.Parameters.AddWithValue("$failed", (int)UpscaleJobState.Failed);
            cmd.Parameters.AddWithValue("$cancelled", (int)UpscaleJobState.Cancelled);
            cmd.Parameters.AddWithValue("$cutoff", cutoffUtc.ToUniversalTime().ToString("O"));
            return cmd.ExecuteNonQuery();
        }
    }

    private static void BindJobParameters(SqliteCommand cmd, UpscaleJob job)
    {
        cmd.Parameters.AddWithValue("$id", job.Id);
        cmd.Parameters.AddWithValue("$item_id", job.ItemId.ToString("D"));
        cmd.Parameters.AddWithValue("$item_name", job.ItemName);
        cmd.Parameters.AddWithValue("$requested_by_user_id", job.RequestedByUserId.ToString("D"));
        cmd.Parameters.AddWithValue("$source_path", job.SourcePath);
        cmd.Parameters.AddWithValue("$output_path", job.OutputPath);
        cmd.Parameters.AddWithValue("$model_id", job.ModelId);
        cmd.Parameters.AddWithValue("$backend", job.Backend);
        cmd.Parameters.AddWithValue("$precision", job.Precision);
        cmd.Parameters.AddWithValue("$target_height", job.TargetHeight);
        cmd.Parameters.AddWithValue("$target_width", (object?)job.TargetWidth ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$codec", job.Codec);
        cmd.Parameters.AddWithValue("$cq", job.Cq);
        cmd.Parameters.AddWithValue("$preset", job.Preset);
        cmd.Parameters.AddWithValue("$chunk_seconds", job.ChunkSeconds);
        cmd.Parameters.AddWithValue("$gpu_index", job.GpuIndex);
        cmd.Parameters.AddWithValue("$deinterlace", string.IsNullOrWhiteSpace(job.Deinterlace) ? "auto" : job.Deinterlace);
        cmd.Parameters.AddWithValue("$bit_depth", string.IsNullOrWhiteSpace(job.BitDepth) ? "auto" : job.BitDepth);
        cmd.Parameters.AddWithValue("$allow_cpu_fallback", job.AllowCpuFallback ? 1 : 0);
        cmd.Parameters.AddWithValue("$output_mode", (int)job.OutputMode);
        cmd.Parameters.AddWithValue("$replace_original", job.ReplaceOriginal ? 1 : 0);
        cmd.Parameters.AddWithValue("$trash_folder_name", string.IsNullOrWhiteSpace(job.TrashFolderName) ? ".aiupscale-trash" : job.TrashFolderName);
        cmd.Parameters.AddWithValue("$trash_retention_days", Math.Max(0, job.TrashRetentionDays));
        cmd.Parameters.AddWithValue("$bypass_schedule_window", job.BypassScheduleWindow ? 1 : 0);
        cmd.Parameters.AddWithValue("$state", (int)job.State);
        cmd.Parameters.AddWithValue("$progress_percent", job.ProgressPercent);
        cmd.Parameters.AddWithValue("$completed_chunks", job.CompletedChunks);
        cmd.Parameters.AddWithValue("$total_chunks", job.TotalChunks);
        cmd.Parameters.AddWithValue("$avg_fps", job.AvgFps);
        cmd.Parameters.AddWithValue("$eta_seconds", (object?)job.EtaSeconds ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$active_backend", (object?)job.ActiveBackend ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$active_device", (object?)job.ActiveDevice ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$active_precision", (object?)job.ActivePrecision ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$active_encoder", (object?)job.ActiveEncoder ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$backend_warning", (object?)job.BackendWarning ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$error", (object?)job.Error ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$worker_name", (object?)job.WorkerName ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$worker_url", (object?)job.WorkerUrl ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$preferred_worker_name", (object?)job.PreferredWorkerName ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$preferred_worker_url", (object?)job.PreferredWorkerUrl ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$library_refreshed", job.LibraryRefreshed ? 1 : 0);
        cmd.Parameters.AddWithValue("$cache_cleaned", job.CacheCleaned ? 1 : 0);
        cmd.Parameters.AddWithValue("$created_at_utc", job.CreatedAtUtc.ToString("O"));
        cmd.Parameters.AddWithValue("$updated_at_utc", job.UpdatedAtUtc.ToString("O"));
        cmd.Parameters.AddWithValue(
            "$completed_at_utc",
            job.CompletedAtUtc.HasValue ? job.CompletedAtUtc.Value.ToString("O") : DBNull.Value);
    }

    private static UpscaleJob ReadJob(SqliteDataReader r)
    {
        return new UpscaleJob
        {
            Id = r.GetString(r.GetOrdinal("id")),
            ItemId = Guid.Parse(r.GetString(r.GetOrdinal("item_id"))),
            ItemName = r.GetString(r.GetOrdinal("item_name")),
            RequestedByUserId = Guid.Parse(r.GetString(r.GetOrdinal("requested_by_user_id"))),
            SourcePath = r.GetString(r.GetOrdinal("source_path")),
            OutputPath = r.GetString(r.GetOrdinal("output_path")),
            ModelId = r.GetString(r.GetOrdinal("model_id")),
            Backend = r.GetString(r.GetOrdinal("backend")),
            Precision = r.GetString(r.GetOrdinal("precision")),
            TargetHeight = r.GetInt32(r.GetOrdinal("target_height")),
            TargetWidth = r.IsDBNull(r.GetOrdinal("target_width")) ? null : r.GetInt32(r.GetOrdinal("target_width")),
            Codec = r.GetString(r.GetOrdinal("codec")),
            Cq = r.GetInt32(r.GetOrdinal("cq")),
            Preset = r.GetString(r.GetOrdinal("preset")),
            ChunkSeconds = r.GetInt32(r.GetOrdinal("chunk_seconds")),
            GpuIndex = r.GetInt32(r.GetOrdinal("gpu_index")),
            Deinterlace = r.IsDBNull(r.GetOrdinal("deinterlace")) ? "auto" : r.GetString(r.GetOrdinal("deinterlace")),
            BitDepth = r.IsDBNull(r.GetOrdinal("bit_depth")) ? "auto" : r.GetString(r.GetOrdinal("bit_depth")),
            AllowCpuFallback = r.GetInt32(r.GetOrdinal("allow_cpu_fallback")) != 0,
            OutputMode = (OutputMode)r.GetInt32(r.GetOrdinal("output_mode")),
            ReplaceOriginal = r.GetInt32(r.GetOrdinal("replace_original")) != 0,
            TrashFolderName = r.IsDBNull(r.GetOrdinal("trash_folder_name")) ? ".aiupscale-trash" : r.GetString(r.GetOrdinal("trash_folder_name")),
            TrashRetentionDays = r.GetInt32(r.GetOrdinal("trash_retention_days")),
            BypassScheduleWindow = r.GetInt32(r.GetOrdinal("bypass_schedule_window")) != 0,
            State = (UpscaleJobState)r.GetInt32(r.GetOrdinal("state")),
            ProgressPercent = r.GetDouble(r.GetOrdinal("progress_percent")),
            CompletedChunks = r.GetInt32(r.GetOrdinal("completed_chunks")),
            TotalChunks = r.GetInt32(r.GetOrdinal("total_chunks")),
            AvgFps = r.GetDouble(r.GetOrdinal("avg_fps")),
            EtaSeconds = r.IsDBNull(r.GetOrdinal("eta_seconds")) ? null : r.GetDouble(r.GetOrdinal("eta_seconds")),
            ActiveBackend = r.IsDBNull(r.GetOrdinal("active_backend")) ? null : r.GetString(r.GetOrdinal("active_backend")),
            ActiveDevice = r.IsDBNull(r.GetOrdinal("active_device")) ? null : r.GetString(r.GetOrdinal("active_device")),
            ActivePrecision = r.IsDBNull(r.GetOrdinal("active_precision")) ? null : r.GetString(r.GetOrdinal("active_precision")),
            ActiveEncoder = r.IsDBNull(r.GetOrdinal("active_encoder")) ? null : r.GetString(r.GetOrdinal("active_encoder")),
            BackendWarning = r.IsDBNull(r.GetOrdinal("backend_warning")) ? null : r.GetString(r.GetOrdinal("backend_warning")),
            Error = r.IsDBNull(r.GetOrdinal("error")) ? null : r.GetString(r.GetOrdinal("error")),
            WorkerName = r.IsDBNull(r.GetOrdinal("worker_name")) ? null : r.GetString(r.GetOrdinal("worker_name")),
            WorkerUrl = r.IsDBNull(r.GetOrdinal("worker_url")) ? null : r.GetString(r.GetOrdinal("worker_url")),
            PreferredWorkerName = r.IsDBNull(r.GetOrdinal("preferred_worker_name")) ? null : r.GetString(r.GetOrdinal("preferred_worker_name")),
            PreferredWorkerUrl = r.IsDBNull(r.GetOrdinal("preferred_worker_url")) ? null : r.GetString(r.GetOrdinal("preferred_worker_url")),
            LibraryRefreshed = r.GetInt32(r.GetOrdinal("library_refreshed")) != 0,
            CacheCleaned = r.GetInt32(r.GetOrdinal("cache_cleaned")) != 0,
            CreatedAtUtc = DateTime.Parse(r.GetString(r.GetOrdinal("created_at_utc"))).ToUniversalTime(),
            UpdatedAtUtc = DateTime.Parse(r.GetString(r.GetOrdinal("updated_at_utc"))).ToUniversalTime(),
            CompletedAtUtc = r.IsDBNull(r.GetOrdinal("completed_at_utc"))
                ? null
                : DateTime.Parse(r.GetString(r.GetOrdinal("completed_at_utc"))).ToUniversalTime()
        };
    }
}
