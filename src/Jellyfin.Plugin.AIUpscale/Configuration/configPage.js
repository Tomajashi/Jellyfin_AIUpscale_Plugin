const AIUpscaleConfig = {
  pluginUniqueId: 'e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03',
};

export default function (view) {
  function apiFetch(path, method = 'GET') {
    return ApiClient.ajax({
      type: method,
      url: ApiClient.getUrl(path),
      dataType: 'json',
    });
  }

  function loadConfig() {
    Dashboard.showLoadingMsg();
    ApiClient.getPluginConfiguration(AIUpscaleConfig.pluginUniqueId).then((config) => {
      view.querySelector('#WorkerUrl').value = config.WorkerUrl || 'http://aiupscale-worker:7865';
      view.querySelector('#WorkerApiKey').value = config.WorkerApiKey || '';
      view.querySelector('#WorkerTimeoutSeconds').value = config.WorkerTimeoutSeconds || 30;
      view.querySelector('#RealtimeEnabled').checked = config.RealtimeEnabled !== false;
      view.querySelector('#MaxRealtimeSessions').value = config.MaxRealtimeSessions || 1;
      view.querySelector('#RealtimeCodec').value = config.RealtimeCodec || 'h264_nvenc';
      view.querySelector('#DefaultTargetHeight').value = config.DefaultTargetHeight || 1080;
      view.querySelector('#DefaultCodec').value = config.DefaultCodec || 'hevc_nvenc';
      view.querySelector('#DefaultCq').value = config.DefaultCq || 20;
      view.querySelector('#Precision').value = config.Precision || 'auto';
      view.querySelector('#RealtimeGpuIndex').value = config.RealtimeGpuIndex ?? -1;
      view.querySelector('#AllowCpuEncodeFallback').checked = config.AllowCpuEncodeFallback !== false;
      view.querySelector('#OutputMode').value = config.OutputMode || 'AlongsideAsVersion';
      view.querySelector('#OutputFolder').value = config.OutputFolder || '';
      view.querySelector('#NamingTemplate').value = config.NamingTemplate || '{name} - AI {height}p';
      view.querySelector('#ChunkSeconds').value = config.ChunkSeconds || 45;
      view.querySelector('#CacheRetentionDays').value = config.CacheRetentionDays ?? 7;
      view.querySelector('#MaxConcurrentJobs').value = config.MaxConcurrentJobs || 1;
      view.querySelector('#PreUpscaleAdminsOnly').checked = config.PreUpscaleAdminsOnly !== false;
      Dashboard.hideLoadingMsg();
      refreshAll();
    });
  }

  function refreshAll() {
    refreshStatus();
    refreshGpus();
    refreshModels();
    refreshJobs();
  }

  function refreshStatus() {
    const banner = view.querySelector('#WorkerStatusBanner');
    const injBanner = view.querySelector('#InjectionStatusBanner');
    banner.textContent = 'Checking worker...';
    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Status'))
      .then((status) => {
        if (status.WorkerReachable) {
          const trt = status.TensorRtVersion ? `, TensorRT ${status.TensorRtVersion}` : '';
          banner.textContent = `Worker reachable (${status.WorkerTier || 'unknown'} tier, v${status.WorkerVersion || '?'}${trt}).`;
        } else {
          banner.textContent = `Worker unreachable: ${status.WorkerError || 'connection failed'}`;
        }
        injBanner.textContent = status.FileTransformationRegistered
          ? 'Web player injection: active via File Transformation plugin.'
          : 'Web player injection: File Transformation plugin not installed (native Version selector remains active).';
        const snippetBox = view.querySelector('#ManualSnippetContainer');
        if (snippetBox) {
          snippetBox.style.display = status.FileTransformationRegistered ? 'none' : 'block';
        }
      })
      .catch((err) => {
        banner.textContent = `Failed to query plugin status: ${err}`;
      });
  }

  function refreshGpus() {
    const tbody = view.querySelector('#GpuTableBody');
    const warningsEl = view.querySelector('#GpuWarningsContainer');
    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Gpu'))
      .then((data) => {
        warningsEl.innerHTML = '';
        (data.warnings || []).forEach((w) => {
          const div = document.createElement('div');
          div.className = 'aiu-warn';
          div.textContent = w;
          warningsEl.appendChild(div);
        });

        const gpus = data.gpus || [];
        tbody.innerHTML = '';
        if (gpus.length === 0) {
          tbody.innerHTML = '<tr><td colspan="7">No NVIDIA GPUs detected by worker.</td></tr>';
          return;
        }
        gpus.forEach((g) => {
          const tr = document.createElement('tr');
          const nvenc = (g.nvenc_codecs && g.nvenc_codecs.length) ? g.nvenc_codecs.join(', ') : 'CPU fallback';
          const statusText = g.tier_compatible ? 'Compatible' : 'Tier mismatch!';
          tr.innerHTML = `
            <td>${g.index}</td>
            <td>${g.name}</td>
            <td>SM ${g.compute_major}.${g.compute_minor} (${g.architecture})</td>
            <td>${g.free_vram_mb} / ${g.total_vram_mb} MB</td>
            <td>${g.recommended_precision.toUpperCase()}</td>
            <td>${nvenc}</td>
            <td>${statusText}</td>`;
          tbody.appendChild(tr);
        });
      })
      .catch(() => {
        tbody.innerHTML = '<tr><td colspan="7">Unable to query GPUs (worker unreachable).</td></tr>';
      });
  }

  function refreshModels() {
    const tbody = view.querySelector('#ModelsTableBody');
    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Models'))
      .then((models) => {
        tbody.innerHTML = '';
        (models || []).forEach((m) => {
          const spec = m.spec;
          const tr = document.createElement('tr');
          const licBadge = spec.non_commercial
            ? `<span class="aiu-badge aiu-badge-nc">${spec.license} (Non-Commercial)</span>`
            : `<span class="aiu-badge">${spec.license}</span>`;
          const status = spec.builtin
            ? 'Built-in'
            : (m.installed ? (m.engine_ready ? 'Installed + TRT Ready' : 'Installed') : 'Not Installed');
          tr.innerHTML = `
            <td><strong>${spec.name}</strong><div class="fieldDescription">${spec.description || ''}</div></td>
            <td>${spec.content_type} / ${spec.scale}x (${spec.speed_tier})</td>
            <td>${licBadge}</td>
            <td>${status}</td>
            <td class="aiu-actions"></td>`;

          const actionsCell = tr.querySelector('.aiu-actions');
          if (!spec.builtin && !m.installed) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'raised emby-button';
            btn.textContent = 'Install';
            btn.addEventListener('click', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Install`, 'POST')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
            actionsCell.appendChild(btn);
          }
          if (!spec.builtin && m.installed) {
            const engBtn = document.createElement('button');
            engBtn.type = 'button';
            engBtn.className = 'raised emby-button';
            engBtn.textContent = 'Build TRT';
            engBtn.addEventListener('click', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Engine`, 'POST')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
            actionsCell.appendChild(engBtn);
          }
          if (m.installed) {
            const benchBtn = document.createElement('button');
            benchBtn.type = 'button';
            benchBtn.className = 'raised emby-button';
            benchBtn.textContent = 'Benchmark';
            benchBtn.addEventListener('click', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Benchmark`, 'POST')
                .then((res) => {
                  Dashboard.hideLoadingMsg();
                  Dashboard.alert(`${spec.name}: ${res.fps} FPS (${res.realtime_24fps ? 'real-time capable' : 'pre-upscale only'})`);
                })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
            actionsCell.appendChild(benchBtn);
          }
          tbody.appendChild(tr);
        });
      })
      .catch(() => {
        tbody.innerHTML = '<tr><td colspan="5">Unable to load model catalog (worker unreachable).</td></tr>';
      });
  }

  function refreshJobs() {
    const tbody = view.querySelector('#JobsTableBody');
    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Jobs'))
      .then((jobs) => {
        tbody.innerHTML = '';
        if (!jobs || jobs.length === 0) {
          tbody.innerHTML = '<tr><td colspan="5">No pre-upscale jobs queued yet.</td></tr>';
          return;
        }
        jobs.forEach((j) => {
          const tr = document.createElement('tr');
          tr.innerHTML = `
            <td>${j.ItemName}</td>
            <td>${j.ModelId} → ${j.TargetHeight}p</td>
            <td>${j.State}</td>
            <td>${(j.ProgressPercent || 0).toFixed(1)}% (${j.CompletedChunks}/${j.TotalChunks})</td>
            <td class="aiu-actions"></td>`;
          const actions = tr.querySelector('.aiu-actions');
          const addBtn = (label, path, method) => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'raised emby-button';
            b.textContent = label;
            b.addEventListener('click', () => apiFetch(path, method).then(refreshJobs));
            actions.appendChild(b);
          };
          if (j.State === 'Processing' || j.State === 'Queued') {
            addBtn('Pause', `AIUpscale/Jobs/${j.Id}/Pause`, 'POST');
          } else if (j.State === 'Paused' || j.State === 'Interrupted') {
            addBtn('Resume', `AIUpscale/Jobs/${j.Id}/Resume`, 'POST');
          } else if (j.State === 'Failed') {
            addBtn('Retry', `AIUpscale/Jobs/${j.Id}/Retry`, 'POST');
          }
          if (j.State !== 'Completed' && j.State !== 'Cancelled') {
            addBtn('Cancel', `AIUpscale/Jobs/${j.Id}`, 'DELETE');
          }
          tbody.appendChild(tr);
        });
      })
      .catch(() => {
        tbody.innerHTML = '<tr><td colspan="5">Failed to load jobs.</td></tr>';
      });
  }

  view.addEventListener('viewshow', loadConfig);
  view.querySelector('#TestWorkerBtn').addEventListener('click', refreshAll);

  view.querySelector('#AIUpscaleConfigForm').addEventListener('submit', (e) => {
    e.preventDefault();
    Dashboard.showLoadingMsg();
    ApiClient.getPluginConfiguration(AIUpscaleConfig.pluginUniqueId).then((config) => {
      config.WorkerUrl = view.querySelector('#WorkerUrl').value.trim();
      config.WorkerApiKey = view.querySelector('#WorkerApiKey').value;
      config.WorkerTimeoutSeconds = parseInt(view.querySelector('#WorkerTimeoutSeconds').value, 10) || 30;
      config.RealtimeEnabled = view.querySelector('#RealtimeEnabled').checked;
      config.MaxRealtimeSessions = parseInt(view.querySelector('#MaxRealtimeSessions').value, 10) || 1;
      config.RealtimeCodec = view.querySelector('#RealtimeCodec').value;
      config.DefaultTargetHeight = parseInt(view.querySelector('#DefaultTargetHeight').value, 10) || 1080;
      config.DefaultCodec = view.querySelector('#DefaultCodec').value;
      config.DefaultCq = parseInt(view.querySelector('#DefaultCq').value, 10) || 20;
      config.Precision = view.querySelector('#Precision').value;
      const rtGpu = parseInt(view.querySelector('#RealtimeGpuIndex').value, 10);
      config.RealtimeGpuIndex = Number.isNaN(rtGpu) ? -1 : rtGpu;
      config.AllowCpuEncodeFallback = view.querySelector('#AllowCpuEncodeFallback').checked;
      config.OutputMode = view.querySelector('#OutputMode').value;
      config.OutputFolder = view.querySelector('#OutputFolder').value.trim();
      config.NamingTemplate = view.querySelector('#NamingTemplate').value.trim() || '{name} - AI {height}p';
      config.ChunkSeconds = parseInt(view.querySelector('#ChunkSeconds').value, 10) || 45;
      config.CacheRetentionDays = parseInt(view.querySelector('#CacheRetentionDays').value, 10) || 7;
      config.MaxConcurrentJobs = parseInt(view.querySelector('#MaxConcurrentJobs').value, 10) || 1;
      config.PreUpscaleAdminsOnly = view.querySelector('#PreUpscaleAdminsOnly').checked;

      ApiClient.updatePluginConfiguration(AIUpscaleConfig.pluginUniqueId, config).then((result) => {
        Dashboard.processPluginConfigurationUpdateResult(result);
        refreshAll();
      });
    });
  });
}
