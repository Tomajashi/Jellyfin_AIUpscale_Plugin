const AIUpscaleConfig = {
  pluginUniqueId: 'e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03',
  activeTabKey: 'aiupscale.config.activeTab',
};

export default function (view) {
  let savedAnimationModelId = 'auto';
  let savedLiveActionModelId = 'auto';

  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function apiFetch(path, method = 'GET') {
    return ApiClient.ajax({
      type: method,
      url: ApiClient.getUrl(path),
      dataType: 'json',
    });
  }

  function activateTab(tabName) {
    const buttons = Array.from(view.querySelectorAll('.aiu-tab-btn'));
    const panels = Array.from(view.querySelectorAll('.aiu-tab-panel'));
    const exists = buttons.some((b) => b.dataset.tab === tabName);
    const target = exists ? tabName : 'connection';

    buttons.forEach((btn) => {
      const active = btn.dataset.tab === target;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
      btn.tabIndex = active ? 0 : -1;
    });

    panels.forEach((panel) => {
      panel.classList.toggle('is-active', panel.dataset.panel === target);
    });

    try {
      window.sessionStorage.setItem(AIUpscaleConfig.activeTabKey, target);
    } catch {
      // Ignore storage errors in restricted browser modes.
    }
  }

  function setupTabs() {
    const tabButtons = Array.from(view.querySelectorAll('.aiu-tab-btn'));
    tabButtons.forEach((btn, idx) => {
      btn.addEventListener('click', () => activateTab(btn.dataset.tab));
      btn.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          const nextIdx = e.key === 'ArrowRight'
            ? (idx + 1) % tabButtons.length
            : (idx - 1 + tabButtons.length) % tabButtons.length;
          tabButtons[nextIdx].focus();
          activateTab(tabButtons[nextIdx].dataset.tab);
        }
      });
    });

    view.querySelectorAll('[data-jump-tab]').forEach((card) => {
      card.addEventListener('click', () => activateTab(card.dataset.jumpTab));
    });

    let initialTab = 'connection';
    try {
      initialTab = window.sessionStorage.getItem(AIUpscaleConfig.activeTabKey) || 'connection';
    } catch {
      initialTab = 'connection';
    }
    activateTab(initialTab);
  }

  function updateOutputFolderState() {
    const mode = view.querySelector('#OutputMode')?.value || 'AlongsideAsVersion';
    const container = view.querySelector('#OutputFolderContainer');
    if (container) {
      container.style.opacity = mode === 'SeparateFolder' ? '1' : '0.6';
    }
  }

  function setWorkerVisualState(state, message, detailSub) {
    const banner = view.querySelector('#WorkerStatusBanner');
    const bannerText = view.querySelector('#WorkerStatusText');
    const headerPill = view.querySelector('#WorkerHeaderPill');
    const headerPillText = view.querySelector('#WorkerHeaderPillText');
    const statCard = view.querySelector('#StatWorkerCard');
    const statValue = view.querySelector('#StatWorkerValue');
    const statSub = view.querySelector('#StatWorkerSub');

    if (banner) {
      banner.classList.remove('aiu-status-ok', 'aiu-status-err', 'aiu-status-checking');
      banner.classList.add(
        state === 'ok' ? 'aiu-status-ok' : (state === 'err' ? 'aiu-status-err' : 'aiu-status-checking')
      );
    }
    if (bannerText) {
      bannerText.textContent = message;
    }

    if (headerPill) {
      headerPill.classList.remove('is-ok', 'is-err', 'is-checking');
      headerPill.classList.add(state === 'ok' ? 'is-ok' : (state === 'err' ? 'is-err' : 'is-checking'));
    }
    if (headerPillText) {
      headerPillText.textContent = state === 'ok'
        ? 'Worker reachable'
        : (state === 'err' ? 'Worker unreachable' : 'Checking worker...');
    }

    if (statCard) {
      statCard.classList.remove('is-ok', 'is-err', 'is-checking');
      statCard.classList.add(state === 'ok' ? 'is-ok' : (state === 'err' ? 'is-err' : 'is-checking'));
    }
    if (statValue) {
      statValue.textContent = state === 'ok' ? 'Reachable' : (state === 'err' ? 'Offline' : 'Checking...');
    }
    if (statSub && detailSub !== undefined) {
      statSub.textContent = detailSub;
    }
  }

  function populateModelSelect(selectEl, models, contentType, selectedValue) {
    if (!selectEl) return;
    const current = selectedValue || selectEl.value || 'auto';
    selectEl.innerHTML = '';

    const autoOpt = document.createElement('option');
    autoOpt.value = 'auto';
    autoOpt.textContent = 'Auto (Smart Metadata & Benchmark Recommender)';
    selectEl.appendChild(autoOpt);

    const seen = new Set(['auto']);
    (models || [])
      .filter((m) => m.spec && (m.spec.content_type === contentType || m.spec.content_type === 'general'))
      .forEach((m) => {
        const spec = m.spec;
        if (seen.has(spec.id)) return;
        seen.add(spec.id);
        const opt = document.createElement('option');
        opt.value = spec.id;
        const readiness = spec.builtin
          ? 'Built-in'
          : (m.installed ? (m.engine_ready ? 'TRT Ready' : 'Installed') : 'Not Installed');
        opt.textContent = `${spec.name} (${spec.scale}x, ${readiness})`;
        selectEl.appendChild(opt);
      });

    if (current && !seen.has(current)) {
      const customOpt = document.createElement('option');
      customOpt.value = current;
      customOpt.textContent = `${current} (Configured)`;
      selectEl.appendChild(customOpt);
    }
    selectEl.value = current;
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

      savedAnimationModelId = config.AnimationModelId || 'auto';
      savedLiveActionModelId = config.LiveActionModelId || 'auto';
      populateModelSelect(view.querySelector('#AnimationModelId'), [], 'animation', savedAnimationModelId);
      populateModelSelect(view.querySelector('#LiveActionModelId'), [], 'live_action', savedLiveActionModelId);

      updateOutputFolderState();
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
    const injBanner = view.querySelector('#InjectionStatusBanner');
    const injText = view.querySelector('#InjectionStatusText');
    setWorkerVisualState('checking', 'Checking worker connection...', 'Contacting worker...');

    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Status'))
      .then((status) => {
        const versionBadge = view.querySelector('#PluginVersionBadge');
        if (versionBadge && status.PluginVersion) {
          versionBadge.textContent = `v${status.PluginVersion}`;
        }

        if (status.WorkerReachable) {
          const trt = status.TensorRtVersion ? `, TensorRT ${status.TensorRtVersion}` : '';
          const tier = status.WorkerTier || 'unknown';
          const ver = status.WorkerVersion || '?';
          setWorkerVisualState(
            'ok',
            `Worker reachable (${tier} tier, v${ver}${trt}).`,
            `${tier} tier${status.TensorRtVersion ? ` · TRT ${status.TensorRtVersion}` : ''}`
          );
        } else {
          const errMsg = status.WorkerError || 'connection failed';
          setWorkerVisualState(
            'err',
            `Worker unreachable: ${errMsg}`,
            errMsg
          );
        }

        if (injBanner) {
          injBanner.classList.remove('aiu-status-ok', 'aiu-status-info');
          injBanner.classList.add(status.FileTransformationRegistered ? 'aiu-status-ok' : 'aiu-status-info');
        }
        if (injText) {
          injText.textContent = status.FileTransformationRegistered
            ? 'Web player injection: active via File Transformation plugin.'
            : 'Web player injection: File Transformation plugin not installed (native Version selector remains active).';
        }
        const snippetBox = view.querySelector('#ManualSnippetContainer');
        if (snippetBox) {
          snippetBox.style.display = status.FileTransformationRegistered ? 'none' : 'block';
        }
      })
      .catch((err) => {
        setWorkerVisualState('err', `Failed to query plugin status: ${err}`, 'Status request failed');
      });
  }

  function refreshGpus() {
    const tbody = view.querySelector('#GpuTableBody');
    const warningsEl = view.querySelector('#GpuWarningsContainer');
    const statVal = view.querySelector('#StatGpuValue');
    const statSub = view.querySelector('#StatGpuSub');
    const tabCount = view.querySelector('#TabCountHardware');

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
        if (tabCount) tabCount.textContent = String(gpus.length);
        if (statVal) statVal.textContent = String(gpus.length);

        tbody.innerHTML = '';
        if (gpus.length === 0) {
          if (statSub) statSub.textContent = 'No NVIDIA GPUs detected';
          tbody.innerHTML = '<tr><td colspan="8" class="aiu-empty">No NVIDIA GPUs detected by worker.</td></tr>';
          return;
        }

        const primary = gpus[0];
        if (statSub) {
          const freeGb = ((primary.free_vram_mb || 0) / 1024).toFixed(1);
          const totalGb = ((primary.total_vram_mb || 0) / 1024).toFixed(1);
          statSub.textContent = `${primary.name} · ${freeGb}/${totalGb} GB free`;
        }

        gpus.forEach((g) => {
          const tr = document.createElement('tr');
          const nvenc = (g.nvenc_codecs && g.nvenc_codecs.length)
            ? escapeHtml(g.nvenc_codecs.join(', '))
            : '<span class="aiu-pill aiu-pill-warn">CPU fallback</span>';
          const statusPill = g.tier_compatible
            ? '<span class="aiu-pill aiu-pill-ok">Compatible</span>'
            : '<span class="aiu-pill aiu-pill-err">Tier mismatch</span>';
          const tempText = (g.temperature_c !== null && g.temperature_c !== undefined)
            ? ` / ${escapeHtml(g.temperature_c)}°C`
            : '';
          const utilText = `${escapeHtml(g.utilization_gpu ?? 0)}%${tempText}`;

          tr.innerHTML = `
            <td>${escapeHtml(g.index)}</td>
            <td><strong>${escapeHtml(g.name)}</strong></td>
            <td>SM ${escapeHtml(g.compute_major)}.${escapeHtml(g.compute_minor)} (${escapeHtml(g.architecture)})</td>
            <td>${escapeHtml(g.free_vram_mb)} / ${escapeHtml(g.total_vram_mb)} MB</td>
            <td><span class="aiu-pill aiu-pill-info">${escapeHtml((g.recommended_precision || 'auto').toUpperCase())}</span></td>
            <td>${nvenc}</td>
            <td>${utilText}</td>
            <td>${statusPill}</td>`;
          tbody.appendChild(tr);
        });
      })
      .catch(() => {
        if (statVal) statVal.textContent = '-';
        if (statSub) statSub.textContent = 'Worker unreachable';
        tbody.innerHTML = '<tr><td colspan="8" class="aiu-empty">Unable to query GPUs (worker unreachable).</td></tr>';
      });
  }

  function refreshModels() {
    const tbody = view.querySelector('#ModelsTableBody');
    const statVal = view.querySelector('#StatModelsValue');
    const statSub = view.querySelector('#StatModelsSub');
    const tabCount = view.querySelector('#TabCountModels');

    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Models'))
      .then((models) => {
        const list = models || [];
        const installedCount = list.filter((m) => m.installed || (m.spec && m.spec.builtin)).length;
        const trtCount = list.filter((m) => m.engine_ready).length;

        if (tabCount) tabCount.textContent = String(installedCount);
        if (statVal) statVal.textContent = `${installedCount} / ${list.length}`;
        if (statSub) {
          statSub.textContent = trtCount > 0
            ? `${trtCount} TensorRT engine${trtCount === 1 ? '' : 's'} compiled`
            : 'No TRT engines compiled yet';
        }

        populateModelSelect(view.querySelector('#AnimationModelId'), list, 'animation', savedAnimationModelId);
        populateModelSelect(view.querySelector('#LiveActionModelId'), list, 'live_action', savedLiveActionModelId);

        tbody.innerHTML = '';
        if (list.length === 0) {
          tbody.innerHTML = '<tr><td colspan="5" class="aiu-empty">No models returned by worker.</td></tr>';
          return;
        }

        list.forEach((m) => {
          const spec = m.spec || {};
          const tr = document.createElement('tr');
          const licBadge = spec.non_commercial
            ? `<span class="aiu-pill aiu-pill-warn">${escapeHtml(spec.license)} (NC)</span>`
            : `<span class="aiu-pill aiu-pill-info">${escapeHtml(spec.license)}</span>`;

          let statusPill;
          if (spec.builtin) {
            statusPill = '<span class="aiu-pill aiu-pill-ok">Built-in</span>';
          } else if (m.installed && m.engine_ready) {
            statusPill = '<span class="aiu-pill aiu-pill-ok">TRT Ready</span>';
          } else if (m.installed) {
            statusPill = '<span class="aiu-pill aiu-pill-info">Installed</span>';
          } else {
            statusPill = '<span class="aiu-pill aiu-pill-muted">Not Installed</span>';
          }

          tr.innerHTML = `
            <td><strong>${escapeHtml(spec.name)}</strong><div class="fieldDescription">${escapeHtml(spec.description || '')}</div></td>
            <td>${escapeHtml(spec.content_type)} · ${escapeHtml(spec.scale)}x (${escapeHtml(spec.speed_tier)})</td>
            <td>${licBadge}</td>
            <td>${statusPill}</td>
            <td class="aiu-actions"></td>`;

          const actionsCell = tr.querySelector('.aiu-actions');
          const addModelBtn = (label, extraClass, onClick) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = `raised emby-button aiu-btn-sm ${extraClass}`.trim();
            btn.textContent = label;
            btn.addEventListener('click', onClick);
            actionsCell.appendChild(btn);
          };

          if (!spec.builtin && !m.installed) {
            addModelBtn('Install', 'button-submit', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Install`, 'POST')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
          }
          if (!spec.builtin && m.installed) {
            addModelBtn(m.engine_ready ? 'Rebuild TRT' : 'Build TRT', m.engine_ready ? '' : 'button-submit', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Engine`, 'POST')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
          }
          if (m.installed || spec.builtin) {
            addModelBtn('Benchmark', '', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Benchmark`, 'POST')
                .then((res) => {
                  Dashboard.hideLoadingMsg();
                  Dashboard.alert(`${spec.name}: ${res.fps} FPS (${res.realtime_24fps ? 'real-time capable' : 'pre-upscale only'})`);
                })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
          }
          if (!spec.builtin && m.installed) {
            addModelBtn('Delete', 'button-delete', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}`, 'DELETE')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch(() => { Dashboard.hideLoadingMsg(); });
            });
          }

          tbody.appendChild(tr);
        });
      })
      .catch(() => {
        if (statVal) statVal.textContent = '-';
        if (statSub) statSub.textContent = 'Worker unreachable';
        tbody.innerHTML = '<tr><td colspan="5" class="aiu-empty">Unable to load model catalog (worker unreachable).</td></tr>';
      });
  }

  function jobStatePill(state) {
    const s = String(state || 'Unknown');
    if (s === 'Completed') return `<span class="aiu-pill aiu-pill-ok">${escapeHtml(s)}</span>`;
    if (s === 'Processing' || s === 'Analyzing' || s === 'Muxing' || s === 'Finalizing') {
      return `<span class="aiu-pill aiu-pill-info">${escapeHtml(s)}</span>`;
    }
    if (s === 'Failed' || s === 'Cancelled') return `<span class="aiu-pill aiu-pill-err">${escapeHtml(s)}</span>`;
    return `<span class="aiu-pill aiu-pill-warn">${escapeHtml(s)}</span>`;
  }

  function refreshJobs() {
    const tbody = view.querySelector('#JobsTableBody');
    const statVal = view.querySelector('#StatQueueValue');
    const statSub = view.querySelector('#StatQueueSub');
    const statCard = view.querySelector('#StatQueueCard');
    const tabCount = view.querySelector('#TabCountQueue');

    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Jobs'))
      .then((jobs) => {
        const list = jobs || [];
        const activeCount = list.filter((j) =>
          j.State === 'Queued' || j.State === 'Analyzing' || j.State === 'Processing' || j.State === 'Muxing' || j.State === 'Finalizing'
        ).length;
        const completedCount = list.filter((j) => j.State === 'Completed').length;

        if (tabCount) tabCount.textContent = String(activeCount || list.length);
        if (statVal) statVal.textContent = String(activeCount);
        if (statCard) {
          statCard.classList.toggle('is-ok', activeCount > 0);
        }
        if (statSub) {
          statSub.textContent = list.length === 0
            ? 'No jobs queued'
            : `${activeCount} active · ${completedCount} completed`;
        }

        tbody.innerHTML = '';
        if (list.length === 0) {
          tbody.innerHTML = '<tr><td colspan="5" class="aiu-empty">No pre-upscale jobs queued yet.</td></tr>';
          return;
        }

        list.forEach((j) => {
          const pct = Math.max(0, Math.min(100, Number(j.ProgressPercent || 0)));
          const fillClass = j.State === 'Completed'
            ? 'aiu-progress-fill is-done'
            : (j.State === 'Failed' ? 'aiu-progress-fill is-err' : 'aiu-progress-fill');
          const tr = document.createElement('tr');
          tr.innerHTML = `
            <td><strong>${escapeHtml(j.ItemName)}</strong></td>
            <td>${escapeHtml(j.ModelId)} → ${escapeHtml(j.TargetHeight)}p</td>
            <td>${jobStatePill(j.State)}</td>
            <td class="aiu-progress-wrap">
              <div class="aiu-progress-track"><div class="${fillClass}" style="width:${pct.toFixed(1)}%"></div></div>
              <div class="aiu-progress-meta">${pct.toFixed(1)}% (${escapeHtml(j.CompletedChunks)}/${escapeHtml(j.TotalChunks)} chunks)</div>
            </td>
            <td class="aiu-actions"></td>`;

          const actions = tr.querySelector('.aiu-actions');
          const addBtn = (label, path, method, extraClass = '') => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = `raised emby-button aiu-btn-sm ${extraClass}`.trim();
            b.textContent = label;
            b.addEventListener('click', () => apiFetch(path, method).then(refreshJobs));
            actions.appendChild(b);
          };
          if (j.State === 'Processing' || j.State === 'Queued') {
            addBtn('Pause', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}/Pause`, 'POST');
          } else if (j.State === 'Paused' || j.State === 'Interrupted') {
            addBtn('Resume', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}/Resume`, 'POST', 'button-submit');
          } else if (j.State === 'Failed') {
            addBtn('Retry', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}/Retry`, 'POST', 'button-submit');
          }
          if (j.State !== 'Completed' && j.State !== 'Cancelled') {
            addBtn('Cancel', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}`, 'DELETE', 'button-delete');
          }
          tbody.appendChild(tr);
        });
      })
      .catch(() => {
        tbody.innerHTML = '<tr><td colspan="5" class="aiu-empty">Failed to load jobs.</td></tr>';
      });
  }

  setupTabs();
  view.addEventListener('viewshow', loadConfig);
  view.querySelector('#TestWorkerBtn').addEventListener('click', refreshAll);
  view.querySelector('#RefreshAllBtn').addEventListener('click', refreshAll);
  view.querySelector('#RefreshGpusBtn').addEventListener('click', refreshGpus);
  view.querySelector('#RefreshModelsBtn').addEventListener('click', refreshModels);
  view.querySelector('#RefreshJobsBtn').addEventListener('click', refreshJobs);
  view.querySelector('#OutputMode').addEventListener('change', updateOutputFolderState);

  const copyBtn = view.querySelector('#CopySnippetBtn');
  if (copyBtn) {
    copyBtn.addEventListener('click', () => {
      const code = view.querySelector('#ManualSnippetCode')?.textContent || '';
      if (navigator.clipboard && code) {
        navigator.clipboard.writeText(code).then(() => {
          const span = copyBtn.querySelector('span');
          if (span) {
            span.textContent = 'Copied!';
            setTimeout(() => { span.textContent = 'Copy Snippet'; }, 1800);
          }
        });
      }
    });
  }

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
      config.AnimationModelId = view.querySelector('#AnimationModelId').value || 'auto';
      config.LiveActionModelId = view.querySelector('#LiveActionModelId').value || 'auto';
      config.OutputMode = view.querySelector('#OutputMode').value;
      config.OutputFolder = view.querySelector('#OutputFolder').value.trim();
      config.NamingTemplate = view.querySelector('#NamingTemplate').value.trim() || '{name} - AI {height}p';
      config.ChunkSeconds = parseInt(view.querySelector('#ChunkSeconds').value, 10) || 45;
      config.CacheRetentionDays = parseInt(view.querySelector('#CacheRetentionDays').value, 10) || 7;
      config.MaxConcurrentJobs = parseInt(view.querySelector('#MaxConcurrentJobs').value, 10) || 1;
      config.PreUpscaleAdminsOnly = view.querySelector('#PreUpscaleAdminsOnly').checked;

      savedAnimationModelId = config.AnimationModelId;
      savedLiveActionModelId = config.LiveActionModelId;

      ApiClient.updatePluginConfiguration(AIUpscaleConfig.pluginUniqueId, config).then((result) => {
        Dashboard.processPluginConfigurationUpdateResult(result);
        refreshAll();
      });
    });
  });
}
