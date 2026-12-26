const AIUpscaleConfig = {
  pluginUniqueId: 'e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03',
  activeTabKey: 'aiupscale.config.activeTab',
};

export default function (view) {
  let savedAnimationModelId = 'auto';
  let savedLiveActionModelId = 'auto';
  let configuredWorkers = [];
  let lastWorkerStatuses = [];
  let lastJobsList = [];
  let queueFilterWorkerUrl = '';
  let queuePollTimer = null;
  let editingWorkerIndex = -1;
  let selectedModelsWorkerUrl = '';
  let scannerLoadedOnce = false;
  let scannerOffset = 0;
  const scannerLimit = 50;
  let lastScanResult = null;
  const selectedScanIds = new Set();
  let searchDebounceTimer = null;
  let activePreviewItem = null;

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

  function apiPostJson(path, body) {
    return ApiClient.ajax({
      type: 'POST',
      url: ApiClient.getUrl(path),
      contentType: 'application/json',
      data: JSON.stringify(body),
      dataType: 'json',
    });
  }

  function activateTab(tabName, triggerScan = true) {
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

    if (triggerScan && target === 'scanner' && !scannerLoadedOnce) {
      runMediaScan(0);
    }

    if (target === 'queue') {
      startQueueAutoRefresh();
    } else {
      stopQueueAutoRefresh();
    }
  }

  function startQueueAutoRefresh() {
    if (queuePollTimer) return;
    queuePollTimer = setInterval(() => {
      const queuePanel = view.querySelector('#TabPanelQueue');
      if (!queuePanel || !queuePanel.classList.contains('is-active') || document.hidden) {
        return;
      }
      const hasLiveWork = lastJobsList.some((j) =>
        ['Queued', 'Analyzing', 'Processing', 'Muxing', 'Finalizing'].includes(j.State)
      );
      if (hasLiveWork) {
        refreshJobs();
      }
    }, 4000);
  }

  function stopQueueAutoRefresh() {
    if (queuePollTimer) {
      clearInterval(queuePollTimer);
      queuePollTimer = null;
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
    activateTab(initialTab, false);
  }

  const SCALE_SLIDER_VALUES = [0, 2, 3, 4];

  function scaleValueToSliderIndex(scaleVal) {
    const idx = SCALE_SLIDER_VALUES.indexOf(Number(scaleVal) || 0);
    return idx >= 0 ? idx : 0;
  }

  function scaleSliderIndexToValue(sliderIdx) {
    const idx = Math.max(0, Math.min(SCALE_SLIDER_VALUES.length - 1, parseInt(sliderIdx, 10) || 0));
    return SCALE_SLIDER_VALUES[idx];
  }

  function syncUpscaleSliders() {
    const rtSessions = parseInt(view.querySelector('#MaxRealtimeSessions')?.value, 10) || 1;
    const rtBadge = view.querySelector('#MaxRealtimeSessionsValue');
    if (rtBadge) {
      rtBadge.textContent = rtSessions === 1 ? '1 session' : `${rtSessions} sessions`;
    }

    const batchJobs = parseInt(view.querySelector('#MaxConcurrentJobs')?.value, 10) || 1;
    const batchBadge = view.querySelector('#MaxConcurrentJobsValue');
    if (batchBadge) {
      batchBadge.textContent = batchJobs === 1 ? '1 job (Recommended)' : `${batchJobs} jobs in parallel`;
    }

    const scaleVal = scaleSliderIndexToValue(view.querySelector('#PreferredModelScale')?.value);
    const scaleBadge = view.querySelector('#PreferredModelScaleValue');
    if (scaleBadge) {
      if (scaleVal === 2) scaleBadge.textContent = '2× (Fast · 720p→1080p/1440p)';
      else if (scaleVal === 3) scaleBadge.textContent = '3× (Balanced · 480p→1440p)';
      else if (scaleVal === 4) scaleBadge.textContent = '4× (Max Detail · Heavy)';
      else scaleBadge.textContent = 'Auto (Smart)';
    }

    const targetH = parseInt(view.querySelector('#DefaultTargetHeight')?.value, 10) || 1080;
    const heightBadge = view.querySelector('#DefaultTargetHeightValue');
    if (heightBadge) {
      const tag = targetH === 2160
        ? ' (4K UHD)'
        : (targetH === 1440 ? ' (QHD)' : (targetH === 1080 ? ' (Full HD)' : (targetH === 720 ? ' (HD)' : '')));
      heightBadge.textContent = `${targetH}p${tag}`;
    }

    const cq = parseInt(view.querySelector('#DefaultCq')?.value, 10) || 20;
    const cqBadge = view.querySelector('#DefaultCqValue');
    if (cqBadge) {
      const tier = cq <= 16
        ? 'Near Lossless'
        : (cq <= 22 ? 'High Quality' : (cq <= 26 ? 'Balanced' : 'Smaller Files'));
      cqBadge.textContent = `${cq} · ${tier}`;
    }
  }

  function updateOutputFolderState() {
    const mode = view.querySelector('#OutputMode')?.value || 'AlongsideAsVersion';
    const container = view.querySelector('#OutputFolderContainer');
    if (container) {
      container.style.opacity = mode === 'SeparateFolder' ? '1' : '0.6';
    }
    const trashContainer = view.querySelector('#TrashSettingsContainer');
    if (trashContainer) {
      trashContainer.style.opacity = mode === 'ReplaceOriginalWithTrash' ? '1' : '0.6';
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

  function parseGpuIndicesText(raw) {
    if (!raw || !String(raw).trim()) return [];
    const seen = new Set();
    const result = [];
    String(raw).split(',').forEach((part) => {
      const n = parseInt(part.trim(), 10);
      if (!Number.isNaN(n) && n >= 0 && !seen.has(n)) {
        seen.add(n);
        result.push(n);
      }
    });
    return result.sort((a, b) => a - b);
  }

  function renderGpuIndexCheckboxes(gpus) {
    const container = view.querySelector('#GpuIndicesCheckboxes');
    const textInput = view.querySelector('#GpuIndices');
    if (!container) return;
    const selected = new Set(parseGpuIndicesText(textInput ? textInput.value : ''));
    container.innerHTML = '';
    if (!gpus || gpus.length === 0) return;

    gpus.forEach((g) => {
      const label = document.createElement('label');
      label.style.display = 'inline-flex';
      label.style.alignItems = 'center';
      label.style.gap = '6px';
      label.style.cursor = 'pointer';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.value = String(g.index);
      cb.checked = selected.has(g.index);
      cb.addEventListener('change', () => {
        const checked = Array.from(container.querySelectorAll('input[type="checkbox"]:checked'))
          .map((el) => parseInt(el.value, 10))
          .filter((n) => !Number.isNaN(n))
          .sort((a, b) => a - b);
        if (textInput) {
          textInput.value = checked.join(',');
        }
      });
      const text = document.createElement('span');
      text.textContent = `GPU ${g.index}: ${g.name}`;
      label.appendChild(cb);
      label.appendChild(text);
      container.appendChild(label);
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
      const animFrameModeEl = view.querySelector('#AnimationRealtimeFrameMode');
      if (animFrameModeEl) {
        animFrameModeEl.value = config.AnimationRealtimeFrameMode || 'auto';
      }
      view.querySelector('#DefaultTargetHeight').value = config.DefaultTargetHeight || 1080;
      view.querySelector('#DefaultCodec').value = config.DefaultCodec || 'hevc_nvenc';
      view.querySelector('#DefaultCq').value = config.DefaultCq || 20;
      view.querySelector('#DeinterlaceMode').value = config.DeinterlaceMode || 'auto';
      view.querySelector('#OutputBitDepth').value = config.OutputBitDepth || 'auto';
      view.querySelector('#Precision').value = config.Precision || 'auto';
      view.querySelector('#RealtimeGpuIndex').value = config.RealtimeGpuIndex ?? -1;
      const gpuIndicesInput = view.querySelector('#GpuIndices');
      if (gpuIndicesInput) {
        const list = Array.isArray(config.GpuIndices) ? config.GpuIndices : [];
        gpuIndicesInput.value = list.join(',');
      }
      view.querySelector('#AllowCpuEncodeFallback').checked = config.AllowCpuEncodeFallback !== false;
      view.querySelector('#OutputMode').value = config.OutputMode || 'AlongsideAsVersion';
      view.querySelector('#OutputFolder').value = config.OutputFolder || '';
      view.querySelector('#TrashFolderName').value = config.TrashFolderName || '.aiupscale-trash';
      view.querySelector('#TrashRetentionDays').value = config.TrashRetentionDays ?? 7;
      view.querySelector('#NamingTemplate').value = config.NamingTemplate || '{name} - AI {height}p';
      view.querySelector('#ChunkSeconds').value = config.ChunkSeconds || 45;
      view.querySelector('#CacheRetentionDays').value = config.CacheRetentionDays ?? 7;
      view.querySelector('#MaxConcurrentJobs').value = Math.max(1, Math.min(8, config.MaxConcurrentJobs || 1));
      const scaleSlider = view.querySelector('#PreferredModelScale');
      if (scaleSlider) {
        scaleSlider.value = String(scaleValueToSliderIndex(config.PreferredModelScale ?? 0));
      }
      view.querySelector('#PreUpscaleAdminsOnly').checked = config.PreUpscaleAdminsOnly !== false;

      const sched = config.BatchScheduleWindow || {};
      view.querySelector('#BatchScheduleEnabled').checked = Boolean(sched.Enabled);
      view.querySelector('#BatchScheduleStartHour').value = sched.StartHour ?? 1;
      view.querySelector('#BatchScheduleEndHour').value = sched.EndHour ?? 7;

      const watchRulesEl = view.querySelector('#LibraryWatchRulesJson');
      if (watchRulesEl) {
        watchRulesEl.value = JSON.stringify(config.LibraryWatchRules || [], null, 2);
      }
      const workersEl = view.querySelector('#WorkersJson');
      configuredWorkers = Array.isArray(config.Workers)
        ? config.Workers.map(normalizeWorkerEntry)
        : [];
      if (workersEl) {
        workersEl.value = JSON.stringify(configuredWorkers, null, 2);
      }
      const distMode = config.QueueDistributionMode || 'split_balanced';
      const distSel = view.querySelector('#QueueDistributionMode');
      if (distSel) distSel.value = distMode;
      const queueSplitSel = view.querySelector('#QueueSplitModeSelect');
      if (queueSplitSel) queueSplitSel.value = distMode;
      populateModelsWorkerSelect();
      populateQueueAndScannerWorkerControls();

      savedAnimationModelId = config.AnimationModelId || 'auto';
      savedLiveActionModelId = config.LiveActionModelId || 'auto';
      populateModelSelect(view.querySelector('#AnimationModelId'), [], 'animation', savedAnimationModelId);
      populateModelSelect(view.querySelector('#LiveActionModelId'), [], 'live_action', savedLiveActionModelId);

      const scanTargetSelect = view.querySelector('#ScanTargetHeight');
      if (scanTargetSelect) {
        const defH = String(config.DefaultTargetHeight || 1080);
        if (['1080', '1440', '2160'].includes(defH)) {
          scanTargetSelect.value = defH;
        }
      }

      updateOutputFolderState();
      syncUpscaleSliders();
      Dashboard.hideLoadingMsg();
      refreshAll();
    });
  }

  function normalizeWorkerEntry(raw) {
    const mappings = Array.isArray(raw?.PathMappings)
      ? raw.PathMappings
          .filter((m) => m && (m.FromPrefix || m.ToPrefix))
          .map((m) => ({
            FromPrefix: String(m.FromPrefix || '').trim(),
            ToPrefix: String(m.ToPrefix || '').trim(),
          }))
      : [];
    const parsedGpu = parseInt(raw?.GpuIndex, 10);
    let cpuFallback = null;
    if (raw?.AllowCpuEncodeFallback === true || raw?.AllowCpuEncodeFallback === 'true') {
      cpuFallback = true;
    } else if (raw?.AllowCpuEncodeFallback === false || raw?.AllowCpuEncodeFallback === 'false') {
      cpuFallback = false;
    }
    return {
      Name: String(raw?.Name || 'Worker').trim() || 'Worker',
      Url: String(raw?.Url || '').trim().replace(/\/+$/, ''),
      ApiKey: String(raw?.ApiKey || ''),
      Priority: Number.isFinite(Number(raw?.Priority)) ? parseInt(raw.Priority, 10) : 0,
      MaxConcurrentJobs: Math.max(1, Math.min(16, parseInt(raw?.MaxConcurrentJobs, 10) || 1)),
      MaxRealtimeSessions: Math.max(0, Math.min(16, parseInt(raw?.MaxRealtimeSessions, 10) || 0)),
      MaxTargetHeight: Math.max(0, parseInt(raw?.MaxTargetHeight, 10) || 0),
      GpuIndex: Number.isNaN(parsedGpu) ? -1 : Math.max(-1, Math.min(15, parsedGpu)),
      Precision: String(raw?.Precision || '').trim(),
      PreferredCodec: String(raw?.PreferredCodec || '').trim(),
      PreferredPreset: String(raw?.PreferredPreset || '').trim(),
      ChunkSeconds: Math.max(0, Math.min(300, parseInt(raw?.ChunkSeconds, 10) || 0)),
      AllowCpuEncodeFallback: cpuFallback,
      Notes: String(raw?.Notes || '').trim(),
      AllowRealtime: raw?.AllowRealtime !== false,
      AllowBatch: raw?.AllowBatch !== false,
      Enabled: raw?.Enabled !== false,
      PathMappings: mappings,
    };
  }

  function formatWorkerOverrideBadges(w) {
    const badges = [];
    if (w.MaxTargetHeight > 0) badges.push(`≤${w.MaxTargetHeight}p`);
    if (w.MaxRealtimeSessions > 0) badges.push(`Max ${w.MaxRealtimeSessions} RT`);
    if (w.GpuIndex !== undefined && w.GpuIndex !== null && w.GpuIndex >= 0) badges.push(`GPU #${w.GpuIndex}`);
    if (w.Precision) badges.push(w.Precision.toUpperCase());
    if (w.PreferredCodec) badges.push(w.PreferredCodec);
    if (w.PreferredPreset) badges.push(w.PreferredPreset);
    if (w.ChunkSeconds > 0) badges.push(`${w.ChunkSeconds}s chunks`);
    if (w.AllowCpuEncodeFallback === true) badges.push('CPU enc OK');
    if (w.AllowCpuEncodeFallback === false) badges.push('NVENC only');
    return badges;
  }

  function syncWorkersJsonFromState() {
    const workersEl = view.querySelector('#WorkersJson');
    if (workersEl) {
      workersEl.value = JSON.stringify(configuredWorkers, null, 2);
    }
    populateModelsWorkerSelect();
    populateQueueAndScannerWorkerControls();
  }

  function populateQueueAndScannerWorkerControls() {
    const enabledWorkers = configuredWorkers.filter((w) => w.Enabled && w.Url);
    const batchWorkers = enabledWorkers.filter((w) => w.AllowBatch);
    const rtOnlyWorkers = enabledWorkers.filter((w) => w.AllowRealtime && !w.AllowBatch);

    // Queue Split Control Bar
    const splitBar = view.querySelector('#QueueSplitBar');
    const summaryEl = view.querySelector('#QueueSplitSummary');
    const splitBtn = view.querySelector('#SplitQueueNowBtn');
    if (splitBar && summaryEl) {
      if (enabledWorkers.length > 1 || rtOnlyWorkers.length > 0) {
        splitBar.style.display = 'flex';
        const batchHtml = batchWorkers.length > 0
          ? batchWorkers.map((w) => `<span class="aiu-pill aiu-pill-info">${escapeHtml(w.Name)} (max ${escapeHtml(w.MaxConcurrentJobs)})</span>`).join(' ')
          : '<span class="aiu-pill aiu-pill-err">No Batch Workers Available</span>';
        const rtHtml = rtOnlyWorkers.length > 0
          ? ` <span style="opacity:0.55;">|</span> ${rtOnlyWorkers.map((w) => `<span class="aiu-pill aiu-pill-rt" title="Blocked from batch queue">${escapeHtml(w.Name)}: RT Only</span>`).join(' ')}`
          : '';
        summaryEl.innerHTML = `<strong>Batch Pool:</strong> ${batchHtml}${rtHtml}`;
        if (splitBtn) splitBtn.disabled = batchWorkers.length === 0;
      } else {
        splitBar.style.display = 'none';
      }
    }

    // Scanner Target Worker dropdown
    const scanWrap = view.querySelector('#ScanTargetWorkerWrap');
    const scanSel = view.querySelector('#ScanTargetWorker');
    if (scanWrap && scanSel) {
      if (enabledWorkers.length > 1 || rtOnlyWorkers.length > 0) {
        scanWrap.style.display = 'block';
        const prev = scanSel.value || '';
        scanSel.innerHTML = '<option value="">Auto (Split Across Batch Workers)</option>';
        enabledWorkers.forEach((w) => {
          const opt = document.createElement('option');
          opt.value = w.Url;
          if (!w.AllowBatch) {
            opt.disabled = true;
            opt.textContent = `${w.Name} (Real-Time Only — Blocked)`;
          } else {
            opt.textContent = `${w.Name} (max ${w.MaxConcurrentJobs} jobs)`;
          }
          scanSel.appendChild(opt);
        });
        scanSel.value = Array.from(scanSel.options).some((o) => !o.disabled && o.value === prev) ? prev : '';
      } else {
        scanWrap.style.display = 'none';
        scanSel.value = '';
      }
    }
  }

  function syncModalRoleFromCheckboxes() {
    const allowRt = view.querySelector('#WorkerEditAllowRealtime')?.checked !== false;
    const allowBatch = view.querySelector('#WorkerEditAllowBatch')?.checked !== false;
    const roleSel = view.querySelector('#WorkerEditRoleMode');
    const maxJobsWrap = view.querySelector('#WorkerEditMaxJobsWrap');
    if (roleSel) {
      if (allowRt && !allowBatch) roleSel.value = 'realtime_only';
      else if (!allowRt && allowBatch) roleSel.value = 'batch_only';
      else roleSel.value = 'shared';
    }
    if (maxJobsWrap) {
      maxJobsWrap.style.opacity = allowBatch ? '1' : '0.45';
    }
    const maxHeightWrap = view.querySelector('#WorkerEditMaxHeightWrap');
    if (maxHeightWrap) {
      maxHeightWrap.style.opacity = allowBatch ? '1' : '0.45';
    }
  }

  function applyModalRolePreset(role) {
    const rtEl = view.querySelector('#WorkerEditAllowRealtime');
    const batchEl = view.querySelector('#WorkerEditAllowBatch');
    if (!rtEl || !batchEl) return;
    if (role === 'realtime_only') {
      rtEl.checked = true;
      batchEl.checked = false;
    } else if (role === 'batch_only') {
      rtEl.checked = false;
      batchEl.checked = true;
    } else {
      rtEl.checked = true;
      batchEl.checked = true;
    }
    syncModalRoleFromCheckboxes();
  }

  function persistConfiguredWorkers() {
    Dashboard.showLoadingMsg();
    return ApiClient.getPluginConfiguration(AIUpscaleConfig.pluginUniqueId)
      .then((config) => {
        config.Workers = configuredWorkers;
        return ApiClient.updatePluginConfiguration(AIUpscaleConfig.pluginUniqueId, config);
      })
      .then((result) => {
        Dashboard.hideLoadingMsg();
        Dashboard.processPluginConfigurationUpdateResult(result);
        syncWorkersJsonFromState();
        refreshAll(true);
      })
      .catch((err) => {
        Dashboard.hideLoadingMsg();
        Dashboard.alert(`Failed to save worker pool: ${err?.message || err}`);
      });
  }

  function populateModelsWorkerSelect() {
    const wrap = view.querySelector('#ModelsWorkerSelectWrap');
    const sel = view.querySelector('#ModelsWorkerSelect');
    if (!wrap || !sel) return;

    const enabledPool = configuredWorkers.filter((w) => w.Enabled && w.Url);
    if (enabledPool.length <= 1) {
      wrap.style.display = 'none';
      selectedModelsWorkerUrl = '';
      return;
    }

    wrap.style.display = 'block';
    const current = selectedModelsWorkerUrl;
    sel.innerHTML = '';

    enabledPool.forEach((w) => {
      const opt = document.createElement('option');
      opt.value = w.Url;
      opt.textContent = `${w.Name} (${w.Url})`;
      sel.appendChild(opt);
    });

    if (current && enabledPool.some((w) => w.Url === current)) {
      sel.value = current;
    } else {
      sel.value = enabledPool[0].Url;
      selectedModelsWorkerUrl = enabledPool[0].Url;
    }
  }

  function appendMappingRow(fromPrefix = '', toPrefix = '') {
    const list = view.querySelector('#WorkerEditMappingsList');
    if (!list) return;
    const row = document.createElement('div');
    row.className = 'aiu-path-map-row';
    row.innerHTML = `
      <input type="text" class="aiu-modal-input aiu-map-from" placeholder="Jellyfin path (e.g. /media)" value="${escapeHtml(fromPrefix)}" />
      <span class="aiu-path-map-arrow">→</span>
      <input type="text" class="aiu-modal-input aiu-map-to" placeholder="Host path (e.g. /mnt/nas/media or Z:\\Media)" value="${escapeHtml(toPrefix)}" />
      <button type="button" class="raised emby-button aiu-btn-sm button-delete aiu-map-del" title="Remove mapping">×</button>`;
    row.querySelector('.aiu-map-del').addEventListener('click', () => row.remove());
    list.appendChild(row);
  }

  function collectModalWorkerEntry() {
    const mappings = [];
    view.querySelectorAll('#WorkerEditMappingsList .aiu-path-map-row').forEach((row) => {
      const fromPrefix = row.querySelector('.aiu-map-from')?.value?.trim() || '';
      const toPrefix = row.querySelector('.aiu-map-to')?.value?.trim() || '';
      if (fromPrefix && toPrefix) {
        mappings.push({ FromPrefix: fromPrefix, ToPrefix: toPrefix });
      }
    });

    const cpuRaw = view.querySelector('#WorkerEditCpuFallback')?.value || '';
    const gpuParsed = parseInt(view.querySelector('#WorkerEditGpuIndex')?.value, 10);
    return normalizeWorkerEntry({
      Name: view.querySelector('#WorkerEditName')?.value?.trim() || 'Remote Worker',
      Url: view.querySelector('#WorkerEditUrl')?.value?.trim() || '',
      ApiKey: view.querySelector('#WorkerEditApiKey')?.value || '',
      Priority: parseInt(view.querySelector('#WorkerEditPriority')?.value, 10) || 0,
      MaxConcurrentJobs: parseInt(view.querySelector('#WorkerEditMaxJobs')?.value, 10) || 1,
      MaxRealtimeSessions: parseInt(view.querySelector('#WorkerEditMaxRtSessions')?.value, 10) || 0,
      MaxTargetHeight: parseInt(view.querySelector('#WorkerEditMaxTargetHeight')?.value, 10) || 0,
      GpuIndex: Number.isNaN(gpuParsed) ? -1 : gpuParsed,
      Precision: view.querySelector('#WorkerEditPrecision')?.value || '',
      PreferredCodec: view.querySelector('#WorkerEditPreferredCodec')?.value || '',
      PreferredPreset: view.querySelector('#WorkerEditPreferredPreset')?.value || '',
      ChunkSeconds: parseInt(view.querySelector('#WorkerEditChunkSeconds')?.value, 10) || 0,
      AllowCpuEncodeFallback: cpuRaw === '' ? null : (cpuRaw === 'true'),
      Notes: view.querySelector('#WorkerEditNotes')?.value?.trim() || '',
      AllowRealtime: view.querySelector('#WorkerEditAllowRealtime')?.checked !== false,
      AllowBatch: view.querySelector('#WorkerEditAllowBatch')?.checked !== false,
      Enabled: view.querySelector('#WorkerEditEnabled')?.checked !== false,
      PathMappings: mappings,
    });
  }

  function setModalTestResult(kind, text) {
    const banner = view.querySelector('#WorkerEditTestBanner');
    const textEl = view.querySelector('#WorkerEditTestText');
    if (!banner || !textEl) return;
    banner.style.display = 'flex';
    banner.classList.remove('aiu-status-ok', 'aiu-status-err', 'aiu-status-checking', 'aiu-status-info');
    banner.classList.add(
      kind === 'ok' ? 'aiu-status-ok' : (kind === 'err' ? 'aiu-status-err' : 'aiu-status-checking')
    );
    textEl.textContent = text;
  }

  function openWorkerNodeModal(index = -1) {
    editingWorkerIndex = index;
    const modal = view.querySelector('#WorkerNodeModal');
    const title = view.querySelector('#WorkerNodeModalTitle');
    const testBanner = view.querySelector('#WorkerEditTestBanner');
    if (testBanner) testBanner.style.display = 'none';

    const existing = index >= 0 && configuredWorkers[index]
      ? configuredWorkers[index]
      : {
          Name: configuredWorkers.length === 0 ? 'Primary Worker' : `GPU Host ${configuredWorkers.length + 1}`,
          Url: configuredWorkers.length === 0 ? (view.querySelector('#WorkerUrl')?.value?.trim() || 'http://aiupscale-worker:7865') : 'http://192.168.1.50:7865',
          ApiKey: '',
          Priority: configuredWorkers.length,
          MaxConcurrentJobs: 1,
          MaxRealtimeSessions: 0,
          MaxTargetHeight: 0,
          GpuIndex: -1,
          Precision: '',
          PreferredCodec: '',
          PreferredPreset: '',
          ChunkSeconds: 0,
          AllowCpuEncodeFallback: null,
          Notes: '',
          AllowRealtime: true,
          AllowBatch: true,
          Enabled: true,
          PathMappings: [],
        };

    if (title) title.textContent = index >= 0 ? `Edit Worker Host — ${existing.Name}` : 'Add GPU Worker Host';
    view.querySelector('#WorkerEditName').value = existing.Name || '';
    view.querySelector('#WorkerEditUrl').value = existing.Url || '';
    view.querySelector('#WorkerEditApiKey').value = existing.ApiKey || '';
    view.querySelector('#WorkerEditPriority').value = existing.Priority ?? 0;
    view.querySelector('#WorkerEditMaxJobs').value = existing.MaxConcurrentJobs ?? 1;
    view.querySelector('#WorkerEditMaxRtSessions').value = existing.MaxRealtimeSessions ?? 0;
    view.querySelector('#WorkerEditMaxTargetHeight').value = String(existing.MaxTargetHeight ?? 0);
    view.querySelector('#WorkerEditGpuIndex').value = existing.GpuIndex ?? -1;
    view.querySelector('#WorkerEditPrecision').value = existing.Precision || '';
    view.querySelector('#WorkerEditPreferredCodec').value = existing.PreferredCodec || '';
    view.querySelector('#WorkerEditPreferredPreset').value = existing.PreferredPreset || '';
    view.querySelector('#WorkerEditChunkSeconds').value = existing.ChunkSeconds ?? 0;
    view.querySelector('#WorkerEditCpuFallback').value =
      existing.AllowCpuEncodeFallback === true ? 'true' : (existing.AllowCpuEncodeFallback === false ? 'false' : '');
    view.querySelector('#WorkerEditNotes').value = existing.Notes || '';
    const overridesDetails = view.querySelector('#WorkerEditOverridesDetails');
    if (overridesDetails) {
      overridesDetails.open = formatWorkerOverrideBadges(existing).length > 0 || Boolean(existing.Notes);
    }
    view.querySelector('#WorkerEditAllowRealtime').checked = existing.AllowRealtime !== false;
    view.querySelector('#WorkerEditAllowBatch').checked = existing.AllowBatch !== false;
    view.querySelector('#WorkerEditEnabled').checked = existing.Enabled !== false;
    syncModalRoleFromCheckboxes();

    const list = view.querySelector('#WorkerEditMappingsList');
    if (list) {
      list.innerHTML = '';
      (existing.PathMappings || []).forEach((m) => appendMappingRow(m.FromPrefix, m.ToPrefix));
    }

    if (modal) modal.style.display = 'flex';
  }

  function closeWorkerNodeModal() {
    const modal = view.querySelector('#WorkerNodeModal');
    if (modal) modal.style.display = 'none';
  }

  function testWorkerNodeConfig(entry, onResult) {
    return apiPostJson('AIUpscale/Workers/Test', {
      Name: entry.Name,
      Url: entry.Url,
      ApiKey: entry.ApiKey,
      Priority: entry.Priority,
      MaxConcurrentJobs: entry.MaxConcurrentJobs,
      AllowRealtime: entry.AllowRealtime,
      AllowBatch: entry.AllowBatch,
      PathMappings: entry.PathMappings,
    })
      .then((res) => {
        if (onResult) onResult(res, null);
        return res;
      })
      .catch((err) => {
        if (onResult) onResult(null, err);
        throw err;
      });
  }

  function refreshAll(forceWorkerRefresh = false) {
    refreshStatus();
    refreshWorkerPool(forceWorkerRefresh);
    refreshGpus();
    refreshModels();
    refreshJobs();
    const scannerPanel = view.querySelector('#TabPanelScanner');
    if (scannerLoadedOnce || (scannerPanel && scannerPanel.classList.contains('is-active'))) {
      runMediaScan(scannerOffset);
    }
  }

  function refreshWorkerPool(forceRefresh = false) {
    const tbody = view.querySelector('#WorkerPoolTableBody');
    if (!tbody) return;
    const url = forceRefresh ? 'AIUpscale/Workers?refresh=true' : 'AIUpscale/Workers';
    ApiClient.getJSON(ApiClient.getUrl(url))
      .then((nodes) => {
        const list = nodes || [];
        lastWorkerStatuses = list;
        tbody.innerHTML = '';
        if (list.length === 0) {
          tbody.innerHTML = '<tr><td colspan="6" class="aiu-empty">No worker nodes configured. Click "+ Add Worker Host" to build a multi-host pool.</td></tr>';
          return;
        }

        const isExplicitPool = configuredWorkers.length > 0;
        list.forEach((n) => {
          const tr = document.createElement('tr');
          let statusHtml;
          if (n.Enabled === false) {
            statusHtml = '<span class="aiu-pill aiu-pill-muted">Disabled</span>';
          } else if (n.Online && n.AuthValid === false) {
            statusHtml = `<span class="aiu-pill aiu-pill-warn" title="${escapeHtml(n.Error || '')}">Auth Error</span>`;
          } else if (n.Online) {
            statusHtml = '<span class="aiu-pill aiu-pill-ok">Online</span>';
          } else {
            statusHtml = `<span class="aiu-pill aiu-pill-err" title="${escapeHtml(n.Error || '')}">Offline</span>`;
          }

          const metaBits = [];
          if (n.LatencyMs !== null && n.LatencyMs !== undefined && n.Enabled !== false) {
            metaBits.push(`${n.LatencyMs} ms`);
          }
          if (n.RuntimeTier) metaBits.push(`${n.RuntimeTier} tier`);
          if (n.Version) metaBits.push(`v${n.Version}`);
          if (n.Error && !n.Online) metaBits.push(n.Error);

          const gpuSummary = n.GpuCount > 0
            ? `${n.GpuCount} GPU${n.GpuCount === 1 ? '' : 's'} (${(n.GpuNames || []).slice(0, 2).join(', ')})`
            : (n.Online ? '0 GPUs' : '-');
          const isRtOnly = Boolean(n.AllowRealtime && !n.AllowBatch);
          const isBatchOnly = Boolean(!n.AllowRealtime && n.AllowBatch);
          const rtSessionsNote = n.ActiveRealtimeSessions > 0 ? ` · ${n.ActiveRealtimeSessions} live` : '';
          const loadSummary = isRtOnly
            ? `Batch Blocked${rtSessionsNote}`
            : `Batch: ${n.ActiveBatchJobs || 0} / ${n.MaxConcurrentJobs || 1}${rtSessionsNote}`;
          let rolesHtml;
          if (isRtOnly) {
            rolesHtml = '<span class="aiu-pill aiu-pill-rt">Real-Time Only</span>';
          } else if (isBatchOnly) {
            rolesHtml = '<span class="aiu-pill aiu-pill-info">Batch Queue Only</span>';
          } else if (n.AllowRealtime && n.AllowBatch) {
            rolesHtml = '<span class="aiu-pill aiu-pill-ok">Realtime + Batch</span>';
          } else {
            rolesHtml = '<span class="aiu-pill aiu-pill-muted">No Roles</span>';
          }
          const mapBadge = n.PathMappingCount > 0
            ? ` <span class="aiu-pill aiu-pill-info" title="${escapeHtml(n.PathMappingCount)} path mapping(s)">${escapeHtml(n.PathMappingCount)} path map</span>`
            : '';
          const overrideBadges = formatWorkerOverrideBadges(n)
            .map((b) => `<span class="aiu-pill aiu-pill-muted">${escapeHtml(b)}</span>`)
            .join('');
          const notesHtml = n.Notes
            ? `<div class="fieldDescription" style="font-style:italic;">${escapeHtml(n.Notes)}</div>`
            : '';
          const freeGb = n.CacheFreeGb !== null && n.CacheFreeGb !== undefined
            ? `${Number(n.CacheFreeGb).toFixed(1)} GB`
            : '-';

          const poolIdx = isExplicitPool
            ? configuredWorkers.findIndex((w) => w.Url.toLowerCase() === String(n.Url || '').toLowerCase())
            : -1;
          const canStepMax = poolIdx >= 0 && !isRtOnly;
          const stepperHtml = canStepMax
            ? `<div class="aiu-stepper" style="margin-top:4px;">
                 <span class="fieldDescription">Max batch:</span>
                 <button type="button" class="aiu-stepper-btn aiu-step-dec" title="Decrease max concurrent batch jobs">−</button>
                 <strong>${escapeHtml(n.MaxConcurrentJobs || 1)}</strong>
                 <button type="button" class="aiu-stepper-btn aiu-step-inc" title="Increase max concurrent batch jobs">+</button>
               </div>`
            : '';

          tr.innerHTML = `
            <td>
              <strong>${escapeHtml(n.Name)}</strong>${mapBadge}
              <div class="fieldDescription"><code>${escapeHtml(n.Url)}</code></div>
              ${notesHtml}
              ${overrideBadges ? `<div class="aiu-badge-row">${overrideBadges}</div>` : ''}
            </td>
            <td>
              ${statusHtml}
              <div class="fieldDescription">${escapeHtml(metaBits.join(' · '))}</div>
            </td>
            <td>
              <div>${escapeHtml(gpuSummary)}</div>
              <div class="fieldDescription">${escapeHtml(loadSummary)}</div>
              ${stepperHtml}
            </td>
            <td>
              <div>${rolesHtml}</div>
              <div class="fieldDescription">Priority ${escapeHtml(n.Priority ?? 0)}</div>
            </td>
            <td>${escapeHtml(freeGb)}</td>
            <td class="aiu-actions"></td>`;

          if (canStepMax) {
            tr.querySelector('.aiu-step-dec')?.addEventListener('click', () => {
              const cur = configuredWorkers[poolIdx].MaxConcurrentJobs || 1;
              if (cur > 1) {
                configuredWorkers[poolIdx].MaxConcurrentJobs = cur - 1;
                persistConfiguredWorkers();
              }
            });
            tr.querySelector('.aiu-step-inc')?.addEventListener('click', () => {
              const cur = configuredWorkers[poolIdx].MaxConcurrentJobs || 1;
              if (cur < 16) {
                configuredWorkers[poolIdx].MaxConcurrentJobs = cur + 1;
                persistConfiguredWorkers();
              }
            });
          }

          const actionsCell = tr.querySelector('.aiu-actions');

          if (poolIdx >= 0) {
            const rtLockBtn = document.createElement('button');
            rtLockBtn.type = 'button';
            rtLockBtn.className = 'raised emby-button aiu-btn-sm';
            rtLockBtn.textContent = isRtOnly ? 'Allow Batch' : 'Lock RT Only';
            rtLockBtn.title = isRtOnly
              ? 'Allow this worker to process batch pre-upscaling queue jobs again'
              : 'Block batch queue jobs on this host so its GPU is reserved exclusively for Real-Time playback';
            rtLockBtn.addEventListener('click', () => {
              const target = configuredWorkers[poolIdx];
              if (target.AllowRealtime && !target.AllowBatch) {
                target.AllowBatch = true;
              } else {
                target.AllowRealtime = true;
                target.AllowBatch = false;
              }
              persistConfiguredWorkers();
            });
            actionsCell.appendChild(rtLockBtn);

            const editBtn = document.createElement('button');
            editBtn.type = 'button';
            editBtn.className = 'raised emby-button aiu-btn-sm';
            editBtn.textContent = 'Edit';
            editBtn.addEventListener('click', () => openWorkerNodeModal(poolIdx));
            actionsCell.appendChild(editBtn);

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'raised emby-button aiu-btn-sm button-delete';
            delBtn.textContent = 'Remove';
            delBtn.addEventListener('click', () => {
              configuredWorkers.splice(poolIdx, 1);
              persistConfiguredWorkers();
            });
            actionsCell.appendChild(delBtn);
          } else {
            const promoteBtn = document.createElement('button');
            promoteBtn.type = 'button';
            promoteBtn.className = 'raised emby-button aiu-btn-sm';
            promoteBtn.textContent = 'Add to Pool';
            promoteBtn.title = 'Add this primary worker as the first entry in your multi-host pool so you can add secondary hosts alongside it';
            promoteBtn.addEventListener('click', () => {
              configuredWorkers = [normalizeWorkerEntry({
                Name: 'Primary Worker',
                Url: view.querySelector('#WorkerUrl')?.value?.trim() || n.Url,
                ApiKey: view.querySelector('#WorkerApiKey')?.value || '',
                Priority: 0,
                MaxConcurrentJobs: parseInt(view.querySelector('#MaxConcurrentJobs')?.value, 10) || 1,
                AllowRealtime: true,
                AllowBatch: true,
                Enabled: true,
              })];
              persistConfiguredWorkers();
            });
            actionsCell.appendChild(promoteBtn);
          }

          tbody.appendChild(tr);
        });
        renderQueueWorkerBoard(lastJobsList);
      })
      .catch(() => {
        tbody.innerHTML = '<tr><td colspan="6" class="aiu-empty">Unable to probe worker pool.</td></tr>';
      });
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

        const totalWorkers = Number(status.TotalWorkerCount || 1);
        const onlineWorkers = Number(status.OnlineWorkerCount || (status.WorkerReachable ? 1 : 0));

        if (status.WorkerReachable) {
          const trt = status.TensorRtVersion ? `, TensorRT ${status.TensorRtVersion}` : '';
          const tier = status.WorkerTier || 'unknown';
          const ver = status.WorkerVersion || '?';
          const poolPrefix = totalWorkers > 1
            ? `${onlineWorkers}/${totalWorkers} workers online`
            : 'Worker reachable';
          setWorkerVisualState(
            'ok',
            `${poolPrefix} (${tier} tier, v${ver}${trt}).`,
            totalWorkers > 1
              ? `${onlineWorkers}/${totalWorkers} online · ${tier} tier`
              : `${tier} tier${status.TensorRtVersion ? ` · TRT ${status.TensorRtVersion}` : ''}`
          );
          if (totalWorkers > 1) {
            const statVal = view.querySelector('#StatWorkerValue');
            const headerPillText = view.querySelector('#WorkerHeaderPillText');
            if (statVal) statVal.textContent = `${onlineWorkers} / ${totalWorkers}`;
            if (headerPillText) headerPillText.textContent = `${onlineWorkers}/${totalWorkers} workers online`;
          }
        } else {
          const errMsg = status.WorkerError || 'connection failed';
          setWorkerVisualState(
            'err',
            totalWorkers > 1
              ? `0/${totalWorkers} workers reachable: ${errMsg}`
              : `Worker unreachable: ${errMsg}`,
            errMsg
          );
        }

        const diskBanner = view.querySelector('#DiskSpaceWarningBanner');
        if (diskBanner) {
          if (status.DiskSpaceLow) {
            const freeGb = status.CacheFreeGb !== null && status.CacheFreeGb !== undefined
              ? Number(status.CacheFreeGb).toFixed(1)
              : '?';
            const minGb = Number(status.MinFreeGb || 0).toFixed(1);
            diskBanner.style.display = 'block';
            diskBanner.textContent = `Low disk space warning: worker cache volume has ${freeGb} GB free (threshold ${minGb} GB). Batch jobs are paused until space is freed.`;
          } else {
            diskBanner.style.display = 'none';
          }
        }

        const injectionActive = Boolean(status.MiddlewareInjectionActive || status.FileTransformationRegistered);
        if (injBanner) {
          injBanner.classList.remove('aiu-status-ok', 'aiu-status-info');
          injBanner.classList.add(injectionActive ? 'aiu-status-ok' : 'aiu-status-info');
        }
        if (injText) {
          if (status.MiddlewareInjectionActive) {
            injText.textContent = 'Web & Media Player OSD button: active automatically (built-in injection middleware).';
          } else if (status.FileTransformationRegistered) {
            injText.textContent = 'Web & Media Player OSD button: active via File Transformation plugin.';
          } else {
            injText.textContent = 'Web player injection: automatic middleware inactive (native Version selector remains active).';
          }
        }
        const snippetBox = view.querySelector('#ManualSnippetContainer');
        if (snippetBox) {
          snippetBox.style.display = injectionActive ? 'none' : 'block';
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
        renderGpuIndexCheckboxes(gpus);

        tbody.innerHTML = '';
        if (gpus.length === 0) {
          if (statSub) statSub.textContent = 'No NVIDIA GPUs detected';
          tbody.innerHTML = '<tr><td colspan="9" class="aiu-empty">No NVIDIA GPUs detected by worker.</td></tr>';
          return;
        }

        const primary = gpus[0];
        const distinctHosts = new Set(gpus.map((g) => g.worker_name || 'Primary Worker')).size;
        if (statSub) {
          if (distinctHosts > 1) {
            statSub.textContent = `${gpus.length} GPUs across ${distinctHosts} worker hosts`;
          } else {
            const freeGb = ((primary.free_vram_mb || 0) / 1024).toFixed(1);
            const totalGb = ((primary.total_vram_mb || 0) / 1024).toFixed(1);
            statSub.textContent = `${primary.name} · ${freeGb}/${totalGb} GB free`;
          }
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
            <td><span class="aiu-pill aiu-pill-muted">${escapeHtml(g.worker_name || 'Primary')}</span></td>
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
        tbody.innerHTML = '<tr><td colspan="9" class="aiu-empty">Unable to query GPUs (worker unreachable).</td></tr>';
      });
  }

  function refreshModels() {
    const tbody = view.querySelector('#ModelsTableBody');
    const statVal = view.querySelector('#StatModelsValue');
    const statSub = view.querySelector('#StatModelsSub');
    const tabCount = view.querySelector('#TabCountModels');
    const targetWorkerUrl = selectedModelsWorkerUrl || '';
    const workerQuery = targetWorkerUrl ? `?workerUrl=${encodeURIComponent(targetWorkerUrl)}` : '';
    const hasMultiWorkerPool = configuredWorkers.filter((w) => w.Enabled && w.Url).length > 1;

    ApiClient.getJSON(ApiClient.getUrl(`AIUpscale/Models${workerQuery}`))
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
        populateScannerModelSelect(list);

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

          const showActionError = (action, err) => {
            Dashboard.hideLoadingMsg();
            let detail = 'Request failed';
            if (err && typeof err === 'object') {
              if (err.responseJSON && (err.responseJSON.error || err.responseJSON.detail)) {
                detail = err.responseJSON.error || err.responseJSON.detail;
              } else if (err.statusText) {
                detail = `${err.status || ''} ${err.statusText}`.trim();
              } else if (err.message) {
                detail = err.message;
              }
            } else if (err) {
              detail = String(err);
            }
            Dashboard.alert(`${action} failed for ${spec.name}: ${detail}`);
          };

          if (!spec.builtin && !m.installed) {
            addModelBtn('Install', 'button-submit', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Install${workerQuery}`, 'POST')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch((err) => showActionError('Model install', err));
            });
          }
          if (!spec.builtin && hasMultiWorkerPool) {
            addModelBtn('Install All', '', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Install?workerUrl=all`, 'POST')
                .then((res) => {
                  Dashboard.hideLoadingMsg();
                  Dashboard.alert(`Installed ${spec.name} on ${res.succeeded}/${res.total} online worker host(s).`);
                  refreshModels();
                })
                .catch((err) => showActionError('Multi-host model install', err));
            });
          }
          if (!spec.builtin && m.installed) {
            addModelBtn(m.engine_ready ? 'Rebuild TRT' : 'Build TRT', m.engine_ready ? '' : 'button-submit', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Engine${workerQuery}`, 'POST')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch((err) => showActionError('TensorRT build', err));
            });
          }
          if (m.installed || spec.builtin) {
            addModelBtn('Benchmark', '', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}/Benchmark${workerQuery}`, 'POST')
                .then((res) => {
                  Dashboard.hideLoadingMsg();
                  Dashboard.alert(`${spec.name}: ${res.fps} FPS (${res.realtime_24fps ? 'real-time capable' : 'pre-upscale only'})`);
                })
                .catch((err) => showActionError('Benchmark', err));
            });
          }
          if (!spec.builtin && m.installed) {
            addModelBtn('Delete', 'button-delete', () => {
              Dashboard.showLoadingMsg();
              apiFetch(`AIUpscale/Models/${encodeURIComponent(spec.id)}${workerQuery}`, 'DELETE')
                .then(() => { Dashboard.hideLoadingMsg(); refreshModels(); })
                .catch((err) => showActionError('Model delete', err));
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

  function renderQueueWorkerBoard(jobs) {
    const board = view.querySelector('#QueueWorkerBoard');
    const filterBadge = view.querySelector('#QueueWorkerFilterBadge');
    const filterText = view.querySelector('#QueueWorkerFilterText');
    if (!board) return;

    const jobList = jobs || [];
    const statusByUrl = new Map();
    (lastWorkerStatuses || []).forEach((s) => {
      if (s && s.Url) statusByUrl.set(String(s.Url).toLowerCase().replace(/\/+$/, ''), s);
    });

    const hosts = [];
    const seenUrls = new Set();
    const sourceList = configuredWorkers.length > 0
      ? configuredWorkers.filter((w) => w.Enabled && w.Url)
      : (lastWorkerStatuses || []).filter((s) => s.Enabled !== false);

    sourceList.forEach((w) => {
      const normUrl = String(w.Url || '').toLowerCase().replace(/\/+$/, '');
      if (!normUrl || seenUrls.has(normUrl)) return;
      seenUrls.add(normUrl);
      const live = statusByUrl.get(normUrl);
      hosts.push({
        Name: w.Name || live?.Name || normUrl,
        Url: String(w.Url || '').replace(/\/+$/, ''),
        NormUrl: normUrl,
        Online: live ? Boolean(live.Online) : true,
        AllowRealtime: w.AllowRealtime !== false,
        AllowBatch: w.AllowBatch !== false,
        MaxConcurrentJobs: w.MaxConcurrentJobs || live?.MaxConcurrentJobs || 1,
        MaxTargetHeight: w.MaxTargetHeight || live?.MaxTargetHeight || 0,
        GpuNames: live?.GpuNames || [],
        ActiveRealtimeSessions: live?.ActiveRealtimeSessions || 0,
        Precision: w.Precision || live?.Precision || '',
        PreferredCodec: w.PreferredCodec || live?.PreferredCodec || '',
      });
    });

    // Also surface any worker URLs present on active jobs that weren't in configuredWorkers yet.
    jobList.forEach((j) => {
      const u = String(j.WorkerUrl || '').replace(/\/+$/, '');
      const nu = u.toLowerCase();
      if (nu && !seenUrls.has(nu)) {
        seenUrls.add(nu);
        hosts.push({
          Name: j.WorkerName || u,
          Url: u,
          NormUrl: nu,
          Online: true,
          AllowRealtime: true,
          AllowBatch: true,
          MaxConcurrentJobs: 1,
          MaxTargetHeight: 0,
          GpuNames: [],
          ActiveRealtimeSessions: 0,
          Precision: '',
          PreferredCodec: '',
        });
      }
    });

    if (hosts.length === 0) {
      board.style.display = 'none';
      if (filterBadge) filterBadge.style.display = 'none';
      return;
    }

    board.style.display = 'grid';
    board.innerHTML = '';

    hosts.forEach((h) => {
      const activeJobs = jobList.filter((j) =>
        ['Analyzing', 'Processing', 'Muxing', 'Finalizing'].includes(j.State) &&
        String(j.WorkerUrl || '').toLowerCase().replace(/\/+$/, '') === h.NormUrl
      );
      const queuedForHost = jobList.filter((j) =>
        ['Queued', 'Interrupted', 'Paused'].includes(j.State) &&
        String(j.PreferredWorkerUrl || '').toLowerCase().replace(/\/+$/, '') === h.NormUrl
      );

      const isRtOnly = h.AllowRealtime && !h.AllowBatch;
      const isSelected = queueFilterWorkerUrl && queueFilterWorkerUrl.toLowerCase() === h.NormUrl;
      const card = document.createElement('div');
      card.className = [
        'aiu-worker-card',
        isSelected ? 'is-selected' : '',
        !h.Online ? 'is-offline' : (isRtOnly ? 'is-rt-only' : (activeJobs.length > 0 ? 'is-busy' : '')),
      ].filter(Boolean).join(' ');
      card.title = isSelected ? 'Click to show jobs from all workers' : `Click to filter queue to ${h.Name}`;

      const dotColor = !h.Online ? '#ff6b6b' : (isRtOnly ? '#ce93d8' : (activeJobs.length > 0 ? '#00a4dc' : '#4caf50'));
      const slotPill = !h.Online
        ? '<span class="aiu-pill aiu-pill-err">Offline</span>'
        : (isRtOnly
          ? '<span class="aiu-pill aiu-pill-rt">Real-Time Only</span>'
          : `<span class="aiu-pill ${activeJobs.length > 0 ? 'aiu-pill-info' : 'aiu-pill-ok'}">${activeJobs.length} / ${escapeHtml(h.MaxConcurrentJobs)} active</span>`);

      let bodyHtml;
      if (!h.Online) {
        bodyHtml = '<div class="fieldDescription">Host unreachable</div>';
      } else if (isRtOnly) {
        const rtText = h.ActiveRealtimeSessions > 0
          ? `Streaming ${h.ActiveRealtimeSessions} live real-time session(s) · Batch queue blocked`
          : 'Reserved exclusively for live real-time playback · Batch queue blocked';
        bodyHtml = `<div class="fieldDescription">${escapeHtml(rtText)}</div>`;
      } else if (activeJobs.length === 0) {
        bodyHtml = '<div class="fieldDescription">Idle — ready for next queued job</div>';
      } else {
        bodyHtml = `<div class="aiu-worker-card-jobs">${activeJobs.map((j) => {
          const pct = Math.max(0, Math.min(100, Number(j.ProgressPercent || 0)));
          const fpsTxt = Number(j.AvgFps || 0) > 0 ? ` · ${Number(j.AvgFps).toFixed(1)} fps` : '';
          const etaTxt = j.EtaSeconds > 0 ? ` · ETA ${Math.ceil(j.EtaSeconds / 60)}m` : '';
          return `
            <div class="aiu-worker-job-item">
              <div class="aiu-worker-job-title" title="${escapeHtml(j.ItemName)}">${escapeHtml(j.ItemName)}</div>
              <div class="aiu-progress-track" style="height:5px; margin: 4px 0;">
                <div class="aiu-progress-fill" style="width:${pct.toFixed(1)}%"></div>
              </div>
              <div class="aiu-progress-meta">${escapeHtml(j.State)} · ${pct.toFixed(1)}% (${escapeHtml(j.CompletedChunks)}/${escapeHtml(j.TotalChunks)})${escapeHtml(fpsTxt)}${escapeHtml(etaTxt)} · ${escapeHtml(j.TargetHeight)}p</div>
            </div>`;
        }).join('')}</div>`;
      }

      const footBits = [];
      if (h.GpuNames.length > 0) footBits.push(h.GpuNames[0]);
      if (h.MaxTargetHeight > 0) footBits.push(`≤${h.MaxTargetHeight}p`);
      if (h.PreferredCodec) footBits.push(h.PreferredCodec);
      if (h.Precision) footBits.push(h.Precision.toUpperCase());
      const rightFoot = queuedForHost.length > 0
        ? `${queuedForHost.length} assigned in queue`
        : (h.ActiveRealtimeSessions > 0 ? `${h.ActiveRealtimeSessions} live RT` : 'Click to filter');

      card.innerHTML = `
        <div class="aiu-worker-card-head">
          <div class="aiu-worker-card-name">
            <span class="aiu-status-dot" style="background:${dotColor};"></span>
            <span>${escapeHtml(h.Name)}</span>
          </div>
          ${slotPill}
        </div>
        ${bodyHtml}
        <div class="aiu-worker-card-foot">
          <span>${escapeHtml(footBits.join(' · ') || h.Url)}</span>
          <span>${escapeHtml(rightFoot)}</span>
        </div>`;

      card.addEventListener('click', () => {
        queueFilterWorkerUrl = isSelected ? '' : h.Url;
        renderQueueJobsTable(lastJobsList);
      });
      board.appendChild(card);
    });

    if (filterBadge && filterText) {
      if (queueFilterWorkerUrl) {
        const matched = hosts.find((h) => h.NormUrl === queueFilterWorkerUrl.toLowerCase().replace(/\/+$/, ''));
        filterBadge.style.display = 'inline-flex';
        filterText.textContent = `Worker: ${matched ? matched.Name : queueFilterWorkerUrl}`;
      } else {
        filterBadge.style.display = 'none';
      }
    }
  }

  function renderQueueJobsTable(jobs) {
    const tbody = view.querySelector('#JobsTableBody');
    const list = jobs || [];
    renderQueueWorkerBoard(list);

    const normFilter = queueFilterWorkerUrl ? queueFilterWorkerUrl.toLowerCase().replace(/\/+$/, '') : '';
    const filtered = normFilter
      ? list.filter((j) =>
          String(j.WorkerUrl || '').toLowerCase().replace(/\/+$/, '') === normFilter ||
          String(j.PreferredWorkerUrl || '').toLowerCase().replace(/\/+$/, '') === normFilter
        )
      : list;

    tbody.innerHTML = '';
    if (filtered.length === 0) {
      tbody.innerHTML = normFilter
        ? '<tr><td colspan="6" class="aiu-empty">No jobs assigned to this worker. Click the worker card or × above to show all jobs.</td></tr>'
        : '<tr><td colspan="6" class="aiu-empty">No pre-upscale jobs queued yet.</td></tr>';
      return;
    }

    const enabledPool = configuredWorkers.filter((w) => w.Enabled && w.Url);
    const showWorkerPicker = enabledPool.length > 1 || enabledPool.some((w) => !w.AllowBatch);

    filtered.forEach((j) => {
      const pct = Math.max(0, Math.min(100, Number(j.ProgressPercent || 0)));
      const fillClass = j.State === 'Completed'
        ? 'aiu-progress-fill is-done'
        : (j.State === 'Failed' ? 'aiu-progress-fill is-err' : 'aiu-progress-fill');
      const fpsInfo = j.State === 'Processing' && Number(j.AvgFps || 0) > 0
        ? ` · ${Number(j.AvgFps).toFixed(1)} fps${j.EtaSeconds > 0 ? ` · ETA ${Math.ceil(j.EtaSeconds / 60)}m` : ''}`
        : '';
      const isRunning = ['Processing', 'Analyzing', 'Muxing', 'Finalizing'].includes(j.State);
      const canReassign = showWorkerPicker && !isRunning && j.State !== 'Completed';
      const displayWorkerName = j.WorkerName || j.PreferredWorkerName;
      const displayWorkerUrl = j.WorkerUrl || j.PreferredWorkerUrl || '';
      let workerLabel;
      if (isRunning && displayWorkerName) {
        workerLabel = `<span class="aiu-pill aiu-pill-info" title="${escapeHtml(displayWorkerUrl)}">● ${escapeHtml(displayWorkerName)}</span>`;
      } else if (j.State === 'Completed' && displayWorkerName) {
        workerLabel = `<span class="aiu-pill aiu-pill-ok" title="${escapeHtml(displayWorkerUrl)}">✓ ${escapeHtml(displayWorkerName)}</span>`;
      } else if (displayWorkerName) {
        workerLabel = `<span class="aiu-pill aiu-pill-muted" title="${escapeHtml(displayWorkerUrl)}">${escapeHtml(displayWorkerName)}</span>`;
      } else {
        workerLabel = '<span class="fieldDescription">Auto</span>';
      }

      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${escapeHtml(j.ItemName)}</strong></td>
        <td>${escapeHtml(j.ModelId)} → ${escapeHtml(j.TargetHeight)}p</td>
        <td class="aiu-job-worker-cell">${canReassign ? '' : workerLabel}</td>
        <td>${jobStatePill(j.State)}</td>
        <td class="aiu-progress-wrap">
          <div class="aiu-progress-track"><div class="${fillClass}" style="width:${pct.toFixed(1)}%"></div></div>
          <div class="aiu-progress-meta">${pct.toFixed(1)}% (${escapeHtml(j.CompletedChunks)}/${escapeHtml(j.TotalChunks)} chunks)${escapeHtml(fpsInfo)}</div>
        </td>
        <td class="aiu-actions"></td>`;

      if (canReassign) {
        const cell = tr.querySelector('.aiu-job-worker-cell');
        const sel = document.createElement('select');
        sel.className = 'aiu-queue-worker-select';
        sel.title = 'Assign this queued job to a specific batch worker or leave on Auto (Split)';
        const autoOpt = document.createElement('option');
        autoOpt.value = '';
        autoOpt.textContent = 'Auto (Split)';
        sel.appendChild(autoOpt);
        enabledPool.forEach((w) => {
          const opt = document.createElement('option');
          opt.value = w.Url;
          if (!w.AllowBatch) {
            opt.disabled = true;
            opt.textContent = `${w.Name} (RT Only)`;
          } else if (w.MaxTargetHeight > 0 && Number(j.TargetHeight || 0) > w.MaxTargetHeight) {
            opt.disabled = true;
            opt.textContent = `${w.Name} (Max ${w.MaxTargetHeight}p)`;
          } else {
            opt.textContent = w.Name;
          }
          sel.appendChild(opt);
        });
        sel.value = j.PreferredWorkerUrl || '';
        sel.addEventListener('change', () => {
          sel.disabled = true;
          apiPostJson(`AIUpscale/Jobs/${encodeURIComponent(j.Id)}/AssignWorker`, {
            WorkerUrl: sel.value || null,
          })
            .then(() => refreshJobs())
            .catch((err) => {
              const detail = err?.responseJSON?.error || err?.message || String(err);
              Dashboard.alert(`Failed to assign worker: ${detail}`);
              refreshJobs();
            });
        });
        cell.appendChild(sel);
      }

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
      } else if (j.State === 'Paused' || j.State === 'Interrupted' || j.State === 'Cancelled') {
        addBtn('Resume', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}/Resume?applyCurrentOptions=true`, 'POST', 'button-submit');
      } else if (j.State === 'Failed') {
        addBtn('Retry', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}/Retry?applyCurrentOptions=true`, 'POST', 'button-submit');
      }
      if (j.State !== 'Completed' && j.State !== 'Cancelled') {
        addBtn('Cancel', `AIUpscale/Jobs/${encodeURIComponent(j.Id)}`, 'DELETE', 'button-delete');
      }
      tbody.appendChild(tr);
    });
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
        lastJobsList = list;
        const activeCount = list.filter((j) =>
          j.State === 'Queued' || j.State === 'Analyzing' || j.State === 'Processing' || j.State === 'Muxing' || j.State === 'Finalizing'
        ).length;
        const completedCount = list.filter((j) => j.State === 'Completed').length;
        const clearableCount = list.filter((j) => j.State === 'Failed' || j.State === 'Cancelled').length;
        const stoppableCount = list.filter((j) =>
          j.State !== 'Completed' && j.State !== 'Failed' && j.State !== 'Cancelled'
        ).length;
        const resumableCount = list.filter((j) =>
          j.State === 'Paused' || j.State === 'Interrupted' || j.State === 'Cancelled' || j.State === 'Failed'
        ).length;

        const resumeAllBtn = view.querySelector('#ResumeAllJobsBtn');
        if (resumeAllBtn) {
          resumeAllBtn.disabled = resumableCount === 0;
          const labelSpan = resumeAllBtn.querySelector('span');
          if (labelSpan) {
            labelSpan.textContent = resumableCount > 0
              ? `Resume All (${resumableCount})`
              : 'Resume All';
          }
        }

        const stopAllBtn = view.querySelector('#StopAllJobsBtn');
        if (stopAllBtn) {
          stopAllBtn.disabled = stoppableCount === 0;
          const labelSpan = stopAllBtn.querySelector('span');
          if (labelSpan) {
            labelSpan.textContent = stoppableCount > 0
              ? `Stop All (${stoppableCount})`
              : 'Stop All';
          }
        }

        const clearBtn = view.querySelector('#ClearQueueBtn');
        if (clearBtn) {
          clearBtn.disabled = clearableCount === 0;
          const labelSpan = clearBtn.querySelector('span');
          if (labelSpan) {
            labelSpan.textContent = clearableCount > 0
              ? `Clear Failed / Cancelled (${clearableCount})`
              : 'Clear Failed / Cancelled';
          }
        }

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

        renderQueueJobsTable(list);
      })
      .catch(() => {
        tbody.innerHTML = '<tr><td colspan="6" class="aiu-empty">Failed to load jobs.</td></tr>';
      });
  }

  function populateScannerModelSelect(models) {
    const selectEl = view.querySelector('#ScanModelId');
    if (!selectEl) return;
    const current = selectEl.value || 'auto';
    selectEl.innerHTML = '';

    const autoOpt = document.createElement('option');
    autoOpt.value = 'auto';
    autoOpt.textContent = 'Auto (Smart Per-Item)';
    selectEl.appendChild(autoOpt);

    (models || []).forEach((m) => {
      if (!m.spec) return;
      const opt = document.createElement('option');
      opt.value = m.spec.id;
      const readiness = m.spec.builtin
        ? 'Built-in'
        : (m.installed ? (m.engine_ready ? 'TRT Ready' : 'Installed') : 'Not Installed');
      opt.textContent = `${m.spec.name} (${m.spec.content_type}, ${readiness})`;
      selectEl.appendChild(opt);
    });
    selectEl.value = Array.from(selectEl.options).some((o) => o.value === current) ? current : 'auto';
  }

  function updateSelectionUi() {
    const countPill = view.querySelector('#ScanSelectionCount');
    const queueBtn = view.querySelector('#QueueSelectedBtn');
    const n = selectedScanIds.size;
    if (countPill) countPill.textContent = `${n} selected`;
    if (queueBtn) queueBtn.disabled = n === 0;

    const selectAll = view.querySelector('#ScanSelectAllCheckbox');
    if (selectAll) {
      const checks = Array.from(view.querySelectorAll('.aiu-row-check:not(:disabled)'));
      selectAll.checked = checks.length > 0 && checks.every((c) => c.checked);
    }
  }

  function resolutionPillClass(bucket) {
    if (bucket === 'sd' || bucket === '480p' || bucket === '576p') return 'aiu-pill-err';
    if (bucket === '720p') return 'aiu-pill-warn';
    if (bucket === '1080p') return 'aiu-pill-info';
    if (bucket === '1440p' || bucket === '2160p' || bucket === '4320p') return 'aiu-pill-ok';
    return 'aiu-pill-muted';
  }

  function distributionBarTier(bucket) {
    if (bucket === 'sd' || bucket === '480p' || bucket === '576p') return 'tier-low';
    if (bucket === '720p') return 'tier-hd';
    if (bucket === '1080p') return 'tier-fhd';
    return 'tier-uhd';
  }

  function renderScanBreakdown(data) {
    const container = view.querySelector('#ScanResolutionBreakdown');
    const summaryText = view.querySelector('#ScanSummaryText');
    const pillsEl = view.querySelector('#ScanSummaryPills');
    const tabCount = view.querySelector('#TabCountScanner');

    if (tabCount) tabCount.textContent = String(data.EligibleCount ?? 0);
    if (summaryText) {
      summaryText.textContent = `${data.TotalScanned || 0} videos · ${data.EligibleCount || 0} below ${data.TargetHeight || 1080}p`;
    }

    if (pillsEl) {
      pillsEl.innerHTML = `
        <span class="aiu-pill aiu-pill-info">Total: ${escapeHtml(data.TotalScanned || 0)}</span>
        <span class="aiu-pill aiu-pill-warn">Eligible: ${escapeHtml(data.EligibleCount || 0)}</span>
        <span class="aiu-pill aiu-pill-ok">AI Upscaled: ${escapeHtml(data.AlreadyUpscaledCount || 0)}</span>
        <span class="aiu-pill aiu-pill-muted">In Queue: ${escapeHtml(data.QueuedOrActiveCount || 0)}</span>`;
    }

    if (!container) return;
    const buckets = data.ResolutionBreakdown || [];
    if (buckets.length === 0) {
      container.innerHTML = '<div class="aiu-empty">No video items found in Jellyfin libraries.</div>';
      return;
    }

    container.innerHTML = '';
    buckets.forEach((b) => {
      const row = document.createElement('div');
      row.className = 'aiu-dist-row';
      row.title = b.MaxHeight > 0 ? `Click to filter to ${b.MaxHeight}p & below` : '';
      const pct = Math.max(2, Math.min(100, Number(b.Percentage || 0)));
      row.innerHTML = `
        <div class="aiu-dist-label">${escapeHtml(b.Label)}</div>
        <div class="aiu-dist-track"><div class="aiu-dist-bar ${distributionBarTier(b.Key)}" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="aiu-dist-count">${escapeHtml(b.Count)} (${escapeHtml(b.Percentage)}%)</div>`;
      if (b.MaxHeight > 0 && b.MaxHeight <= 1440) {
        row.addEventListener('click', () => {
          const maxResSelect = view.querySelector('#ScanFilterMaxRes');
          if (maxResSelect) {
            maxResSelect.value = String(b.MaxHeight);
            runMediaScan(0);
          }
        });
      }
      container.appendChild(row);
    });
  }

  function renderScanTable(data) {
    const tbody = view.querySelector('#ScannerTableBody');
    const showingText = view.querySelector('#ScanShowingText');
    const pageInfo = view.querySelector('#ScanPaginationInfo');
    const prevBtn = view.querySelector('#ScanPrevPageBtn');
    const nextBtn = view.querySelector('#ScanNextPageBtn');
    const libSelect = view.querySelector('#ScanFilterLibrary');

    if (libSelect && data.Libraries) {
      const currentLib = libSelect.value || 'all';
      libSelect.innerHTML = '<option value="all">All Libraries</option>';
      data.Libraries.forEach((lib) => {
        const opt = document.createElement('option');
        opt.value = lib;
        opt.textContent = lib;
        libSelect.appendChild(opt);
      });
      libSelect.value = Array.from(libSelect.options).some((o) => o.value === currentLib) ? currentLib : 'all';
    }

    const items = data.Items || [];
    const totalFiltered = data.TotalFiltered || 0;
    const startNum = totalFiltered === 0 ? 0 : (data.Offset || 0) + 1;
    const endNum = (data.Offset || 0) + items.length;

    if (showingText) showingText.textContent = `${totalFiltered} matching items`;
    if (pageInfo) pageInfo.textContent = totalFiltered > 0 ? `Showing ${startNum}–${endNum} of ${totalFiltered}` : 'No matching items';
    if (prevBtn) prevBtn.disabled = (data.Offset || 0) <= 0;
    if (nextBtn) nextBtn.disabled = endNum >= totalFiltered;

    tbody.innerHTML = '';
    if (items.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="aiu-empty">No media matches your current filters.</td></tr>';
      updateSelectionUi();
      return;
    }

    const targetHeight = parseInt(view.querySelector('#ScanTargetHeight')?.value, 10) || data.TargetHeight || 1080;

    items.forEach((item) => {
      const isQueued = item.ActiveJobState && !['Completed', 'Failed', 'Cancelled'].includes(item.ActiveJobState);
      const canQueue = !isQueued && !item.IsAiOutput && item.EffectiveHeight > 0 && item.EffectiveHeight < targetHeight;
      const tr = document.createElement('tr');

      const resText = item.Width > 0 && item.Height > 0 ? `${item.Width}×${item.Height}` : 'Unknown';
      const streamDetails = [
        resText,
        item.Codec ? item.Codec.toUpperCase() : '',
        item.BitrateKbps > 0 ? `${(item.BitrateKbps / 1000).toFixed(1)} Mbps` : '',
        item.VideoRange && item.VideoRange !== 'SDR' ? item.VideoRange : '',
      ].filter(Boolean).join(' · ');

      const contentPill = item.ContentClass === 'Animation'
        ? '<span class="aiu-pill aiu-pill-info">Animation</span>'
        : (item.ContentClass === 'LiveAction'
          ? '<span class="aiu-pill aiu-pill-muted">Live Action</span>'
          : '<span class="aiu-pill aiu-pill-warn">Uncertain</span>');

      let statusHtml;
      if (isQueued) {
        const pctStr = item.ActiveJobProgress ? ` (${item.ActiveJobProgress}%)` : '';
        statusHtml = `<span class="aiu-pill aiu-pill-info">${escapeHtml(item.ActiveJobState)}${escapeHtml(pctStr)}</span>`;
      } else if (item.IsAiOutput) {
        statusHtml = '<span class="aiu-pill aiu-pill-ok">AI Output</span>';
      } else if (item.HasUpscaledVersion) {
        statusHtml = '<span class="aiu-pill aiu-pill-ok">AI Upscaled</span>';
      } else if (item.EffectiveHeight > 0 && item.EffectiveHeight < targetHeight) {
        statusHtml = `<span class="aiu-pill aiu-pill-warn">Below ${escapeHtml(targetHeight)}p</span>`;
      } else {
        statusHtml = `<span class="aiu-pill aiu-pill-muted">At Target</span>`;
      }

      const metaSub = [
        item.LibraryName,
        item.ItemType,
        item.DurationMinutes > 0 ? `${item.DurationMinutes} min` : '',
      ].filter(Boolean).join(' · ');

      tr.innerHTML = `
        <td class="aiu-checkbox-cell">
          <input type="checkbox" class="aiu-scan-check aiu-row-check" data-item-id="${escapeHtml(item.ItemId)}" ${canQueue ? '' : 'disabled'} ${selectedScanIds.has(item.ItemId) && canQueue ? 'checked' : ''} />
        </td>
        <td title="${escapeHtml(item.Path)}">
          <strong>${escapeHtml(item.DisplayTitle || item.Name)}</strong>
          <div class="fieldDescription">${escapeHtml(metaSub)}</div>
        </td>
        <td>
          <span class="aiu-pill ${resolutionPillClass(item.ResolutionBucket)}">${escapeHtml(item.ResolutionLabel)}</span>
          <div class="fieldDescription">${escapeHtml(streamDetails)}</div>
        </td>
        <td>
          ${contentPill}
          <div class="fieldDescription">${escapeHtml(item.RecommendedModelName || item.RecommendedModelId)}</div>
        </td>
        <td>${statusHtml}</td>
        <td class="aiu-actions"></td>`;

      const check = tr.querySelector('.aiu-row-check');
      if (check) {
        check.addEventListener('change', () => {
          if (check.checked) selectedScanIds.add(item.ItemId);
          else selectedScanIds.delete(item.ItemId);
          updateSelectionUi();
        });
      }

      const actionCell = tr.querySelector('.aiu-actions');
      const prevBtn = document.createElement('button');
      prevBtn.type = 'button';
      prevBtn.className = 'raised emby-button aiu-btn-sm';
      prevBtn.textContent = 'Preview';
      prevBtn.addEventListener('click', () => openScannerPreviewModal(item));
      actionCell.appendChild(prevBtn);

      if (isQueued) {
        const viewBtn = document.createElement('button');
        viewBtn.type = 'button';
        viewBtn.className = 'raised emby-button aiu-btn-sm';
        viewBtn.textContent = 'View Queue';
        viewBtn.addEventListener('click', () => activateTab('queue'));
        actionCell.appendChild(viewBtn);
      } else if (canQueue) {
        const qBtn = document.createElement('button');
        qBtn.type = 'button';
        qBtn.className = 'raised emby-button aiu-btn-sm button-submit';
        qBtn.textContent = item.HasUpscaledVersion ? '+ Re-Queue' : '+ Queue';
        qBtn.addEventListener('click', () => enqueueScannerItems([item.ItemId]));
        actionCell.appendChild(qBtn);
      }

      tbody.appendChild(tr);
    });

    updateSelectionUi();
  }

  function runMediaScan(newOffset = 0) {
    scannerOffset = Math.max(0, newOffset);
    scannerLoadedOnce = true;

    const params = new URLSearchParams();
    const lib = view.querySelector('#ScanFilterLibrary')?.value;
    const type = view.querySelector('#ScanFilterType')?.value;
    const maxRes = view.querySelector('#ScanFilterMaxRes')?.value;
    const content = view.querySelector('#ScanFilterContent')?.value;
    const status = view.querySelector('#ScanFilterStatus')?.value;
    const sortBy = view.querySelector('#ScanSortBy')?.value || 'resolution_asc';
    const search = view.querySelector('#ScanSearchInput')?.value?.trim();
    const targetHeight = view.querySelector('#ScanTargetHeight')?.value || '1080';
    const includeAi = view.querySelector('#ScanIncludeAiOutputs')?.checked ? 'true' : 'false';

    if (lib && lib !== 'all') params.set('library', lib);
    if (type && type !== 'all') params.set('itemType', type);
    if (maxRes) params.set('maxResolution', maxRes);
    if (content && content !== 'all') params.set('contentClass', content);
    if (status && status !== 'all') params.set('status', status);
    if (search) params.set('search', search);
    params.set('sortBy', sortBy);
    params.set('targetHeight', targetHeight);
    params.set('includeAiOutputs', includeAi);
    params.set('offset', String(scannerOffset));
    params.set('limit', String(scannerLimit));

    const tbody = view.querySelector('#ScannerTableBody');
    if (tbody) {
      tbody.innerHTML = '<tr><td colspan="6" class="aiu-empty">Scanning Jellyfin libraries...</td></tr>';
    }

    ApiClient.getJSON(ApiClient.getUrl(`AIUpscale/Scanner?${params.toString()}`))
      .then((data) => {
        lastScanResult = data;
        renderScanBreakdown(data);
        renderScanTable(data);
      })
      .catch((err) => {
        if (tbody) {
          tbody.innerHTML = `<tr><td colspan="6" class="aiu-empty">Failed to scan library: ${escapeHtml(err)}</td></tr>`;
        }
      });
  }

  function enqueueScannerItems(itemIds) {
    if (!itemIds || itemIds.length === 0) return;

    const targetHeight = parseInt(view.querySelector('#ScanTargetHeight')?.value, 10) || 1080;
    const modelId = view.querySelector('#ScanModelId')?.value || 'auto';
    const codec = view.querySelector('#ScanCodec')?.value || null;
    const preferredWorkerUrl = view.querySelector('#ScanTargetWorker')?.value || null;
    const feedback = view.querySelector('#ScanEnqueueFeedback');
    const feedbackText = view.querySelector('#ScanEnqueueFeedbackText');

    Dashboard.showLoadingMsg();
    apiPostJson('AIUpscale/Scanner/Enqueue', {
      ItemIds: itemIds,
      TargetHeight: targetHeight,
      ModelId: modelId,
      Codec: codec || undefined,
      PreferredWorkerUrl: preferredWorkerUrl || undefined,
    })
      .then((res) => {
        Dashboard.hideLoadingMsg();
        const queuedCount = (res.Queued || []).length;
        const skippedCount = (res.Skipped || []).length;
        itemIds.forEach((id) => selectedScanIds.delete(id));
        updateSelectionUi();

        if (feedback && feedbackText) {
          feedback.style.display = 'flex';
          feedback.classList.remove('aiu-status-ok', 'aiu-status-checking', 'aiu-status-err');
          feedback.classList.add(queuedCount > 0 ? 'aiu-status-ok' : 'aiu-status-checking');
          const skippedMsg = skippedCount > 0 ? ` (${skippedCount} skipped)` : '';
          feedbackText.textContent = queuedCount > 0
            ? `Queued ${queuedCount} item${queuedCount === 1 ? '' : 's'} for ${targetHeight}p pre-upscaling${skippedMsg}.`
            : `No new items queued${skippedMsg}.`;
        }

        refreshJobs();
        runMediaScan(scannerOffset);
      })
      .catch((err) => {
        Dashboard.hideLoadingMsg();
        if (feedback && feedbackText) {
          feedback.style.display = 'flex';
          feedback.classList.remove('aiu-status-ok', 'aiu-status-checking');
          feedback.classList.add('aiu-status-err');
          feedbackText.textContent = `Failed to enqueue items: ${err}`;
        }
      });
  }

  function updateScannerPreviewWipe(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct)));
    const upImg = view.querySelector('#ScannerPreviewUp');
    const divider = view.querySelector('#ScannerPreviewDivider');
    if (upImg) upImg.style.clipPath = `inset(0 0 0 ${clamped}%)`;
    if (divider) divider.style.left = `${clamped}%`;
  }

  function runScannerPreview() {
    if (!activePreviewItem) return;
    const metaEl = view.querySelector('#ScannerPreviewMeta');
    const wrapEl = view.querySelector('#ScannerPreviewStageWrap');
    const runBtn = view.querySelector('#ScannerPreviewRunBtn');
    const ts = Math.max(0, parseFloat(view.querySelector('#ScannerPreviewTs')?.value) || 30);
    const targetHeight = parseInt(view.querySelector('#ScanTargetHeight')?.value, 10) || 1080;
    const modelId = view.querySelector('#ScanModelId')?.value || 'auto';

    if (runBtn) runBtn.disabled = true;
    if (metaEl) metaEl.textContent = 'Rendering single-frame preview on worker…';

    apiPostJson('AIUpscale/Preview', {
      ItemId: activePreviewItem.ItemId,
      ModelId: modelId,
      TimestampSeconds: ts,
      TargetHeight: targetHeight,
      Format: 'png',
    })
      .then((res) => {
        const mime = res.mime_type || 'image/png';
        view.querySelector('#ScannerPreviewOrig').src = `data:${mime};base64,${res.original_base64}`;
        view.querySelector('#ScannerPreviewUp').src = `data:${mime};base64,${res.upscaled_base64}`;
        if (wrapEl) wrapEl.style.display = 'block';
        const slider = view.querySelector('#ScannerPreviewSlider');
        if (slider) slider.value = '50';
        updateScannerPreviewWipe(50);
        if (metaEl) {
          metaEl.textContent = `${res.model_id} · ${res.source_width}×${res.source_height} → ${res.output_width}×${res.output_height} (${res.inference_ms} ms)`;
        }
      })
      .catch((err) => {
        if (metaEl) metaEl.textContent = `Preview failed: ${err?.message || err}`;
      })
      .finally(() => {
        if (runBtn) runBtn.disabled = false;
      });
  }

  function openScannerPreviewModal(item) {
    activePreviewItem = item;
    const modal = view.querySelector('#ScannerPreviewModal');
    const title = view.querySelector('#ScannerPreviewTitle');
    const wrap = view.querySelector('#ScannerPreviewStageWrap');
    if (title) title.textContent = `Before / After Preview — ${item.DisplayTitle || item.Name}`;
    if (wrap) wrap.style.display = 'none';
    if (modal) modal.style.display = 'flex';
    runScannerPreview();
  }

  setupTabs();
  view.addEventListener('viewshow', loadConfig);
  view.addEventListener('viewhide', stopQueueAutoRefresh);
  view.querySelector('#QueueWorkerFilterClearBtn')?.addEventListener('click', () => {
    queueFilterWorkerUrl = '';
    renderQueueJobsTable(lastJobsList);
  });
  view.querySelector('#TestWorkerBtn').addEventListener('click', () => refreshAll(true));
  view.querySelector('#RefreshAllBtn').addEventListener('click', () => refreshAll(true));
  view.querySelector('#RefreshWorkersBtn')?.addEventListener('click', () => refreshWorkerPool(true));
  view.querySelector('#AddWorkerNodeBtn')?.addEventListener('click', () => openWorkerNodeModal(-1));
  view.querySelector('#WorkerNodeCancelBtn')?.addEventListener('click', closeWorkerNodeModal);
  view.querySelector('#WorkerEditDiscardBtn')?.addEventListener('click', closeWorkerNodeModal);
  view.querySelector('#WorkerEditAddMappingBtn')?.addEventListener('click', () => appendMappingRow('', ''));
  view.querySelector('#WorkerEditRoleMode')?.addEventListener('change', (e) => applyModalRolePreset(e.target.value));
  view.querySelector('#WorkerEditAllowRealtime')?.addEventListener('change', syncModalRoleFromCheckboxes);
  view.querySelector('#WorkerEditAllowBatch')?.addEventListener('change', syncModalRoleFromCheckboxes);
  view.querySelector('#QueueDistributionMode')?.addEventListener('change', (e) => {
    const qSel = view.querySelector('#QueueSplitModeSelect');
    if (qSel) qSel.value = e.target.value;
  });
  view.querySelector('#QueueSplitModeSelect')?.addEventListener('change', (e) => {
    const cSel = view.querySelector('#QueueDistributionMode');
    if (cSel) cSel.value = e.target.value;
  });
  view.querySelector('#SplitQueueNowBtn')?.addEventListener('click', () => {
    const mode = view.querySelector('#QueueSplitModeSelect')?.value || 'split_balanced';
    const fb = view.querySelector('#QueueSplitFeedback');
    const fbText = view.querySelector('#QueueSplitFeedbackText');
    ApiClient.getPluginConfiguration(AIUpscaleConfig.pluginUniqueId)
      .then((config) => {
        config.QueueDistributionMode = mode;
        return ApiClient.updatePluginConfiguration(AIUpscaleConfig.pluginUniqueId, config);
      })
      .then(() => apiFetch(`AIUpscale/Jobs/Distribute?mode=${encodeURIComponent(mode)}`, 'POST'))
      .then((res) => {
        if (fb && fbText) {
          const pairs = Object.entries(res.AssignmentsByWorker || {})
            .map(([name, count]) => `${name}: ${count}`)
            .join(', ');
          const blocked = (res.RealtimeOnlyBlockedWorkers || []).length > 0
            ? ` · Reserved Real-Time Only: ${res.RealtimeOnlyBlockedWorkers.join(', ')}`
            : '';
          fb.style.display = 'flex';
          fb.classList.remove('aiu-status-err', 'aiu-status-info');
          fb.classList.add(res.DistributedCount > 0 ? 'aiu-status-ok' : 'aiu-status-info');
          fbText.textContent = res.DistributedCount > 0
            ? `Split ${res.DistributedCount} queued job(s) across batch workers (${pairs})${blocked}.`
            : `No queued jobs to split${blocked}.`;
        }
        refreshJobs();
      })
      .catch((err) => {
        const detail = err?.responseJSON?.error || err?.message || String(err);
        Dashboard.alert(`Failed to split queue: ${detail}`);
      });
  });
  view.querySelector('#ClearQueuePinsBtn')?.addEventListener('click', () => {
    const fb = view.querySelector('#QueueSplitFeedback');
    const fbText = view.querySelector('#QueueSplitFeedbackText');
    apiFetch('AIUpscale/Jobs/Distribute?mode=auto', 'POST')
      .then((res) => {
        if (fb && fbText) {
          fb.style.display = 'flex';
          fb.classList.remove('aiu-status-err', 'aiu-status-ok');
          fb.classList.add('aiu-status-info');
          fbText.textContent = `Cleared manual/split worker pins on ${res.DistributedCount || 0} queued job(s) (back to automatic dispatch).`;
        }
        refreshJobs();
      })
      .catch((err) => {
        const detail = err?.responseJSON?.error || err?.message || String(err);
        Dashboard.alert(`Failed to reset queue assignments: ${detail}`);
      });
  });
  view.querySelector('#WorkerEditTestBtn')?.addEventListener('click', () => {
    const candidate = collectModalWorkerEntry();
    if (!candidate.Url) {
      setModalTestResult('err', 'Enter a valid http:// or https:// worker URL first.');
      return;
    }
    setModalTestResult('checking', `Probing ${candidate.Url}...`);
    testWorkerNodeConfig(candidate)
      .then((res) => {
        if (res.Online && res.AuthValid !== false) {
          const gpus = (res.GpuNames && res.GpuNames.length)
            ? ` · GPUs: ${res.GpuNames.join(', ')}`
            : ` · ${res.GpuCount || 0} GPU(s)`;
          const trt = res.TensorRtVersion ? ` · TRT ${res.TensorRtVersion}` : '';
          setModalTestResult('ok', `Online (${res.LatencyMs} ms · ${res.RuntimeTier || 'worker'} v${res.Version || '?'}${trt}${gpus})`);
        } else if (res.Online && res.AuthValid === false) {
          setModalTestResult('err', `Reachable, but ${res.Error || 'API key rejected'}. Check AIUPSCALE_API_KEY on this host.`);
        } else {
          setModalTestResult('err', `Unreachable: ${res.Error || 'Connection failed'}`);
        }
      })
      .catch((err) => {
        const msg = err?.responseJSON?.error || err?.message || String(err);
        setModalTestResult('err', `Test failed: ${msg}`);
      });
  });
  view.querySelector('#WorkerEditSaveBtn')?.addEventListener('click', () => {
    const entry = collectModalWorkerEntry();
    if (!entry.Url || !/^https?:\/\//i.test(entry.Url)) {
      setModalTestResult('err', 'Worker URL must start with http:// or https://');
      return;
    }
    if (editingWorkerIndex >= 0 && editingWorkerIndex < configuredWorkers.length) {
      configuredWorkers[editingWorkerIndex] = entry;
    } else {
      configuredWorkers.push(entry);
    }
    closeWorkerNodeModal();
    persistConfiguredWorkers();
  });
  view.querySelector('#ModelsWorkerSelect')?.addEventListener('change', (e) => {
    selectedModelsWorkerUrl = e.target.value || '';
    refreshModels();
  });
  view.querySelector('#RefreshGpusBtn').addEventListener('click', refreshGpus);
  view.querySelector('#RefreshModelsBtn').addEventListener('click', refreshModels);
  view.querySelector('#RefreshJobsBtn').addEventListener('click', refreshJobs);
  view.querySelector('#ResumeAllJobsBtn')?.addEventListener('click', () => {
    const resumeAllBtn = view.querySelector('#ResumeAllJobsBtn');
    if (resumeAllBtn) resumeAllBtn.disabled = true;
    apiFetch('AIUpscale/Jobs/ResumeAll?applyCurrentOptions=true', 'POST')
      .then(() => refreshJobs())
      .catch((err) => {
        showActionError('Resume all jobs', err);
        refreshJobs();
      });
  });
  view.querySelector('#StopAllJobsBtn')?.addEventListener('click', () => {
    const stopAllBtn = view.querySelector('#StopAllJobsBtn');
    if (stopAllBtn) stopAllBtn.disabled = true;
    apiFetch('AIUpscale/Jobs/StopAll', 'POST')
      .then(() => refreshJobs())
      .catch((err) => {
        showActionError('Stop all jobs', err);
        refreshJobs();
      });
  });
  view.querySelector('#ClearQueueBtn')?.addEventListener('click', () => {
    const clearBtn = view.querySelector('#ClearQueueBtn');
    if (clearBtn) clearBtn.disabled = true;
    apiFetch('AIUpscale/Jobs/Clear', 'DELETE')
      .then(() => refreshJobs())
      .catch((err) => {
        showActionError('Clear queue', err);
        refreshJobs();
      });
  });
  view.querySelector('#OutputMode').addEventListener('change', updateOutputFolderState);
  ['#MaxRealtimeSessions', '#MaxConcurrentJobs', '#PreferredModelScale', '#DefaultTargetHeight', '#DefaultCq'].forEach((sel) => {
    const el = view.querySelector(sel);
    if (el) el.addEventListener('input', syncUpscaleSliders);
  });
  view.querySelector('#ScannerPreviewCloseBtn')?.addEventListener('click', () => {
    const modal = view.querySelector('#ScannerPreviewModal');
    if (modal) modal.style.display = 'none';
  });
  view.querySelector('#ScannerPreviewRunBtn')?.addEventListener('click', runScannerPreview);
  view.querySelector('#ScannerPreviewSlider')?.addEventListener('input', (e) => updateScannerPreviewWipe(e.target.value));

  // Media Scanner event bindings
  view.querySelector('#RunScanBtn').addEventListener('click', () => runMediaScan(0));
  view.querySelector('#ResetScanFiltersBtn').addEventListener('click', () => {
    view.querySelector('#ScanFilterLibrary').value = 'all';
    view.querySelector('#ScanFilterType').value = 'all';
    view.querySelector('#ScanFilterMaxRes').value = '';
    view.querySelector('#ScanFilterContent').value = 'all';
    view.querySelector('#ScanFilterStatus').value = 'all';
    view.querySelector('#ScanSortBy').value = 'resolution_asc';
    view.querySelector('#ScanSearchInput').value = '';
    view.querySelector('#ScanIncludeAiOutputs').checked = false;
    runMediaScan(0);
  });

  ['#ScanFilterLibrary', '#ScanFilterType', '#ScanFilterMaxRes', '#ScanFilterContent', '#ScanFilterStatus', '#ScanSortBy', '#ScanTargetHeight', '#ScanIncludeAiOutputs'].forEach((sel) => {
    const el = view.querySelector(sel);
    if (el) el.addEventListener('change', () => runMediaScan(0));
  });

  const scanSearch = view.querySelector('#ScanSearchInput');
  if (scanSearch) {
    scanSearch.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        runMediaScan(0);
      }
    });
    scanSearch.addEventListener('input', () => {
      if (searchDebounceTimer) clearTimeout(searchDebounceTimer);
      searchDebounceTimer = setTimeout(() => runMediaScan(0), 300);
    });
  }

  view.querySelector('#ScanSelectAllCheckbox').addEventListener('change', (e) => {
    const checked = e.target.checked;
    view.querySelectorAll('.aiu-row-check:not(:disabled)').forEach((cb) => {
      cb.checked = checked;
      if (checked) selectedScanIds.add(cb.dataset.itemId);
      else selectedScanIds.delete(cb.dataset.itemId);
    });
    updateSelectionUi();
  });

  view.querySelector('#ScanSelectEligibleBtn').addEventListener('click', () => {
    view.querySelectorAll('.aiu-row-check:not(:disabled)').forEach((cb) => {
      cb.checked = true;
      selectedScanIds.add(cb.dataset.itemId);
    });
    updateSelectionUi();
  });

  view.querySelector('#ScanClearSelectionBtn').addEventListener('click', () => {
    selectedScanIds.clear();
    view.querySelectorAll('.aiu-row-check').forEach((cb) => { cb.checked = false; });
    updateSelectionUi();
  });

  view.querySelector('#QueueSelectedBtn').addEventListener('click', () => {
    enqueueScannerItems(Array.from(selectedScanIds));
  });

  view.querySelector('#ScanOpenQueueBtn').addEventListener('click', () => activateTab('queue'));

  view.querySelector('#ScanPrevPageBtn').addEventListener('click', () => {
    runMediaScan(Math.max(0, scannerOffset - scannerLimit));
  });

  view.querySelector('#ScanNextPageBtn').addEventListener('click', () => {
    if (lastScanResult && scannerOffset + scannerLimit < (lastScanResult.TotalFiltered || 0)) {
      runMediaScan(scannerOffset + scannerLimit);
    }
  });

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
      const animFrameModeEl = view.querySelector('#AnimationRealtimeFrameMode');
      if (animFrameModeEl) {
        config.AnimationRealtimeFrameMode = animFrameModeEl.value || 'auto';
      }
      config.DefaultTargetHeight = parseInt(view.querySelector('#DefaultTargetHeight').value, 10) || 1080;
      config.DefaultCodec = view.querySelector('#DefaultCodec').value;
      config.DefaultCq = parseInt(view.querySelector('#DefaultCq').value, 10) || 20;
      config.DeinterlaceMode = view.querySelector('#DeinterlaceMode').value || 'auto';
      config.OutputBitDepth = view.querySelector('#OutputBitDepth').value || 'auto';
      config.Precision = view.querySelector('#Precision').value;
      const rtGpu = parseInt(view.querySelector('#RealtimeGpuIndex').value, 10);
      config.RealtimeGpuIndex = Number.isNaN(rtGpu) ? -1 : rtGpu;
      const gpuIndicesInput = view.querySelector('#GpuIndices');
      if (gpuIndicesInput) {
        config.GpuIndices = parseGpuIndicesText(gpuIndicesInput.value);
      }
      config.AllowCpuEncodeFallback = view.querySelector('#AllowCpuEncodeFallback').checked;
      config.AnimationModelId = view.querySelector('#AnimationModelId').value || 'auto';
      config.LiveActionModelId = view.querySelector('#LiveActionModelId').value || 'auto';
      config.OutputMode = view.querySelector('#OutputMode').value;
      config.OutputFolder = view.querySelector('#OutputFolder').value.trim();
      config.TrashFolderName = view.querySelector('#TrashFolderName').value.trim() || '.aiupscale-trash';
      const trashDays = parseInt(view.querySelector('#TrashRetentionDays').value, 10);
      config.TrashRetentionDays = Number.isNaN(trashDays) ? 7 : Math.max(0, trashDays);
      config.NamingTemplate = view.querySelector('#NamingTemplate').value.trim() || '{name} - AI {height}p';
      config.ChunkSeconds = parseInt(view.querySelector('#ChunkSeconds').value, 10) || 45;
      config.CacheRetentionDays = parseInt(view.querySelector('#CacheRetentionDays').value, 10) || 7;
      config.MaxConcurrentJobs = parseInt(view.querySelector('#MaxConcurrentJobs').value, 10) || 1;
      const scaleSlider = view.querySelector('#PreferredModelScale');
      if (scaleSlider) {
        config.PreferredModelScale = scaleSliderIndexToValue(scaleSlider.value);
      }
      config.PreUpscaleAdminsOnly = view.querySelector('#PreUpscaleAdminsOnly').checked;

      config.BatchScheduleWindow = {
        Enabled: view.querySelector('#BatchScheduleEnabled').checked,
        StartHour: Math.max(0, Math.min(23, parseInt(view.querySelector('#BatchScheduleStartHour').value, 10) || 0)),
        EndHour: Math.max(0, Math.min(23, parseInt(view.querySelector('#BatchScheduleEndHour').value, 10) || 0)),
      };

      try {
        const rawRules = view.querySelector('#LibraryWatchRulesJson')?.value?.trim() || '[]';
        const parsedRules = JSON.parse(rawRules);
        if (!Array.isArray(parsedRules)) {
          throw new Error('LibraryWatchRules must be a JSON array.');
        }
        config.LibraryWatchRules = parsedRules;
      } catch (err) {
        Dashboard.hideLoadingMsg();
        Dashboard.alert(`Invalid Library Watch Rules JSON: ${err.message}`);
        return;
      }

      try {
        const rawWorkers = view.querySelector('#WorkersJson')?.value?.trim() || '[]';
        const parsedWorkers = JSON.parse(rawWorkers);
        if (!Array.isArray(parsedWorkers)) {
          throw new Error('Workers must be a JSON array.');
        }
        configuredWorkers = parsedWorkers.map(normalizeWorkerEntry);
        config.Workers = configuredWorkers;
      } catch (err) {
        Dashboard.hideLoadingMsg();
        Dashboard.alert(`Invalid Worker Pool JSON: ${err.message}`);
        return;
      }

      config.QueueDistributionMode = view.querySelector('#QueueDistributionMode')?.value || 'split_balanced';

      savedAnimationModelId = config.AnimationModelId;
      savedLiveActionModelId = config.LiveActionModelId;

      ApiClient.updatePluginConfiguration(AIUpscaleConfig.pluginUniqueId, config).then((result) => {
        Dashboard.processPluginConfigurationUpdateResult(result);
        populateModelsWorkerSelect();
        populateQueueAndScannerWorkerControls();
        refreshAll(true);
      });
    });
  });
}
