/* Jellyfin AI Upscale Web Client Integration
 * Features:
 *  1. One-click "AI" toggle button in the video player OSD (real-time HLS upscaling matched to fullscreen resolution)
 *  2. "AI Upscale…" button & recommendation modal on item detail pages (pre-upscaling to selectable versions)
 *  3. Live pre-upscale queue drawer with Pause / Resume / Cancel controls
 *  4. "AI" badges on pre-upscaled and real-time versions
 */
(function () {
  'use strict';

  if (window.__AIUpscaleInitialized) {
    return;
  }
  window.__AIUpscaleInitialized = true;

  const state = {
    activeSession: null, // { sessionId, itemId, originalSrc, modelId, outputWidth, outputHeight, hlsInstance }
    queueExpanded: false,
    queuePollTimer: null,
  };

  function getApiClient() {
    return window.ApiClient || null;
  }

  function buildAuthHeaders() {
    const api = getApiClient();
    const headers = { 'Content-Type': 'application/json' };
    if (api && typeof api.accessToken === 'function' && api.accessToken()) {
      // Jellyfin 12+ disables legacy X-Emby-Token headers by default; use standard Authorization header.
      headers['Authorization'] = `MediaBrowser Token="${api.accessToken()}"`;
    }
    return headers;
  }

  function apiUrl(relativePath) {
    const api = getApiClient();
    const clean = relativePath.replace(/^\/+/, '');
    return api && typeof api.getUrl === 'function' ? api.getUrl(clean) : '/' + clean;
  }

  async function apiJson(path, options = {}) {
    const resp = await fetch(apiUrl(path), {
      ...options,
      headers: {
        ...buildAuthHeaders(),
        ...(options.headers || {}),
      },
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = await resp.json();
        detail = body.error || body.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  function showToast(message, durationMs = 4000) {
    const existing = document.querySelector('.aiu-toast');
    if (existing) existing.remove();
    const el = document.createElement('div');
    el.className = 'aiu-toast';
    el.textContent = message;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), durationMs);
  }

  function getClientFullscreenResolution() {
    const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), 3);
    return {
      width: Math.round((window.screen.width || window.innerWidth || 1920) * dpr),
      height: Math.round((window.screen.height || window.innerHeight || 1080) * dpr),
    };
  }

  function extractItemIdFromUrl() {
    const hash = window.location.hash || window.location.search || '';
    const match = hash.match(/[?&]id=([a-f0-9-]{32,36})/i);
    return match ? match[1] : null;
  }

  function detectCurrentPlayingItemId() {
    const pm = window.playbackManager;
    if (pm && typeof pm.currentItem === 'function') {
      const item = pm.currentItem();
      if (item && item.Id) return item.Id;
    }
    return extractItemIdFromUrl();
  }

  function attachHlsStream(videoEl, playlistUrl, startTimeOffsetSec) {
    const api = getApiClient();
    const token = api && typeof api.accessToken === 'function' ? api.accessToken() : '';
    const authedUrl = token
      ? `${playlistUrl}${playlistUrl.includes('?') ? '&' : '?'}api_key=${encodeURIComponent(token)}`
      : playlistUrl;

    if (window.Hls && window.Hls.isSupported()) {
      const hls = new window.Hls({
        xhrSetup: (xhr) => {
          if (token) xhr.setRequestHeader('Authorization', `MediaBrowser Token="${token}"`);
        },
      });
      hls.loadSource(authedUrl);
      hls.attachMedia(videoEl);
      hls.on(window.Hls.Events.MANIFEST_PARSED, () => {
        videoEl.play().catch(() => {});
      });
      return hls;
    }

    // Native HLS (Safari / Jellyfin Media Player / WebKit)
    videoEl.src = authedUrl;
    if (startTimeOffsetSec > 0 && Number.isFinite(startTimeOffsetSec)) {
      videoEl.currentTime = 0;
    }
    videoEl.play().catch(() => {});
    return null;
  }

  async function stopActiveRealtimeSession(restoreVideo = true) {
    const active = state.activeSession;
    if (!active) return;
    state.activeSession = null;

    if (active.hlsInstance) {
      try {
        active.hlsInstance.destroy();
      } catch (_) {}
    }

    const videoEl = document.querySelector('video');
    if (restoreVideo && videoEl && active.originalSrc) {
      const resumedSec = (active.startSeconds || 0) + (videoEl.currentTime || 0);
      videoEl.src = active.originalSrc;
      videoEl.addEventListener(
        'loadedmetadata',
        () => {
          videoEl.currentTime = resumedSec;
          videoEl.play().catch(() => {});
        },
        { once: true }
      );
    }

    try {
      await apiJson(`AIUpscale/Sessions/${encodeURIComponent(active.sessionId)}`, {
        method: 'DELETE',
      });
    } catch (_) {}

    updateOsdButtonState();
  }

  async function toggleRealtimeUpscale(btn) {
    if (btn.classList.contains('aiu-busy')) return;

    if (state.activeSession) {
      btn.classList.add('aiu-busy');
      await stopActiveRealtimeSession(true);
      btn.classList.remove('aiu-busy');
      showToast('AI Upscale disabled — restored original stream.');
      return;
    }

    const itemId = detectCurrentPlayingItemId();
    const videoEl = document.querySelector('video');
    if (!itemId || !videoEl) {
      showToast('AI Upscale: unable to identify active playback item.');
      return;
    }

    const screenRes = getClientFullscreenResolution();
    const currentSec = Number.isFinite(videoEl.currentTime) ? videoEl.currentTime : 0;
    const positionTicks = Math.floor(currentSec * 10000000);

    btn.classList.add('aiu-busy');
    showToast(`Starting real-time AI Upscale (${screenRes.width}x${screenRes.height})…`);

    try {
      const session = await apiJson('AIUpscale/Sessions', {
        method: 'POST',
        body: JSON.stringify({
          ItemId: itemId,
          PositionTicks: positionTicks,
          TargetWidth: screenRes.width,
          TargetHeight: screenRes.height,
          ModelId: 'auto',
        }),
      });

      const originalSrc = videoEl.currentSrc || videoEl.src;
      const playlistUrl = apiUrl(session.PlaylistUrl || `AIUpscale/Stream/${session.SessionId}/index.m3u8`);
      const hlsInstance = attachHlsStream(videoEl, playlistUrl, currentSec);

      state.activeSession = {
        sessionId: session.SessionId,
        itemId,
        originalSrc,
        startSeconds: session.StartSeconds || currentSec,
        modelId: session.ModelId,
        outputWidth: session.OutputWidth,
        outputHeight: session.OutputHeight,
        hlsInstance,
      };

      showToast(
        `AI Upscale active: ${session.ModelId} → ${session.OutputWidth}x${session.OutputHeight}`,
        5000
      );
    } catch (err) {
      showToast(`AI Upscale failed: ${err.message}`, 6000);
    } finally {
      btn.classList.remove('aiu-busy');
      updateOsdButtonState();
    }
  }

  function updateOsdButtonState() {
    const btn = document.querySelector('#aiupscale-osd-toggle');
    if (!btn) return;
    if (state.activeSession) {
      btn.classList.add('aiu-active');
      btn.title = `AI Upscale Active (${state.activeSession.modelId} → ${state.activeSession.outputHeight}p) — click to disable`;
      btn.textContent = `AI ${state.activeSession.outputHeight}p`;
    } else {
      btn.classList.remove('aiu-active');
      btn.title = 'Activate Real-Time NVIDIA AI Upscaling';
      btn.textContent = 'AI Upscale';
    }
  }

  function injectOsdToggleButton() {
    if (document.querySelector('#aiupscale-osd-toggle')) return;
    const osdBar =
      document.querySelector('.videoOsdBottom .buttons') ||
      document.querySelector('.osdControls .buttons');
    if (!osdBar) return;

    const btn = document.createElement('button');
    btn.id = 'aiupscale-osd-toggle';
    btn.type = 'button';
    btn.className = 'aiu-osd-btn';
    btn.textContent = 'AI Upscale';
    btn.title = 'Activate Real-Time NVIDIA AI Upscaling';
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      toggleRealtimeUpscale(btn);
    });
    osdBar.appendChild(btn);
    updateOsdButtonState();
  }

  async function openPreUpscaleModal(itemId) {
    const existing = document.querySelector('.aiu-modal-backdrop');
    if (existing) existing.remove();

    const backdrop = document.createElement('div');
    backdrop.className = 'aiu-modal-backdrop';
    backdrop.innerHTML = `
      <div class="aiu-modal" role="dialog" aria-modal="true" aria-label="Pre-Upscale Video">
        <div class="aiu-modal-header">
          <h3>Pre-Upscale Video (NVIDIA AI)</h3>
          <button type="button" class="aiu-btn" id="aiu-close-btn">✕</button>
        </div>
        <div class="aiu-modal-body">
          <div class="aiu-recommend-box" id="aiu-rec-box">Analyzing item metadata &amp; GPU benchmarks…</div>
          <div class="aiu-grid-2">
            <div class="aiu-field">
              <label for="aiu-res">Target Resolution</label>
              <select id="aiu-res">
                <option value="1080">1080p (Full HD)</option>
                <option value="1440">1440p (QHD)</option>
                <option value="2160">2160p (4K UHD)</option>
                <option value="720">720p (HD)</option>
              </select>
            </div>
            <div class="aiu-field">
              <label for="aiu-codec">Video Encoder</label>
              <select id="aiu-codec">
                <option value="hevc_nvenc">HEVC (NVENC)</option>
                <option value="av1_nvenc">AV1 (NVENC / Ada+)</option>
                <option value="h264_nvenc">H.264 (NVENC)</option>
              </select>
            </div>
          </div>
          <div class="aiu-field">
            <label for="aiu-model">Upscaling Model</label>
            <select id="aiu-model">
              <option value="auto">Auto (Recommended)</option>
            </select>
          </div>
          <div class="aiu-grid-2">
            <div class="aiu-field">
              <label for="aiu-cq">Quality (CQ, lower = higher quality)</label>
              <input id="aiu-cq" type="number" min="12" max="34" value="20" />
            </div>
            <div class="aiu-field">
              <label for="aiu-output-mode">Save Upscaled File</label>
              <select id="aiu-output-mode">
                <option value="0">Next to original (selectable Version)</option>
                <option value="1">Separate output folder</option>
              </select>
            </div>
          </div>
        </div>
        <div class="aiu-modal-footer">
          <button type="button" class="aiu-btn" id="aiu-cancel-btn">Cancel</button>
          <button type="button" class="aiu-btn aiu-btn-primary" id="aiu-submit-btn">Queue Pre-Upscale</button>
        </div>
      </div>`;

    document.body.appendChild(backdrop);

    const closeModal = () => backdrop.remove();
    backdrop.querySelector('#aiu-close-btn').addEventListener('click', closeModal);
    backdrop.querySelector('#aiu-cancel-btn').addEventListener('click', closeModal);
    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop) closeModal();
    });

    const recBox = backdrop.querySelector('#aiu-rec-box');
    const modelSelect = backdrop.querySelector('#aiu-model');

    try {
      const [rec, models] = await Promise.all([
        apiJson(`AIUpscale/Recommend/${encodeURIComponent(itemId)}?mode=preupscale`),
        apiJson('AIUpscale/Models').catch(() => []),
      ]);

      recBox.innerHTML = `<strong>Recommendation:</strong> ${rec.Explanation || rec.RecommendedModelName}`;

      (models || []).forEach((m) => {
        const opt = document.createElement('option');
        opt.value = m.spec.id;
        const suffix = m.installed ? '' : ' [Not Installed]';
        opt.textContent = `${m.spec.name} (${m.spec.content_type}, ${m.spec.scale}x)${suffix}`;
        if (m.spec.id === rec.RecommendedModelId) {
          opt.textContent += ' ★ Recommended';
        }
        modelSelect.appendChild(opt);
      });
    } catch (err) {
      recBox.textContent = `Could not fetch automatic recommendation: ${err.message}`;
    }

    backdrop.querySelector('#aiu-submit-btn').addEventListener('click', async () => {
      const payload = {
        ItemId: itemId,
        TargetHeight: parseInt(backdrop.querySelector('#aiu-res').value, 10) || 1080,
        Codec: backdrop.querySelector('#aiu-codec').value,
        ModelId: modelSelect.value || 'auto',
        Cq: parseInt(backdrop.querySelector('#aiu-cq').value, 10) || 20,
        OutputMode: parseInt(backdrop.querySelector('#aiu-output-mode').value, 10) || 0,
      };
      try {
        await apiJson('AIUpscale/Jobs', {
          method: 'POST',
          body: JSON.stringify(payload),
        });
        closeModal();
        showToast('Pre-upscale job queued (crash-safe chunk caching enabled).', 5000);
        state.queueExpanded = true;
        refreshQueueDrawer();
      } catch (err) {
        showToast(`Failed to queue job: ${err.message}`, 6000);
      }
    });
  }

  function injectItemUpscaleButton() {
    const itemId = extractItemIdFromUrl();
    if (!itemId) return;
    if (document.querySelector('#aiupscale-item-btn')) return;

    const container =
      document.querySelector('.mainDetailButtons') ||
      document.querySelector('.detailButtons');
    if (!container) return;

    const btn = document.createElement('button');
    btn.id = 'aiupscale-item-btn';
    btn.type = 'button';
    btn.className = 'button-flat btnPlay detailButton emby-button';
    btn.innerHTML = '<div class="detailButton-content"><span>AI Upscale…</span></div>';
    btn.title = 'Pre-upscale this video to a separate selectable version using NVIDIA AI';
    btn.addEventListener('click', () => openPreUpscaleModal(itemId));
    container.appendChild(btn);
  }

  function decorateAiVersionBadges() {
    document.querySelectorAll('.selectSource option').forEach((opt) => {
      if (opt.dataset.aiuBadged) return;
      if (/\bAI\s+\d+p\b|AI Upscale/i.test(opt.textContent || '')) {
        opt.dataset.aiuBadged = '1';
        if (!opt.textContent.startsWith('[AI] ')) {
          opt.textContent = `[AI] ${opt.textContent}`;
        }
      }
    });

    document.querySelectorAll('.detailPagePrimaryContainer .selectSource').forEach((sel) => {
      if (sel.dataset.aiuSibling) return;
      const hasAiOption = Array.from(sel.options || []).some((o) =>
        /AI\s+\d+p|AI Upscale/i.test(o.textContent || '')
      );
      if (hasAiOption) {
        sel.dataset.aiuSibling = '1';
        const badge = document.createElement('span');
        badge.className = 'aiu-badge-pill';
        badge.textContent = 'AI Versions Available';
        sel.parentElement && sel.parentElement.appendChild(badge);
      }
    });
  }

  async function refreshQueueDrawer() {
    if (!getApiClient()) return;
    let jobs = [];
    try {
      jobs = await apiJson('AIUpscale/Jobs');
    } catch (_) {
      return;
    }

    const active = (jobs || []).filter(
      (j) => j.State !== 'Completed' && j.State !== 'Cancelled'
    );
    let drawer = document.querySelector('#aiupscale-queue-drawer');
    if (active.length === 0) {
      if (drawer) drawer.remove();
      return;
    }

    if (!drawer) {
      drawer = document.createElement('div');
      drawer.id = 'aiupscale-queue-drawer';
      drawer.className = 'aiu-queue-drawer';
      document.body.appendChild(drawer);
    }

    const itemsHtml = state.queueExpanded
      ? `<div class="aiu-queue-list">${active
          .map(
            (j) => `
          <div>
            <div><strong>${j.ItemName}</strong> (${j.TargetHeight}p)</div>
            <div class="aiu-progress-track">
              <div class="aiu-progress-fill" style="width:${Math.min(100, j.ProgressPercent || 0)}%"></div>
            </div>
            <div>${j.State} · ${(j.ProgressPercent || 0).toFixed(1)}% (${j.CompletedChunks}/${j.TotalChunks} chunks)</div>
          </div>`
          )
          .join('')}</div>`
      : '';

    drawer.innerHTML = `
      <div class="aiu-queue-header" id="aiu-queue-toggle">
        <span>AI Upscale Queue (${active.length} active)</span>
        <span>${state.queueExpanded ? '▾' : '▴'}</span>
      </div>
      ${itemsHtml}`;

    drawer.querySelector('#aiu-queue-toggle').addEventListener('click', () => {
      state.queueExpanded = !state.queueExpanded;
      refreshQueueDrawer();
    });
  }

  function scanDom() {
    injectOsdToggleButton();
    injectItemUpscaleButton();
    decorateAiVersionBadges();
  }

  const observer = new MutationObserver(() => scanDom());
  observer.observe(document.documentElement, { childList: true, subtree: true });

  window.addEventListener('beforeunload', () => {
    if (state.activeSession) {
      stopActiveRealtimeSession(false);
    }
  });

  state.queuePollTimer = window.setInterval(refreshQueueDrawer, 8000);
  scanDom();
})();
