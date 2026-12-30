/* Jellyfin AI Upscale Web & Jellyfin Media Player (JMP) Client Integration
 * Features:
 *  1. Playback OSD "AI Upscale" button & Real-Time Options popover (resolution, model, codec, precision, enable/disable)
 *     working natively on both Jellyfin Media Player (mpv) and Jellyfin Web (bundled hls.js) via server session switching
 *  2. "AI Upscale…" button & recommendation modal on item detail pages (pre-upscaling to selectable versions)
 *  3. Live pre-upscale queue drawer
 *  4. "[AI]" badges on pre-upscaled and real-time versions
 */
(function () {
  'use strict';

  if (window.__AIUpscaleInitialized) {
    return;
  }
  window.__AIUpscaleInitialized = true;

  const QUEUE_HIDDEN_STORAGE_KEY = 'aiupscale.queueHidden';

  function loadQueueHiddenPreference() {
    try {
      return window.localStorage && window.localStorage.getItem(QUEUE_HIDDEN_STORAGE_KEY) === '1';
    } catch (_) {
      return false;
    }
  }

  function saveQueueHiddenPreference(hidden) {
    try {
      if (!window.localStorage) return;
      if (hidden) {
        window.localStorage.setItem(QUEUE_HIDDEN_STORAGE_KEY, '1');
      } else {
        window.localStorage.removeItem(QUEUE_HIDDEN_STORAGE_KEY);
      }
    } catch (_) {}
  }

  const state = {
    playbackState: null, // latest GET AIUpscale/Playback/Current payload
    inPlaceSession: null, // active synchronized video-only MSE overlay on Jellyfin Web
    mediaTiming: {
      itemId: null,
      transcodeStartSeconds: 0,
      lastAudioStreamIndex: null,
      lastSubtitleStreamIndex: null,
      lastUpdatedMs: 0,
    },
    bitmapSubSwitchTimer: null,
    overlayRecovering: false,
    popoverOpen: false,
    queueExpanded: false,
    queueHidden: loadQueueHiddenPreference(),
    activeJobs: [],
    wasInPlayback: false,
    queuePollTimer: null,
    playbackPollTimer: null,
    lastOptions: {
      res: 'auto',
      modelId: 'auto',
      codec: '',
      precision: 'auto',
      deinterlace: 'auto',
      dedupMode: 'auto',
    },
  };

  function getMediaSourceCtor() {
    return window.MediaSource || window.ManagedMediaSource || null;
  }

  function getOriginalVideoElement() {
    const videos = document.querySelectorAll('video');
    for (const v of videos) {
      if (v.classList && (v.classList.contains('aiu-overlay-video') || v.classList.contains('backdropVideo'))) {
        continue;
      }
      if (typeof v.closest === 'function' && v.closest('.backdropContainer')) {
        continue;
      }
      if (v.isConnected) {
        return v;
      }
    }
    return null;
  }

  function getBrowserSupportedVideoCodecs() {
    const MediaSourceCtor = getMediaSourceCtor();
    if (!MediaSourceCtor || typeof MediaSourceCtor.isTypeSupported !== 'function') {
      return [];
    }
    const supported = [];
    const probes = [
      { id: 'h264_nvenc', mimes: ['video/mp4; codecs="avc1.640028"', 'video/mp4; codecs="avc1.4d401f"', 'video/mp4; codecs="avc1.42e01e"'] },
      { id: 'hevc_nvenc', mimes: ['video/mp4; codecs="hvc1.1.6.L120.90"', 'video/mp4; codecs="hev1.1.6.L120.90"'] },
      { id: 'av1_nvenc', mimes: ['video/mp4; codecs="av01.0.08M.08"', 'video/mp4; codecs="av01.0.04M.08"'] },
    ];
    for (const p of probes) {
      if (p.mimes.some((m) => MediaSourceCtor.isTypeSupported(m))) {
        supported.push(p.id);
      }
    }
    return supported;
  }

  function normalizeGuid(raw) {
    return String(raw || '').replace(/-/g, '').toLowerCase();
  }

  function handleObservedMediaRequest(rawUrl, bodyText) {
    if (!rawUrl || typeof rawUrl !== 'string') return;
    let parsedUrl;
    try {
      parsedUrl = new URL(rawUrl, window.location.href);
    } catch (_) {
      return;
    }

    const path = parsedUrl.pathname || '';
    const params = parsedUrl.searchParams;

    // 1. Observe Jellyfin video stream / HLS playlist requests to capture exact StartTimeTicks
    const videoMatch = path.match(/\/videos\/([a-f0-9-]{32,36})\//i);
    if (videoMatch) {
      const itemId = videoMatch[1];
      if (state.inPlaceSession && state.inPlaceSession.isOverlay &&
          normalizeGuid(itemId) !== normalizeGuid(state.inPlaceSession.itemId)) {
        stopInPlaceSession(false);
      }
      const startTicksRaw = params.get('StartTimeTicks') || params.get('startTimeTicks');
      if (startTicksRaw !== null && Number.isFinite(Number(startTicksRaw))) {
        state.mediaTiming.itemId = itemId;
        state.mediaTiming.transcodeStartSeconds = Math.max(0, Number(startTicksRaw) / 10000000);
        state.mediaTiming.lastUpdatedMs = Date.now();
      } else if (/\/(master|main)\.m3u8$/i.test(path) || /\/stream(\.[a-z0-9]+)?$/i.test(path)) {
        state.mediaTiming.itemId = itemId;
        state.mediaTiming.transcodeStartSeconds = 0;
        state.mediaTiming.lastUpdatedMs = Date.now();
      }

      const audioIdxRaw = params.get('AudioStreamIndex') || params.get('audioStreamIndex');
      if (audioIdxRaw !== null && Number.isFinite(Number(audioIdxRaw))) {
        state.mediaTiming.lastAudioStreamIndex = Number(audioIdxRaw);
      }
      const subIdxRaw = params.get('SubtitleStreamIndex') || params.get('subtitleStreamIndex');
      if (subIdxRaw !== null && Number.isFinite(Number(subIdxRaw))) {
        const subIdx = Number(subIdxRaw);
        state.mediaTiming.lastSubtitleStreamIndex = subIdx >= 0 ? subIdx : null;
        handleObservedSubtitleChange(itemId, state.mediaTiming.lastSubtitleStreamIndex);
      }
      return;
    }

    // 2. Observe PlaybackInfo requests (fired when switching audio language or subtitles in OSD)
    const pbMatch = path.match(/\/items\/([a-f0-9-]{32,36})\/PlaybackInfo\/?$/i);
    if (pbMatch) {
      const itemId = pbMatch[1];
      let startTicks = params.get('StartTimeTicks') || params.get('startTimeTicks');
      let subIdxRaw = params.get('SubtitleStreamIndex') || params.get('subtitleStreamIndex');
      let audioIdxRaw = params.get('AudioStreamIndex') || params.get('audioStreamIndex');

      if (typeof bodyText === 'string' && bodyText.trim().startsWith('{')) {
        try {
          const parsedBody = JSON.parse(bodyText);
          if (startTicks === null && Number.isFinite(Number(parsedBody.StartTimeTicks))) {
            startTicks = String(parsedBody.StartTimeTicks);
          }
          if (subIdxRaw === null && parsedBody.SubtitleStreamIndex !== undefined && parsedBody.SubtitleStreamIndex !== null) {
            subIdxRaw = String(parsedBody.SubtitleStreamIndex);
          }
          if (audioIdxRaw === null && parsedBody.AudioStreamIndex !== undefined && parsedBody.AudioStreamIndex !== null) {
            audioIdxRaw = String(parsedBody.AudioStreamIndex);
          }
        } catch (_) {}
      }

      if (startTicks !== null && Number.isFinite(Number(startTicks))) {
        state.mediaTiming.itemId = itemId;
        state.mediaTiming.transcodeStartSeconds = Math.max(0, Number(startTicks) / 10000000);
        state.mediaTiming.lastUpdatedMs = Date.now();
      }
      if (audioIdxRaw !== null && Number.isFinite(Number(audioIdxRaw))) {
        state.mediaTiming.lastAudioStreamIndex = Number(audioIdxRaw);
      }
      if (subIdxRaw !== null && Number.isFinite(Number(subIdxRaw))) {
        const subIdx = Number(subIdxRaw);
        state.mediaTiming.lastSubtitleStreamIndex = subIdx >= 0 ? subIdx : null;
        handleObservedSubtitleChange(itemId, state.mediaTiming.lastSubtitleStreamIndex);
      }
      return;
    }

    // 3. Observe Jellyfin playback progress reports to calibrate transcode offset & subtitle switches
    if (/\/Sessions\/Playing(\/Progress)?\/?$/i.test(path) && typeof bodyText === 'string' && bodyText.trim().startsWith('{')) {
      try {
        const parsedBody = JSON.parse(bodyText);
        const origVideo = getOriginalVideoElement();
        if (
          origVideo &&
          Number.isFinite(Number(parsedBody.PositionTicks)) &&
          Number(parsedBody.PositionTicks) > 0 &&
          Number.isFinite(origVideo.currentTime)
        ) {
          const reportedSec = Number(parsedBody.PositionTicks) / 10000000;
          const src = origVideo.currentSrc || origVideo.src || '';
          const diff = reportedSec - origVideo.currentTime;
          if (src.startsWith('blob:') && diff > 4.0) {
            // Only calibrate when we don't already have a fresh StartTimeTicks capture
            if (Math.abs((state.mediaTiming.transcodeStartSeconds || 0) - diff) > 2.5) {
              state.mediaTiming.transcodeStartSeconds = Math.max(0, diff);
              state.mediaTiming.lastUpdatedMs = Date.now();
            }
          } else if (!src.startsWith('blob:')) {
            state.mediaTiming.transcodeStartSeconds = 0;
          }
        }
        if (parsedBody.SubtitleStreamIndex !== undefined) {
          const subIdx = Number(parsedBody.SubtitleStreamIndex);
          const normalizedSub = Number.isFinite(subIdx) && subIdx >= 0 ? subIdx : null;
          if (normalizedSub !== state.mediaTiming.lastSubtitleStreamIndex) {
            state.mediaTiming.lastSubtitleStreamIndex = normalizedSub;
            handleObservedSubtitleChange(parsedBody.ItemId || state.mediaTiming.itemId, normalizedSub);
          }
        }
      } catch (_) {}
    }
  }

  function installPlaybackNetworkObserver() {
    if (window.__AIUpscaleNetworkObserverInstalled) return;
    window.__AIUpscaleNetworkObserverInstalled = true;

    if (typeof window.fetch === 'function') {
      const origFetch = window.fetch;
      window.fetch = function (input, init) {
        try {
          const url = typeof input === 'string' ? input : (input && input.url);
          const bodyText = init && typeof init.body === 'string' ? init.body : null;
          handleObservedMediaRequest(url, bodyText);
        } catch (_) {}
        return origFetch.apply(this, arguments);
      };
    }

    if (window.XMLHttpRequest && window.XMLHttpRequest.prototype) {
      const proto = window.XMLHttpRequest.prototype;
      const origOpen = proto.open;
      const origSend = proto.send;
      proto.open = function (method, url) {
        try {
          this.__aiuObservedUrl = typeof url === 'string' ? url : String(url || '');
        } catch (_) {}
        return origOpen.apply(this, arguments);
      };
      proto.send = function (body) {
        try {
          if (this.__aiuObservedUrl) {
            handleObservedMediaRequest(
              this.__aiuObservedUrl,
              typeof body === 'string' ? body : null
            );
          }
        } catch (_) {}
        return origSend.apply(this, arguments);
      };
    }
  }

  function handleObservedSubtitleChange(itemId, newSubIndex) {
    const active = state.inPlaceSession;
    if (!active || !active.isOverlay) return;
    if (itemId && normalizeGuid(itemId) !== normalizeGuid(active.itemId)) return;

    const bitmapSet = new Set(active.bitmapSubtitleIndices || []);
    const currentBurned = active.burnedSubtitleStreamIndex ?? null;
    const targetBurned = newSubIndex !== null && newSubIndex !== undefined && bitmapSet.has(newSubIndex)
      ? newSubIndex
      : null;

    // Text/ASS/SRT/VTT subtitle switches (and turning text subs off) require ZERO worker changes!
    if (targetBurned === currentBurned) {
      return;
    }

    // Bitmap subtitle (PGS/VobSub) burn-in changed -> seamlessly hot-swap the background video-only
    // overlay while Jellyfin's original stream keeps playing untouched!
    if (state.bitmapSubSwitchTimer) {
      window.clearTimeout(state.bitmapSubSwitchTimer);
    }
    state.bitmapSubSwitchTimer = window.setTimeout(() => {
      state.bitmapSubSwitchTimer = null;
      const cur = state.inPlaceSession;
      if (!cur || !cur.isOverlay || !cur.player) return;
      const curSec = cur.player.getMovieTimeSeconds();
      applyRealtimeOptions(
        cur.itemId,
        state.lastOptions.res,
        state.lastOptions.modelId,
        state.lastOptions.codec,
        state.lastOptions.precision,
        state.lastOptions.deinterlace,
        state.lastOptions.dedupMode,
        Math.floor(Math.max(0, curSec) * 10000000),
        {
          silent: true,
          subtitleStreamIndex: newSubIndex === null ? -1 : newSubIndex,
        }
      );
    }, 350);
  }

  function hex2(n) {
    return (n & 0xff).toString(16).padStart(2, '0');
  }

  function findIsoBox(bytes, fourcc) {
    const c0 = fourcc.charCodeAt(0);
    const c1 = fourcc.charCodeAt(1);
    const c2 = fourcc.charCodeAt(2);
    const c3 = fourcc.charCodeAt(3);
    for (let i = 4; i <= bytes.length - 4; i++) {
      if (
        bytes[i] === c0 &&
        bytes[i + 1] === c1 &&
        bytes[i + 2] === c2 &&
        bytes[i + 3] === c3
      ) {
        const size =
          ((bytes[i - 4] << 24) >>> 0) +
          (bytes[i - 3] << 16) +
          (bytes[i - 2] << 8) +
          bytes[i - 1];
        if (size >= 8 && i - 4 + size <= bytes.length) {
          return { offset: i + 4, size: size - 8 };
        }
      }
    }
    return null;
  }

  function detectInitMp4MimeCodec(initBytes, codecHint, hasAudioHint) {
    const MediaSourceCtor = getMediaSourceCtor();
    if (!MediaSourceCtor || typeof MediaSourceCtor.isTypeSupported !== 'function') {
      return null;
    }

    const bytes = initBytes instanceof Uint8Array ? initBytes : new Uint8Array(initBytes);
    const videoCandidates = [];

    const avcC = findIsoBox(bytes, 'avcC');
    if (avcC && avcC.size >= 4 && bytes[avcC.offset] === 1) {
      const p = hex2(bytes[avcC.offset + 1]);
      const c = hex2(bytes[avcC.offset + 2]);
      const l = hex2(bytes[avcC.offset + 3]);
      videoCandidates.push(`avc1.${p}${c}${l}`);
      videoCandidates.push('avc1.640028', 'avc1.4d401f');
    }

    const av1C = findIsoBox(bytes, 'av1C');
    if (av1C && av1C.size >= 3) {
      const b1 = bytes[av1C.offset + 1];
      const b2 = bytes[av1C.offset + 2];
      const profile = (b1 >> 5) & 0x7;
      const level = String(b1 & 0x1f).padStart(2, '0');
      const tier = (b2 & 0x80) ? 'H' : 'M';
      const bitDepth = (b2 & 0x40) ? ((b2 & 0x20) ? '12' : '10') : '08';
      videoCandidates.push(`av01.${profile}.${level}${tier}.${bitDepth}`);
      videoCandidates.push('av01.0.08M.08', 'av01.0.04M.08');
    }

    const hvcC = findIsoBox(bytes, 'hvcC');
    if (hvcC || findIsoBox(bytes, 'hvc1') || findIsoBox(bytes, 'hev1')) {
      videoCandidates.push(
        'hvc1.1.6.L120.90',
        'hev1.1.6.L120.90',
        'hvc1.1.6.L150.90',
        'hev1.1.6.L150.90',
        'hvc1.1.6.L93.90'
      );
    }

    if (videoCandidates.length === 0) {
      const hint = String(codecHint || '').toLowerCase();
      if (hint.includes('av1')) {
        videoCandidates.push('av01.0.08M.08', 'av01.0.04M.08');
      } else if (hint.includes('hevc') || hint.includes('265')) {
        videoCandidates.push('hvc1.1.6.L120.90', 'hev1.1.6.L120.90');
      } else {
        videoCandidates.push('avc1.640028', 'avc1.4d4028', 'avc1.42e01e');
      }
    }

    const hasMp4a = Boolean(findIsoBox(bytes, 'mp4a'));
    const audioCandidates = hasMp4a
      ? ['mp4a.40.2', 'mp4a.40.5']
      : (hasAudioHint ? ['mp4a.40.2', ''] : ['']);

    for (const v of videoCandidates) {
      for (const a of audioCandidates) {
        const mime = a ? `video/mp4; codecs="${v}, ${a}"` : `video/mp4; codecs="${v}"`;
        if (MediaSourceCtor.isTypeSupported(mime)) {
          return mime;
        }
      }
    }
    return null;
  }

  function parseHlsPlaylist(text, playlistUrl) {
    const base = new URL(playlistUrl, window.location.href);
    const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
    let initUrl = null;
    let ended = false;
    let targetDuration = 2.0;
    const segments = [];

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) continue;
      if (line.startsWith('#EXT-X-ENDLIST')) {
        ended = true;
      } else if (line.startsWith('#EXT-X-TARGETDURATION:')) {
        const parsed = parseFloat(line.slice('#EXT-X-TARGETDURATION:'.length));
        if (Number.isFinite(parsed) && parsed > 0) targetDuration = parsed;
      } else if (line.startsWith('#EXT-X-MAP:')) {
        const m = line.match(/URI="([^"]+)"/i);
        if (m && m[1]) {
          initUrl = new URL(m[1], base).toString();
        }
      } else if (!line.startsWith('#')) {
        segments.push({
          key: line.split('?')[0],
          url: new URL(line, base).toString(),
        });
      }
    }

    return { initUrl, segments, ended, targetDuration };
  }

  class MseHlsPlayer {
    constructor(opts) {
      this.sessionId = opts.sessionId;
      this.playlistUrl = opts.playlistUrl;
      this.startSeconds = Math.max(0, Number(opts.startSeconds) || 0);
      this.totalDurationSeconds = Math.max(0, Number(opts.totalDurationSeconds) || 0);
      this.codecHint = opts.codecHint || '';
      this.hasAudioHint = Boolean(opts.hasAudioHint);
      this.isOverlay = opts.isOverlay !== false;
      this.onFatalError = opts.onFatalError || null;
      this.onSeekApplied = opts.onSeekApplied || null;
      this.onSessionLost = opts.onSessionLost || null;

      this.origVideo = null;
      this.overlayVideo = null;
      this.subtitleMirrorEl = null;
      this.videoEl = null;
      this.mediaSource = null;
      this.objectUrl = null;
      this.sourceBuffer = null;
      this.mimeCodec = null;
      this.initBuffer = null;
      this.firstSegment = null;
      this.firstSegmentBuffer = null;
      this.initialEnded = false;
      this.initialTranscodeOffset = 0;
      this.lastValidMovieSeconds = this.startSeconds;
      this.latchedStreamOffset = null;
      this.lastObservedOrigSrc = '';

      this.appendedKeys = new Set();
      this.playlistEnded = false;
      this.endOfStreamCalled = false;
      this.destroyed = false;
      this.isInternalSeek = false;
      this.isSeekingWorker = false;
      this.isOrigBuffering = false;
      this.bufferStallStartedAt = 0;
      this.sessionLostTriggered = false;
      this.seekGeneration = 0;
      this.seekDebounceTimer = null;
      this.pollTimer = null;
      this.syncRafId = null;
      this.lastStyleSyncAt = 0;
      this.pumping = false;
      this.abortController = new AbortController();
      this.opChain = Promise.resolve();

      this._boundOnSeeking = this._onSeeking.bind(this);
      this._boundOnTimeUpdate = this._onTimeUpdate.bind(this);
      this._boundOrigPlay = this._onOrigPlay.bind(this);
      this._boundOrigPause = this._onOrigPause.bind(this);
      this._boundOrigWaiting = this._onOrigWaiting.bind(this);
      this._boundOrigPlaying = this._onOrigPlaying.bind(this);
      this._boundOrigSeeking = this._onOrigSeeking.bind(this);
      this._boundOrigSeeked = this._onOrigSeeked.bind(this);
      this._boundOrigRateChange = this._onOrigRateChange.bind(this);
      this._boundOrigLoadStart = this._onOrigLoadStart.bind(this);
      this._boundSyncTextTracks = this._syncTextTracks.bind(this);
      this._boundRenderCues = this._renderSubtitleMirror.bind(this);
      this._boundResize = this._syncOverlayGeometry.bind(this);
      this._watchedTracks = new Set();
    }

    async _fetchBytes(url) {
      const headers = buildAuthHeaders();
      delete headers['Content-Type'];
      const resp = await fetch(url, {
        headers,
        signal: this.abortController.signal,
      });
      if (!resp.ok) {
        const err = new Error(`Stream fetch failed (${resp.status}) for ${url}`);
        err.status = resp.status;
        throw err;
      }
      return resp.arrayBuffer();
    }

    async _fetchPlaylist() {
      const headers = buildAuthHeaders();
      delete headers['Content-Type'];
      const resp = await fetch(this.playlistUrl, {
        headers,
        cache: 'no-store',
        signal: this.abortController.signal,
      });
      if (!resp.ok) {
        const err = new Error(`Playlist fetch failed (${resp.status})`);
        err.status = resp.status;
        throw err;
      }
      return parseHlsPlaylist(await resp.text(), this.playlistUrl);
    }

    async prepare() {
      let parsed = null;
      let lastErr = null;
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline && !this.destroyed) {
        try {
          parsed = await this._fetchPlaylist();
          lastErr = null;
          if (parsed.initUrl && parsed.segments.length > 0) {
            break;
          }
        } catch (err) {
          if (this.destroyed || (err && err.name === 'AbortError')) {
            return { supported: false, reason: 'Cancelled.' };
          }
          lastErr = err;
        }
        await new Promise((r) => setTimeout(r, 200));
      }

      if (!parsed || !parsed.initUrl || parsed.segments.length === 0) {
        return {
          supported: false,
          reason: (lastErr && lastErr.message) || 'HLS playlist has no ready segments yet.',
        };
      }

      const initBuf = await this._fetchBytes(parsed.initUrl);
      const mimeCodec = detectInitMp4MimeCodec(initBuf, this.codecHint, this.hasAudioHint);
      if (!mimeCodec) {
        return {
          supported: false,
          reason: `Browser MSE does not support the encoded stream (${this.codecHint || 'unknown codec'}).`,
        };
      }

      const firstSeg = parsed.segments[0];
      const firstSegBuf = await this._fetchBytes(firstSeg.url);

      this.mimeCodec = mimeCodec;
      this.initBuffer = initBuf;
      this.firstSegment = firstSeg;
      this.firstSegmentBuffer = firstSegBuf;
      this.initialEnded = parsed.ended && parsed.segments.length === 1;
      return { supported: true, mimeCodec };
    }

    _extractUrlStartSeconds(rawSrc) {
      if (!rawSrc || rawSrc.startsWith('blob:')) return 0;
      try {
        const parsed = new URL(rawSrc, window.location.href);
        const st = parsed.searchParams.get('StartTimeTicks') || parsed.searchParams.get('startTimeTicks');
        if (st !== null && Number.isFinite(Number(st)) && Number(st) > 0) {
          return Number(st) / 10000000;
        }
      } catch (_) {}
      return 0;
    }

    getMovieTimeSeconds() {
      const orig = this.origVideo;
      if (!orig) {
        return this.videoEl && Number.isFinite(this.videoEl.currentTime)
          ? this.videoEl.currentTime
          : this.lastValidMovieSeconds;
      }

      // Hold the last valid movie timestamp while origVideo is mid-reload/language-switch
      // so a transient currentTime=0 never drags the overlay back to 0:00.
      if (this.isOrigBuffering && orig.readyState < 2) {
        return this.lastValidMovieSeconds;
      }

      const raw = Number.isFinite(orig.currentTime) ? Math.max(0, orig.currentTime) : 0;
      const src = orig.currentSrc || orig.src || '';
      if (src !== this.lastObservedOrigSrc) {
        this.lastObservedOrigSrc = src;
        this.latchedStreamOffset = null;
      }

      const urlOffset = this._extractUrlStartSeconds(src);
      const osdTicks = getOsdPositionTicks();
      const osdSec = osdTicks !== null ? osdTicks / 10000000 : null;
      const observedOffset = state.mediaTiming.transcodeStartSeconds > 0
        ? state.mediaTiming.transcodeStartSeconds
        : this.initialTranscodeOffset;

      let offset = 0;
      if (urlOffset > 0) {
        // Explicit StartTimeTicks on a progressive HTTP remux URL (non-blob) is exact.
        offset = urlOffset;
      } else if (osdSec !== null && osdSec >= 0) {
        // Cross-check against Jellyfin's live OSD clock so full-timeline HLS never double-counts
        // StartTimeTicks and offset-transcoded HLS always locks onto the true movie timeline.
        if (Math.abs(osdSec - raw) < 3.5) {
          offset = 0;
        } else if (osdSec - raw >= 3.5) {
          if (observedOffset > 0 && Math.abs((observedOffset + raw) - osdSec) < 3.5) {
            offset = observedOffset;
          } else if (
            this.latchedStreamOffset !== null &&
            Math.abs((this.latchedStreamOffset + raw) - osdSec) < 3.5
          ) {
            offset = this.latchedStreamOffset;
          } else {
            offset = Math.max(0, osdSec - raw);
          }
        }
      } else if (this.latchedStreamOffset !== null) {
        offset = this.latchedStreamOffset;
      } else if (!src.startsWith('blob:')) {
        offset = 0;
      } else if (
        Number.isFinite(orig.duration) &&
        this.totalDurationSeconds > 0 &&
        Math.abs(orig.duration - this.totalDurationSeconds) < 8
      ) {
        offset = 0;
      } else {
        offset = observedOffset;
      }

      this.latchedStreamOffset = offset;
      const movieSec = Math.max(0, offset + raw);
      if (orig.readyState >= 2) {
        this.lastValidMovieSeconds = movieSec;
      }
      return movieSec;
    }

    _enqueueBufferOp(fn) {
      const run = async () => {
        if (this.destroyed || !this.sourceBuffer || !this.mediaSource || this.mediaSource.readyState === 'closed') {
          return;
        }
        await this._waitNotUpdating();
        if (this.destroyed || !this.sourceBuffer || this.mediaSource.readyState === 'closed') {
          return;
        }
        await fn();
      };
      this.opChain = this.opChain.then(run, run);
      return this.opChain;
    }

    _waitNotUpdating() {
      const sb = this.sourceBuffer;
      if (!sb || !sb.updating) return Promise.resolve();
      return new Promise((resolve) => {
        const done = () => {
          sb.removeEventListener('updateend', done);
          sb.removeEventListener('error', done);
          resolve();
        };
        sb.addEventListener('updateend', done, { once: true });
        sb.addEventListener('error', done, { once: true });
      });
    }

    _appendBufferImmediate(arrayBuffer) {
      const sb = this.sourceBuffer;
      if (!sb || !this.mediaSource || this.mediaSource.readyState === 'closed') {
        return Promise.resolve();
      }
      return new Promise((resolve, reject) => {
        const onEnd = () => {
          sb.removeEventListener('updateend', onEnd);
          sb.removeEventListener('error', onErr);
          resolve();
        };
        const onErr = (ev) => {
          sb.removeEventListener('updateend', onEnd);
          sb.removeEventListener('error', onErr);
          reject(ev instanceof Error ? ev : new Error('SourceBuffer append error'));
        };
        sb.addEventListener('updateend', onEnd, { once: true });
        sb.addEventListener('error', onErr, { once: true });
        try {
          sb.appendBuffer(arrayBuffer);
        } catch (err) {
          sb.removeEventListener('updateend', onEnd);
          sb.removeEventListener('error', onErr);
          reject(err);
        }
      });
    }

    _removeRangeImmediate(start, end) {
      const sb = this.sourceBuffer;
      if (!sb || !this.mediaSource || this.mediaSource.readyState === 'closed' || end <= start) {
        return Promise.resolve();
      }
      return new Promise((resolve) => {
        const onEnd = () => {
          sb.removeEventListener('updateend', onEnd);
          sb.removeEventListener('error', onEnd);
          resolve();
        };
        sb.addEventListener('updateend', onEnd, { once: true });
        sb.addEventListener('error', onEnd, { once: true });
        try {
          sb.remove(start, end);
        } catch (_) {
          sb.removeEventListener('updateend', onEnd);
          sb.removeEventListener('error', onEnd);
          resolve();
        }
      });
    }

    _setVideoTimeSilently(targetSeconds) {
      if (!this.videoEl) return;
      this.isInternalSeek = true;
      try {
        this.videoEl.currentTime = targetSeconds;
      } catch (_) {}
      window.setTimeout(() => {
        this.isInternalSeek = false;
      }, 250);
    }

    _getBufferedBounds() {
      const sb = this.sourceBuffer;
      if (!sb || sb.buffered.length === 0) return null;
      return {
        start: sb.buffered.start(0),
        end: sb.buffered.end(sb.buffered.length - 1),
      };
    }

    _alignPlayheadToBuffered(targetSeconds) {
      const sb = this.sourceBuffer;
      if (!sb || sb.buffered.length === 0) {
        this._setVideoTimeSilently(targetSeconds);
        return;
      }
      let bestStart = sb.buffered.start(0);
      for (let i = 0; i < sb.buffered.length; i++) {
        const s = sb.buffered.start(i);
        const e = sb.buffered.end(i);
        if (targetSeconds >= s - 0.5 && targetSeconds <= e) {
          bestStart = Math.max(targetSeconds, s + 0.02);
          break;
        }
        if (Math.abs(s - targetSeconds) < Math.abs(bestStart - targetSeconds)) {
          bestStart = s + 0.02;
        }
      }
      this._setVideoTimeSilently(bestStart);
    }

    _isTimeBuffered(seconds, tolerance = 0.5) {
      const sb = this.sourceBuffer;
      if (!sb) return false;
      for (let i = 0; i < sb.buffered.length; i++) {
        if (seconds >= sb.buffered.start(i) - tolerance && seconds <= sb.buffered.end(i) + tolerance) {
          return true;
        }
      }
      return false;
    }

    _getBufferedAheadSeconds() {
      const sb = this.sourceBuffer;
      if (!sb || !this.videoEl) return 0;
      const now = this.isOverlay ? this.getMovieTimeSeconds() : (this.videoEl.currentTime || 0);
      for (let i = 0; i < sb.buffered.length; i++) {
        const s = sb.buffered.start(i);
        const e = sb.buffered.end(i);
        if (now >= s - 1.5 && now <= e + 0.5) {
          return Math.max(0, e - now);
        }
      }
      return 0;
    }

    _syncOverlayGeometry() {
      if (!this.origVideo || !this.overlayVideo) return;
      try {
        const cs = window.getComputedStyle(this.origVideo);
        if (cs.objectFit) {
          this.overlayVideo.style.objectFit = cs.objectFit;
        }
        if (cs.objectPosition) {
          this.overlayVideo.style.objectPosition = cs.objectPosition;
        }
        if (cs.transform && cs.transform !== 'none') {
          this.overlayVideo.style.transform = cs.transform;
        } else {
          this.overlayVideo.style.transform = '';
        }
      } catch (_) {}
    }

    _setOverlayVisible(visible) {
      if (!this.overlayVideo) return;
      const has = this.overlayVideo.classList.contains('is-visible');
      if (has !== Boolean(visible)) {
        this.overlayVideo.classList.toggle('is-visible', Boolean(visible));
      }
    }

    _mountOverlayNextTo(origVideo) {
      const parent = origVideo.parentElement;
      if (!parent) return;
      try {
        const parentPos = window.getComputedStyle(parent).position;
        if (parentPos === 'static') {
          parent.style.position = 'relative';
        }
      } catch (_) {}

      // Place immediately after origVideo so Jellyfin's .videoSubtitles, JASSUB/libass <canvas>,
      // and OSD controls remain painted ABOVE the upscaled overlay!
      if (this.overlayVideo && this.overlayVideo.previousElementSibling !== origVideo) {
        origVideo.insertAdjacentElement('afterend', this.overlayVideo);
      }
      if (this.subtitleMirrorEl && this.overlayVideo) {
        this.overlayVideo.insertAdjacentElement('afterend', this.subtitleMirrorEl);
      }
      this._syncOverlayGeometry();
    }

    _bindOriginalVideoEvents(origVideo) {
      if (!origVideo) return;
      origVideo.addEventListener('play', this._boundOrigPlay);
      origVideo.addEventListener('playing', this._boundOrigPlaying);
      origVideo.addEventListener('pause', this._boundOrigPause);
      origVideo.addEventListener('waiting', this._boundOrigWaiting);
      origVideo.addEventListener('stalled', this._boundOrigWaiting);
      origVideo.addEventListener('seeking', this._boundOrigSeeking);
      origVideo.addEventListener('seeked', this._boundOrigSeeked);
      origVideo.addEventListener('ratechange', this._boundOrigRateChange);
      origVideo.addEventListener('loadstart', this._boundOrigLoadStart);
      origVideo.addEventListener('emptied', this._boundOrigLoadStart);

      if (origVideo.textTracks) {
        try {
          origVideo.textTracks.addEventListener('addtrack', this._boundSyncTextTracks);
          origVideo.textTracks.addEventListener('change', this._boundSyncTextTracks);
          origVideo.textTracks.addEventListener('removetrack', this._boundSyncTextTracks);
        } catch (_) {}
        this._syncTextTracks();
      }
    }

    _unbindOriginalVideoEvents(origVideo) {
      if (!origVideo) return;
      origVideo.removeEventListener('play', this._boundOrigPlay);
      origVideo.removeEventListener('playing', this._boundOrigPlaying);
      origVideo.removeEventListener('pause', this._boundOrigPause);
      origVideo.removeEventListener('waiting', this._boundOrigWaiting);
      origVideo.removeEventListener('stalled', this._boundOrigWaiting);
      origVideo.removeEventListener('seeking', this._boundOrigSeeking);
      origVideo.removeEventListener('seeked', this._boundOrigSeeked);
      origVideo.removeEventListener('ratechange', this._boundOrigRateChange);
      origVideo.removeEventListener('loadstart', this._boundOrigLoadStart);
      origVideo.removeEventListener('emptied', this._boundOrigLoadStart);

      if (origVideo.textTracks) {
        try {
          origVideo.textTracks.removeEventListener('addtrack', this._boundSyncTextTracks);
          origVideo.textTracks.removeEventListener('change', this._boundSyncTextTracks);
          origVideo.textTracks.removeEventListener('removetrack', this._boundSyncTextTracks);
        } catch (_) {}
      }
      for (const track of this._watchedTracks) {
        try {
          track.removeEventListener('cuechange', this._boundRenderCues);
        } catch (_) {}
      }
      this._watchedTracks.clear();
    }

    _syncTextTracks() {
      const orig = this.origVideo;
      if (!orig || !orig.textTracks) return;
      for (let i = 0; i < orig.textTracks.length; i++) {
        const track = orig.textTracks[i];
        if (!this._watchedTracks.has(track)) {
          this._watchedTracks.add(track);
          try {
            track.addEventListener('cuechange', this._boundRenderCues);
          } catch (_) {}
        }
      }
      this._renderSubtitleMirror();
    }

    _renderSubtitleMirror() {
      const mirror = this.subtitleMirrorEl;
      const orig = this.origVideo;
      if (!mirror || !orig || !orig.textTracks) return;

      // If Jellyfin's own DOM subtitle layer is actively displaying text, avoid double-rendering.
      const jfSubEl = document.querySelector('.videoSubtitlesInner, .videoSubtitles');
      if (jfSubEl && isElementVisible(jfSubEl) && (jfSubEl.textContent || '').trim().length > 0) {
        if (mirror.childElementCount > 0) mirror.innerHTML = '';
        return;
      }

      const lines = [];
      for (let i = 0; i < orig.textTracks.length; i++) {
        const track = orig.textTracks[i];
        if (track.mode !== 'showing' || !track.activeCues || track.activeCues.length === 0) {
          continue;
        }
        for (let c = 0; c < track.activeCues.length; c++) {
          const cue = track.activeCues[c];
          const text = cue && typeof cue.text === 'string' ? cue.text.replace(/<[^>]+>/g, '').trim() : '';
          if (text) lines.push(text);
        }
      }

      if (lines.length === 0) {
        if (mirror.childElementCount > 0) mirror.innerHTML = '';
        return;
      }

      mirror.innerHTML = lines
        .map((line) => `<span class="aiu-subtitle-mirror-line">${escapeHtml(line)}</span>`)
        .join('');
    }

    rebindOriginalVideo(newOrigVideo) {
      if (this.destroyed || !newOrigVideo || newOrigVideo === this.origVideo) return;
      this._unbindOriginalVideoEvents(this.origVideo);
      this.origVideo = newOrigVideo;
      this.isOrigBuffering = newOrigVideo.readyState < 3;
      this.latchedStreamOffset = null;
      this.lastObservedOrigSrc = newOrigVideo.currentSrc || newOrigVideo.src || '';
      this._mountOverlayNextTo(newOrigVideo);
      this._bindOriginalVideoEvents(newOrigVideo);
    }

    async attachOverlay(origVideo) {
      const MediaSourceCtor = getMediaSourceCtor();
      if (!MediaSourceCtor) {
        throw new Error('MediaSource API is unavailable in this browser.');
      }

      this.isOverlay = true;
      this.origVideo = origVideo;

      // Calibrate transcode offset if origVideo was already playing an offset HLS transcode.
      const origSrc = origVideo.currentSrc || origVideo.src || '';
      const rawTime = Number.isFinite(origVideo.currentTime) ? Math.max(0, origVideo.currentTime) : 0;
      const isShortenedBlob =
        origSrc.startsWith('blob:') &&
        (!Number.isFinite(origVideo.duration) ||
          this.totalDurationSeconds <= 0 ||
          Math.abs(origVideo.duration - this.totalDurationSeconds) >= 8);
      if (isShortenedBlob && state.mediaTiming.transcodeStartSeconds <= 0) {
        const inferredOffset = this.startSeconds - rawTime;
        this.initialTranscodeOffset = inferredOffset > 4.0 ? inferredOffset : 0;
      } else {
        this.initialTranscodeOffset = 0;
      }

      const overlay = document.createElement('video');
      overlay.className = 'aiu-overlay-video';
      overlay.muted = true;
      overlay.defaultMuted = true;
      overlay.playsInline = true;
      overlay.controls = false;
      overlay.preload = 'auto';
      overlay.setAttribute('muted', '');
      overlay.setAttribute('playsinline', '');
      overlay.setAttribute('aria-hidden', 'true');
      try {
        overlay.disablePictureInPicture = true;
      } catch (_) {}

      const mirror = document.createElement('div');
      mirror.className = 'aiu-subtitle-mirror';
      mirror.setAttribute('aria-hidden', 'true');

      this.overlayVideo = overlay;
      this.subtitleMirrorEl = mirror;
      this.videoEl = overlay;

      this._mountOverlayNextTo(origVideo);
      window.addEventListener('resize', this._boundResize);

      const ms = new MediaSourceCtor();
      this.mediaSource = ms;
      this.objectUrl = URL.createObjectURL(ms);

      await new Promise((resolve, reject) => {
        const onOpen = () => {
          ms.removeEventListener('sourceopen', onOpen);
          resolve();
        };
        ms.addEventListener('sourceopen', onOpen, { once: true });
        try {
          overlay.src = this.objectUrl;
        } catch (err) {
          ms.removeEventListener('sourceopen', onOpen);
          reject(err);
        }
      });

      if (this.destroyed || ms.readyState !== 'open') {
        return;
      }

      const sb = ms.addSourceBuffer(this.mimeCodec);
      sb.mode = 'segments';
      this.sourceBuffer = sb;

      if (this.totalDurationSeconds > 0) {
        try {
          ms.duration = Math.max(this.totalDurationSeconds, this.startSeconds + 30);
        } catch (_) {}
      }

      await this._enqueueBufferOp(async () => {
        sb.timestampOffset = this.startSeconds;
        await this._appendBufferImmediate(this.initBuffer);
        await this._appendBufferImmediate(this.firstSegmentBuffer);
        this.appendedKeys.add(this.firstSegment.key);
        this.initBuffer = null;
        this.firstSegmentBuffer = null;
      });

      // Align immediately to origVideo's CURRENT movie timestamp (which may have advanced 1-2s during GPU warmup).
      const liveTarget = this.getMovieTimeSeconds();
      this._alignPlayheadToBuffered(liveTarget);
      overlay.playbackRate = origVideo.playbackRate || 1;

      this._bindOriginalVideoEvents(origVideo);
      overlay.addEventListener('timeupdate', this._boundOnTimeUpdate);

      if (!origVideo.paused && origVideo.readyState >= 3) {
        overlay.play().catch(() => {});
      }

      if (this.initialEnded && !this.endOfStreamCalled && ms.readyState === 'open') {
        await this._enqueueBufferOp(async () => {
          if (ms.readyState === 'open') {
            ms.endOfStream();
            this.endOfStreamCalled = true;
          }
        });
      }

      // Cross-fade in smoothly once the first upscaled frame is decoded.
      const reveal = () => {
        if (!this.destroyed && !this.isSeekingWorker) {
          this._setOverlayVisible(true);
        }
      };
      if (overlay.readyState >= 2) {
        reveal();
      } else {
        overlay.addEventListener('loadeddata', reveal, { once: true });
        window.setTimeout(reveal, 350);
      }

      this._startPump();
      this._startSyncLoop();
    }

    async attach(videoEl) {
      return this.attachOverlay(videoEl);
    }

    _onOrigPlay() {
      if (this.destroyed || !this.overlayVideo) return;
      this.isOrigBuffering = false;
      if (!this.isSeekingWorker && this._isTimeBuffered(this.getMovieTimeSeconds(), 1.0)) {
        this.overlayVideo.play().catch(() => {});
      }
    }

    _onOrigPlaying() {
      if (this.destroyed || !this.overlayVideo) return;
      this.isOrigBuffering = false;
      const target = this.getMovieTimeSeconds();
      if (!this.isSeekingWorker && this._isTimeBuffered(target, 1.0)) {
        if (Math.abs((this.overlayVideo.currentTime || 0) - target) > 0.2) {
          this._setVideoTimeSilently(target);
        }
        this.overlayVideo.playbackRate = this.origVideo ? (this.origVideo.playbackRate || 1) : 1;
        this.overlayVideo.play().catch(() => {});
        this._setOverlayVisible(true);
      }
    }

    _onOrigPause() {
      if (this.destroyed || !this.overlayVideo) return;
      try {
        this.overlayVideo.pause();
      } catch (_) {}
    }

    _onOrigWaiting() {
      if (this.destroyed || !this.overlayVideo) return;
      this.isOrigBuffering = true;
      try {
        this.overlayVideo.pause();
      } catch (_) {}
    }

    _onOrigLoadStart() {
      // Fired when Jellyfin switches audio track or reloads an HLS manifest in place!
      // Pause overlay cleanly and recalibrate stream offset once metadata loads — zero worker restart!
      if (this.destroyed || !this.overlayVideo) return;
      this.isOrigBuffering = true;
      this.latchedStreamOffset = null;
      try {
        this.overlayVideo.pause();
      } catch (_) {}
    }

    _onOrigRateChange() {
      if (this.destroyed || !this.overlayVideo || !this.origVideo) return;
      this.overlayVideo.playbackRate = this.origVideo.playbackRate || 1;
    }

    _onOrigSeeking() {
      if (this.destroyed || !this.origVideo || !this.overlayVideo) return;
      const target = this.getMovieTimeSeconds();
      if (this._isTimeBuffered(target, 0.75)) {
        this._setVideoTimeSilently(target);
        return;
      }
      // Temporarily show origVideo immediately during distant scrub so scrubbing stays instant.
      this._setOverlayVisible(false);
      try {
        this.overlayVideo.pause();
      } catch (_) {}
    }

    _onOrigSeeked() {
      if (this.destroyed || !this.origVideo || !this.overlayVideo) return;
      const target = this.getMovieTimeSeconds();
      if (this._isTimeBuffered(target, 0.75)) {
        if (this.seekDebounceTimer) {
          window.clearTimeout(this.seekDebounceTimer);
          this.seekDebounceTimer = null;
        }
        this._setVideoTimeSilently(target);
        if (!this.origVideo.paused) {
          this.overlayVideo.play().catch(() => {});
        }
        this._setOverlayVisible(true);
        return;
      }

      this._scheduleWorkerSeek(target);
    }

    _scheduleWorkerSeek(targetSec) {
      if (this.destroyed || this.isSeekingWorker) return;
      if (this.seekDebounceTimer) {
        window.clearTimeout(this.seekDebounceTimer);
      }
      this.seekDebounceTimer = window.setTimeout(() => {
        this.seekDebounceTimer = null;
        const latestTarget = this.isOverlay ? this.getMovieTimeSeconds() : targetSec;
        if (this._isTimeBuffered(latestTarget, 1.0)) {
          this._setVideoTimeSilently(latestTarget);
          if (this.origVideo && !this.origVideo.paused) {
            this.overlayVideo.play().catch(() => {});
          }
          this._setOverlayVisible(true);
          return;
        }
        this.seekTo(latestTarget);
      }, 250);
    }

    _startSyncLoop() {
      if (this.syncRafId || this.destroyed) return;
      const step = () => {
        if (this.destroyed) {
          this.syncRafId = null;
          return;
        }
        this._syncTick();
        this.syncRafId = window.requestAnimationFrame(step);
      };
      this.syncRafId = window.requestAnimationFrame(step);
    }

    _syncTick() {
      const orig = this.origVideo;
      const overlay = this.overlayVideo;
      if (!orig || !overlay || !this.sourceBuffer) return;

      const nowMs = performance.now();
      if (nowMs - this.lastStyleSyncAt > 1000) {
        this.lastStyleSyncAt = nowMs;
        this._syncOverlayGeometry();
      }

      if (this.isSeekingWorker) {
        return;
      }

      const targetSec = this.getMovieTimeSeconds();
      const bounds = this._getBufferedBounds();

      // If Jellyfin is paused or buffering (e.g. mid audio-language switch), hold the overlay cleanly.
      if (orig.paused || this.isOrigBuffering || orig.readyState < 3) {
        if (!overlay.paused) {
          try {
            overlay.pause();
          } catch (_) {}
        }
        if (orig.paused && !orig.seeking && this._isTimeBuffered(targetSec, 0.3)) {
          if (Math.abs((overlay.currentTime || 0) - targetSec) > 0.08) {
            this._setVideoTimeSilently(targetSec);
          }
          this._setOverlayVisible(true);
        }
        this.bufferStallStartedAt = 0;
        return;
      }

      // Check whether targetSec is inside our upscaled buffer.
      if (this._isTimeBuffered(targetSec, 0.5)) {
        this.bufferStallStartedAt = 0;
        const baseRate = orig.playbackRate || 1;
        const drift = (overlay.currentTime || 0) - targetSec;

        if (Math.abs(drift) > 0.35) {
          this._setVideoTimeSilently(targetSec);
          overlay.playbackRate = baseRate;
        } else if (Math.abs(drift) > 0.04) {
          const adjust = Math.max(-0.08, Math.min(0.08, -drift * 0.45));
          overlay.playbackRate = Math.max(0.5, Math.min(2.0, baseRate + adjust));
        } else if (overlay.playbackRate !== baseRate) {
          overlay.playbackRate = baseRate;
        }

        if (overlay.paused) {
          overlay.play().catch(() => {});
        }
        if (overlay.readyState >= 2) {
          this._setOverlayVisible(true);
        }
        return;
      }

      // targetSec is outside current upscaled buffer.
      if (bounds && targetSec > bounds.end && targetSec <= bounds.end + 7.0 && !this.playlistEnded) {
        // Worker is actively encoding just ahead — wait without restarting worker.
        if (!overlay.paused) {
          try {
            overlay.pause();
          } catch (_) {}
        }
        if (!this.bufferStallStartedAt) {
          this.bufferStallStartedAt = nowMs;
        } else if (nowMs - this.bufferStallStartedAt > 1200) {
          // Temporarily reveal origVideo underneath so playback NEVER freezes while GPU catches up!
          this._setOverlayVisible(false);
        }
        if (!this.pumping) {
          this._pumpTick();
        }
        return;
      }

      // Distant mismatch (e.g. seek or post-track-switch jump) -> reveal origVideo & seek worker.
      if (bounds && (targetSec < bounds.start - 4.0 || targetSec > bounds.end + 7.0)) {
        this._setOverlayVisible(false);
        if (!overlay.paused) {
          try {
            overlay.pause();
          } catch (_) {}
        }
        this._scheduleWorkerSeek(targetSec);
      }
    }

    _startPump() {
      if (this.pollTimer || this.destroyed) return;
      this.pollTimer = window.setInterval(() => {
        this._pumpTick();
      }, 750);
      this._pumpTick();
    }

    async _evictOldBuffer(keepBehindSeconds) {
      const sb = this.sourceBuffer;
      if (!sb || !this.videoEl || sb.buffered.length === 0) return;
      const now = this.isOverlay ? this.getMovieTimeSeconds() : (this.videoEl.currentTime || 0);
      const removeEnd = now - keepBehindSeconds;
      const bufStart = sb.buffered.start(0);
      if (removeEnd > bufStart + 5) {
        await this._removeRangeImmediate(bufStart, removeEnd);
      }
    }

    async _pumpTick() {
      if (this.destroyed || this.pumping || this.isSeekingWorker) return;
      if (!this.videoEl || !this.videoEl.isConnected) {
        return;
      }
      if (!this.mediaSource || this.mediaSource.readyState !== 'open' || !this.sourceBuffer) {
        return;
      }

      const gen = this.seekGeneration;
      this.pumping = true;
      try {
        await this._enqueueBufferOp(() => this._evictOldBuffer(30));

        if (this._getBufferedAheadSeconds() > 25 && !this.playlistEnded) {
          return;
        }

        const parsed = await this._fetchPlaylist();
        if (this.destroyed || gen !== this.seekGeneration) return;
        this.playlistEnded = parsed.ended;

        let appendedThisTick = 0;
        for (const seg of parsed.segments) {
          if (this.destroyed || gen !== this.seekGeneration) return;
          if (this.appendedKeys.has(seg.key)) continue;
          if (appendedThisTick >= 2 && this._getBufferedAheadSeconds() >= 12) {
            break;
          }

          const segBuf = await this._fetchBytes(seg.url);
          if (this.destroyed || gen !== this.seekGeneration) return;

          await this._enqueueBufferOp(async () => {
            if (this.destroyed || gen !== this.seekGeneration) return;
            try {
              await this._appendBufferImmediate(segBuf);
            } catch (err) {
              if (err && err.name === 'QuotaExceededError') {
                await this._evictOldBuffer(5);
                await this._appendBufferImmediate(segBuf);
              } else {
                throw err;
              }
            }
            this.appendedKeys.add(seg.key);
          });
          appendedThisTick++;
        }

        const allAppended = parsed.segments.every((s) => this.appendedKeys.has(s.key));
        if (parsed.ended && allAppended && !this.endOfStreamCalled && gen === this.seekGeneration) {
          await this._enqueueBufferOp(async () => {
            if (
              !this.destroyed &&
              gen === this.seekGeneration &&
              this.mediaSource &&
              this.mediaSource.readyState === 'open'
            ) {
              try {
                this.mediaSource.endOfStream();
                this.endOfStreamCalled = true;
              } catch (_) {}
            }
          });
        }
      } catch (err) {
        if (this.destroyed || (err && err.name === 'AbortError')) return;
        if (err && err.status === 404 && !this.sessionLostTriggered) {
          this.sessionLostTriggered = true;
          if (typeof this.onSessionLost === 'function') {
            this.onSessionLost(this.getMovieTimeSeconds());
          }
        }
      } finally {
        this.pumping = false;
      }
    }

    _onTimeUpdate() {
      if (this.destroyed || !this.videoEl || !this.sourceBuffer) return;
      if (this._getBufferedAheadSeconds() < 8 && !this.pumping && !this.isSeekingWorker) {
        this._pumpTick();
      }
    }

    _onSeeking() {
      if (this.isOverlay || this.destroyed || this.isInternalSeek || !this.videoEl) return;
      const targetSec = Math.max(0, this.videoEl.currentTime || 0);
      if (this._isTimeBuffered(targetSec)) {
        return;
      }
      this._scheduleWorkerSeek(targetSec);
    }

    async seekTo(targetSeconds) {
      if (this.destroyed || !this.videoEl || !this.mediaSource || !this.sourceBuffer) return;
      const clampedTarget = Math.max(
        0,
        this.totalDurationSeconds > 0
          ? Math.min(targetSeconds, Math.max(0, this.totalDurationSeconds - 1))
          : targetSeconds
      );

      this.seekGeneration++;
      const gen = this.seekGeneration;
      this.isSeekingWorker = true;
      this._setOverlayVisible(false);

      // Abort any in-flight segment fetches from before the seek.
      try {
        this.abortController.abort();
      } catch (_) {}
      this.abortController = new AbortController();

      try {
        const updated = await apiJson(`AIUpscale/Sessions/${encodeURIComponent(this.sessionId)}/Seek`, {
          method: 'POST',
          body: JSON.stringify({ PositionSeconds: clampedTarget }),
        });
        if (this.destroyed || gen !== this.seekGeneration) return;

        const newStart = Number.isFinite(updated && updated.StartSeconds)
          ? updated.StartSeconds
          : clampedTarget;

        let parsed = null;
        const deadline = Date.now() + 8000;
        while (Date.now() < deadline && !this.destroyed && gen === this.seekGeneration) {
          parsed = await this._fetchPlaylist();
          if (parsed.initUrl && parsed.segments.length > 0) break;
          await new Promise((r) => setTimeout(r, 200));
        }
        if (this.destroyed || gen !== this.seekGeneration || !parsed || !parsed.initUrl || parsed.segments.length === 0) {
          return;
        }

        const initBuf = await this._fetchBytes(parsed.initUrl);
        const firstSeg = parsed.segments[0];
        const firstSegBuf = await this._fetchBytes(firstSeg.url);
        if (this.destroyed || gen !== this.seekGeneration) return;

        await this._enqueueBufferOp(async () => {
          if (this.destroyed || gen !== this.seekGeneration) return;
          const sb = this.sourceBuffer;
          const ms = this.mediaSource;
          if (!sb || !ms || ms.readyState === 'closed') return;

          if (sb.buffered.length > 0) {
            const firstStart = sb.buffered.start(0);
            const lastEnd = sb.buffered.end(sb.buffered.length - 1);
            await this._removeRangeImmediate(Math.max(0, firstStart - 1), lastEnd + 1);
          }

          this.startSeconds = newStart;
          this.appendedKeys.clear();
          this.playlistEnded = parsed.ended;
          this.endOfStreamCalled = false;

          if (this.totalDurationSeconds > 0 && ms.readyState === 'open') {
            try {
              ms.duration = Math.max(this.totalDurationSeconds, newStart + 30);
            } catch (_) {}
          }

          sb.timestampOffset = newStart;
          await this._appendBufferImmediate(initBuf);
          await this._appendBufferImmediate(firstSegBuf);
          this.appendedKeys.add(firstSeg.key);
        });

        const liveTarget = this.isOverlay ? this.getMovieTimeSeconds() : newStart;
        this._alignPlayheadToBuffered(liveTarget);
        const shouldPlay = this.origVideo ? (!this.origVideo.paused && this.origVideo.readyState >= 3) : false;
        if (shouldPlay) {
          this.videoEl.play().catch(() => {});
        }
        if (this._isTimeBuffered(liveTarget, 1.0)) {
          this._setOverlayVisible(true);
        }
        if (typeof this.onSeekApplied === 'function') {
          this.onSeekApplied(newStart);
        }
      } catch (err) {
        if (!this.destroyed && (!err || err.name !== 'AbortError')) {
          if (err && (err.status === 404 || /404/.test(String(err.message || ''))) && !this.sessionLostTriggered) {
            this.sessionLostTriggered = true;
            if (typeof this.onSessionLost === 'function') {
              this.onSessionLost(this.getMovieTimeSeconds());
            }
          }
        }
      } finally {
        if (gen === this.seekGeneration) {
          this.isSeekingWorker = false;
          this._pumpTick();
        }
      }
    }

    destroy() {
      this.destroyed = true;
      this.seekGeneration++;
      if (this.syncRafId) {
        window.cancelAnimationFrame(this.syncRafId);
        this.syncRafId = null;
      }
      if (this.pollTimer) {
        window.clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
      if (this.seekDebounceTimer) {
        window.clearTimeout(this.seekDebounceTimer);
        this.seekDebounceTimer = null;
      }
      window.removeEventListener('resize', this._boundResize);
      try {
        this.abortController.abort();
      } catch (_) {}
      this._unbindOriginalVideoEvents(this.origVideo);
      if (this.videoEl) {
        this.videoEl.removeEventListener('seeking', this._boundOnSeeking);
        this.videoEl.removeEventListener('timeupdate', this._boundOnTimeUpdate);
      }
      if (this.mediaSource && this.mediaSource.readyState === 'open') {
        try {
          if (this.sourceBuffer && !this.sourceBuffer.updating) {
            this.mediaSource.endOfStream();
          }
        } catch (_) {}
      }
      if (this.overlayVideo) {
        try {
          this.overlayVideo.pause();
          this.overlayVideo.removeAttribute('src');
          this.overlayVideo.load();
          this.overlayVideo.remove();
        } catch (_) {}
        this.overlayVideo = null;
      }
      if (this.subtitleMirrorEl) {
        try {
          this.subtitleMirrorEl.remove();
        } catch (_) {}
        this.subtitleMirrorEl = null;
      }
      if (this.objectUrl) {
        try {
          URL.revokeObjectURL(this.objectUrl);
        } catch (_) {}
        this.objectUrl = null;
      }
      this.appendedKeys.clear();
      this.initBuffer = null;
      this.firstSegmentBuffer = null;
      this.sourceBuffer = null;
      this.mediaSource = null;
      this.videoEl = null;
      this.origVideo = null;
    }
  }

  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function getApiClient() {
    return window.ApiClient || null;
  }

  function getDeviceId() {
    const api = getApiClient();
    if (api && typeof api.deviceId === 'function') {
      return api.deviceId() || '';
    }
    return '';
  }

  function isJellyfinMediaPlayer() {
    return Boolean(
      window.NativeShell ||
      window.jmpInfo ||
      /JellyfinMediaPlayer|Jellyfin Desktop/i.test(navigator.userAgent || '')
    );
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

  function showToast(message, durationMs = 4500) {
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
    const rawW = Math.round((window.screen.width || window.innerWidth || 1920) * dpr);
    const rawH = Math.round((window.screen.height || window.innerHeight || 1080) * dpr);
    return {
      width: Math.max(2, Math.floor(rawW / 2) * 2),
      height: Math.max(2, Math.floor(rawH / 2) * 2),
    };
  }

  function extractItemIdFromUrl() {
    const hash = window.location.hash || window.location.search || '';
    const match = hash.match(/[?&]id=([a-f0-9-]{32,36})/i);
    return match ? match[1] : null;
  }

  function extractItemIdFromVideoSrc() {
    const videoEl = getOriginalVideoElement();
    const src = videoEl ? (videoEl.currentSrc || videoEl.src || '') : '';
    const m = src.match(/\/videos\/([a-f0-9-]{32,36})\//i);
    return m ? m[1] : null;
  }

  function parseClockToSeconds(text) {
    if (!text) return null;
    const firstPart = String(text).split('/')[0].trim();
    const match = firstPart.match(/^(\d+):(\d{2})(?::(\d{2}))?$/);
    if (!match) return null;
    if (match[3] !== undefined) {
      return parseInt(match[1], 10) * 3600 + parseInt(match[2], 10) * 60 + parseInt(match[3], 10);
    }
    return parseInt(match[1], 10) * 60 + parseInt(match[2], 10);
  }

  function formatTicksClock(ticks) {
    if (!Number.isFinite(ticks) || ticks <= 0) return '0:00';
    const totalSec = Math.floor(ticks / 10000000);
    const hrs = Math.floor(totalSec / 3600);
    const mins = Math.floor((totalSec % 3600) / 60);
    const secs = totalSec % 60;
    const pad = (n) => String(n).padStart(2, '0');
    return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${mins}:${pad(secs)}`;
  }

  function getOsdPositionTicks() {
    const selectors = [
      '.videoOsdBottom .osdPositionText',
      '.osdPositionText',
      '.videoOsdBottom .osdTimeText',
      '.osdTimeText',
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (!el || !el.textContent) continue;
      const sec = parseClockToSeconds(el.textContent);
      if (sec !== null && sec >= 0) {
        return sec * 10000000;
      }
    }
    return null;
  }

  function canAttemptInPlaceWebSwap(videoEl) {
    if (isJellyfinMediaPlayer() || !videoEl || !videoEl.isConnected) {
      return false;
    }
    if (!getMediaSourceCtor()) {
      return false;
    }
    // Synchronized video-only overlay works seamlessly for BOTH Direct Play (HTTP/HTTPS)
    // and Jellyfin HLS/remux/transcode streams (blob: via hls.js) without ever touching
    // origVideo.src, starting a new Jellyfin stream, or disrupting audio/subtitle switching!
    const currentSrc = videoEl.currentSrc || videoEl.src || '';
    return Boolean(currentSrc || videoEl.readyState > 0);
  }

  function getLivePositionTicks(serverTicks, isAlreadyAiActive, isInPlaceActive) {
    const videoEl = getOriginalVideoElement();
    const osdTicks = getOsdPositionTicks();
    const srvTicks = Number.isFinite(serverTicks) && serverTicks > 0 ? serverTicks : 0;

    // When our synchronized overlay is active, ask it for the exact calibrated movie timestamp.
    if (isInPlaceActive && state.inPlaceSession && state.inPlaceSession.player) {
      const overlaySec = state.inPlaceSession.player.getMovieTimeSeconds();
      if (Number.isFinite(overlaySec) && overlaySec > 0) {
        return Math.floor(overlaySec * 10000000);
      }
    }

    const videoSec = videoEl && Number.isFinite(videoEl.currentTime) && videoEl.currentTime > 0
      ? videoEl.currentTime
      : null;
    const videoTicks = videoSec !== null ? Math.floor(videoSec * 10000000) : 0;

    // When already inside our in-place MSE AI stream, timeline is aligned directly with the movie.
    if (isInPlaceActive) {
      if (osdTicks !== null && osdTicks > 0) return osdTicks;
      if (videoTicks > 0) return videoTicks;
      return srvTicks;
    }

    // When already inside a session-switched AI HLS stream (e.g. JMP / mpv), video.currentTime / OSD
    // reflects elapsed offset since the AI session's StartSeconds, which the server adds back.
    if (isAlreadyAiActive) {
      if (videoTicks > 0) return videoTicks;
      if (osdTicks !== null && osdTicks > 0) return osdTicks;
      return srvTicks;
    }

    // When switching from Original -> AI Upscale, NEVER let a post-seek transcoded
    // video.currentTime (which resets to ~0s on HLS transcodes) clobber the true movie position.
    if (videoEl) {
      const src = videoEl.currentSrc || videoEl.src || '';
      if (!src.startsWith('blob:') && videoTicks > 0) {
        return videoTicks;
      }
    }
    if (osdTicks !== null && osdTicks > 0) {
      return osdTicks;
    }
    if (srvTicks > 0) {
      return srvTicks;
    }
    return videoTicks;
  }

  function getResolvedAbsoluteMovieTicks(playback) {
    if (state.inPlaceSession && state.inPlaceSession.player) {
      const movieSec = state.inPlaceSession.player.getMovieTimeSeconds();
      if (Number.isFinite(movieSec) && movieSec > 0) {
        return Math.floor(movieSec * 10000000);
      }
    }
    const videoEl = getOriginalVideoElement();
    if (playback && playback.IsAiUpscaleActive && playback.ActiveRealtimeSession) {
      const rt = playback.ActiveRealtimeSession;
      if (playback.UsesInPlacePlayer) {
        return playback.AbsolutePositionTicks || playback.PositionTicks || 0;
      }
      const startTicks = Math.round((rt.StartSeconds || 0) * 10000000);
      const osdTicks = getOsdPositionTicks();
      const videoTicks = videoEl && Number.isFinite(videoEl.currentTime) && videoEl.currentTime > 0
        ? Math.floor(videoEl.currentTime * 10000000)
        : 0;
      const elapsedTicks = videoTicks > 0 ? videoTicks : (osdTicks || 0);
      if (elapsedTicks > 0) {
        const computed = startTicks + elapsedTicks;
        return playback.RunTimeTicks > 0 ? Math.min(computed, playback.RunTimeTicks) : computed;
      }
      if (playback.AbsolutePositionTicks > 0) {
        return playback.AbsolutePositionTicks;
      }
      return startTicks;
    }
    return (playback && (playback.AbsolutePositionTicks || playback.PositionTicks)) || getOsdPositionTicks() || 0;
  }

  async function fetchCurrentPlaybackState() {
    if (!getApiClient()) return null;
    try {
      const deviceId = getDeviceId();
      const qs = deviceId ? `?deviceId=${encodeURIComponent(deviceId)}` : '';
      const info = await apiJson(`AIUpscale/Playback/Current${qs}`);
      state.playbackState = info;

      // Sync bitmap subtitle metadata and detect any out-of-band bitmap subtitle switch.
      if (info && info.HasActivePlayback && state.inPlaceSession && state.inPlaceSession.isOverlay) {
        if (normalizeGuid(info.ItemId) === normalizeGuid(state.inPlaceSession.itemId)) {
          if (Array.isArray(info.BitmapSubtitleIndices)) {
            state.inPlaceSession.bitmapSubtitleIndices = info.BitmapSubtitleIndices;
          }
          const srvSub = info.SubtitleStreamIndex !== undefined && info.SubtitleStreamIndex !== null && info.SubtitleStreamIndex >= 0
            ? info.SubtitleStreamIndex
            : null;
          handleObservedSubtitleChange(info.ItemId, srvSub);
        }
      }

      updateOsdButtonState();
      return info;
    } catch (_) {
      return state.playbackState;
    }
  }

  function resolveTargetBounds(resChoice) {
    const screenRes = getClientFullscreenResolution();
    if (!resChoice || resChoice === 'auto') {
      return { width: screenRes.width, height: screenRes.height };
    }
    const h = parseInt(resChoice, 10) || 1080;
    const w = Math.round((h * 16) / 9);
    return { width: w, height: h };
  }

  function isRealtimeActiveNow() {
    return Boolean(
      state.inPlaceSession ||
      (state.playbackState && state.playbackState.IsAiUpscaleActive)
    );
  }

  function updateOsdButtonState() {
    const btn = document.querySelector('#aiupscale-osd-toggle');
    if (!btn) return;
    const labelEl = btn.querySelector('.aiu-osd-label');

    const rt = state.playbackState && state.playbackState.ActiveRealtimeSession;
    const ip = state.inPlaceSession;
    const active = isRealtimeActiveNow();

    let nextTitle;
    let nextLabel;
    if (active) {
      const height = (ip && ip.outputHeight) || (rt && rt.OutputHeight) || null;
      const model = (ip && ip.modelId) || (rt && rt.ModelId) || 'AI';
      const modeTag = ip ? (ip.isOverlay ? ' · Seamless Overlay' : ' · In-Place') : '';
      nextTitle = `Real-Time AI Upscale Active (${model}${height ? ` → ${height}p` : ''}${modeTag}) — click for options`;
      nextLabel = height ? `AI ${height}p` : 'AI On';
    } else {
      nextTitle = 'Real-Time NVIDIA AI Upscaling Options';
      nextLabel = 'AI Upscale';
    }

    // Avoid redundant DOM writes/repaints over transparent QtWebEngine video layers.
    if (btn.classList.contains('aiu-active') !== active) {
      btn.classList.toggle('aiu-active', active);
    }
    if (btn.title !== nextTitle) {
      btn.title = nextTitle;
    }
    if (labelEl && labelEl.textContent !== nextLabel) {
      labelEl.textContent = nextLabel;
    }
  }

  function closeRealtimePopover() {
    const existing = document.querySelector('#aiupscale-rt-popover');
    if (existing) existing.remove();
    state.popoverOpen = false;
  }

  async function stopInPlaceSession(restoreVideo, keepalive = false) {
    const active = state.inPlaceSession;
    if (!active) return;
    state.inPlaceSession = null;
    if (state.bitmapSubSwitchTimer) {
      window.clearTimeout(state.bitmapSubSwitchTimer);
      state.bitmapSubSwitchTimer = null;
    }

    if (active.player) {
      try {
        active.player.destroy();
      } catch (_) {}
    }

    // Legacy non-overlay fallback only (e.g. Safari native HLS without MSE):
    if (!active.isOverlay && restoreVideo && active.originalSrc) {
      const videoEl = active.videoEl && active.videoEl.isConnected
        ? active.videoEl
        : getOriginalVideoElement();
      if (videoEl) {
        const resumeSeconds =
          Number.isFinite(videoEl.currentTime) && videoEl.currentTime > 0
            ? videoEl.currentTime
            : (active.startSeconds || 0);
        const wasPaused = videoEl.paused;
        const savedRate = videoEl.playbackRate || 1;
        videoEl.src = active.originalSrc;
        videoEl.addEventListener(
          'loadedmetadata',
          () => {
            try {
              videoEl.currentTime = resumeSeconds;
              videoEl.playbackRate = savedRate;
            } catch (_) {}
            if (!wasPaused) {
              videoEl.play().catch(() => {});
            }
          },
          { once: true }
        );
      }
    }

    try {
      await fetch(apiUrl(`AIUpscale/Sessions/${encodeURIComponent(active.sessionId)}`), {
        method: 'DELETE',
        headers: buildAuthHeaders(),
        keepalive: Boolean(keepalive),
      });
    } catch (_) {}

    if (state.playbackState && state.playbackState.ActiveRealtimeSession &&
        state.playbackState.ActiveRealtimeSession.SessionId === active.sessionId) {
      state.playbackState.IsAiUpscaleActive = false;
      state.playbackState.ActiveRealtimeSession = null;
      state.playbackState.UsesInPlacePlayer = false;
    }
    updateOsdButtonState();
  }

  async function applyRealtimeOptions(
    itemId,
    resChoice,
    modelId,
    codec,
    precision,
    deinterlace,
    dedupMode = 'auto',
    explicitAbsoluteTicks = null,
    extraOpts = null
  ) {
    const silent = Boolean(extraOpts && extraOpts.silent);
    const explicitSubIndex = extraOpts && extraOpts.subtitleStreamIndex !== undefined
      ? extraOpts.subtitleStreamIndex
      : undefined;

    const btn = document.querySelector('#aiupscale-osd-toggle');
    const applyBtn = document.querySelector('#aiu-rt-apply');
    const recBox = document.querySelector('#aiu-rt-rec-box');
    const prevApplyText = applyBtn ? applyBtn.textContent : '';

    if (btn) btn.classList.add('aiu-busy');
    if (applyBtn) {
      applyBtn.disabled = true;
      applyBtn.textContent = 'Starting AI overlay…';
    }

    // Close the floating popover immediately on Jellyfin Media Player / Desktop so no fixed
    // WebEngine overlay remains composited over live libmpv video while the worker warms up.
    if (isJellyfinMediaPlayer()) {
      closeRealtimePopover();
    }

    state.lastOptions = {
      res: resChoice,
      modelId,
      codec,
      precision,
      deinterlace: deinterlace || 'auto',
      dedupMode: dedupMode || 'auto',
    };
    const bounds = resolveTargetBounds(resChoice);
    const freshPlayback = await fetchCurrentPlaybackState();
    const videoEl = getOriginalVideoElement();
    const preferInPlace = canAttemptInPlaceWebSwap(videoEl);
    const supportedCodecs = preferInPlace ? getBrowserSupportedVideoCodecs() : [];
    const inPlaceNow = Boolean(state.inPlaceSession);
    const activeNow = isRealtimeActiveNow();
    const serverTicks = freshPlayback
      ? (inPlaceNow ? (freshPlayback.AbsolutePositionTicks || freshPlayback.PositionTicks) : freshPlayback.PositionTicks)
      : (state.playbackState ? state.playbackState.PositionTicks : 0);

    const hasExplicitTicks = Number.isFinite(explicitAbsoluteTicks) && explicitAbsoluteTicks >= 0;
    const positionTicks = hasExplicitTicks
      ? Math.floor(explicitAbsoluteTicks)
      : getLivePositionTicks(serverTicks, activeNow, inPlaceNow);
    const positionIsAbsolute = hasExplicitTicks || inPlaceNow || !activeNow;
    const deviceId = getDeviceId();

    // If replacing an existing overlay (changing resolution/model/bitmap-sub), fade out the old
    // overlay so origVideo bridges the 1-2s GPU warmup smoothly with zero interruption.
    if (preferInPlace && state.inPlaceSession && state.inPlaceSession.player) {
      try {
        state.inPlaceSession.player.destroy();
      } catch (_) {}
      state.inPlaceSession = null;
    }

    if (!silent) {
      showToast(
        preferInPlace
          ? `Preparing seamless AI Upscale overlay (${bounds.height}p)…`
          : `Starting GPU AI Upscale stream (${bounds.height}p)…`,
        5500
      );
    }

    try {
      const payload = {
        DeviceId: deviceId || undefined,
        ItemId: itemId,
        PositionTicks: positionTicks,
        PositionIsAbsolute: positionIsAbsolute,
        PreferInPlaceSwap: preferInPlace,
        AudioPolicy: preferInPlace ? 'none' : 'copy',
        SupportedCodecs: supportedCodecs.length > 0 ? supportedCodecs : undefined,
        TargetWidth: bounds.width,
        TargetHeight: bounds.height,
        ModelId: modelId || 'auto',
        Codec: codec || undefined,
        Precision: precision || 'auto',
        Deinterlace: deinterlace || 'auto',
        DedupMode: dedupMode || 'auto',
      };
      if (explicitSubIndex !== undefined) {
        payload.SubtitleStreamIndex = explicitSubIndex;
      }

      const res = await apiJson('AIUpscale/Playback/Switch', {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      const outLabel = res && res.TargetWidth && res.TargetHeight
        ? `${res.TargetWidth}×${res.TargetHeight}`
        : `${bounds.height}p`;

      const liveOrigVideo = getOriginalVideoElement() || videoEl;
      if (res && res.InPlaceSwapReady && res.PlaylistUrl && liveOrigVideo && liveOrigVideo.isConnected) {
        const totalDurationSeconds =
          (res.RunTimeTicks > 0 ? res.RunTimeTicks / 10000000 : 0) ||
          (Number.isFinite(liveOrigVideo.duration) && liveOrigVideo.duration > 0 ? liveOrigVideo.duration : 0);

        const msePlayer = new MseHlsPlayer({
          sessionId: res.SessionId,
          playlistUrl: apiUrl(res.PlaylistUrl),
          startSeconds: Number.isFinite(res.StartSeconds) ? res.StartSeconds : (res.PositionTicks || 0) / 10000000,
          totalDurationSeconds,
          codecHint: res.Codec || codec || '',
          hasAudioHint: Boolean(res.HasAudio),
          isOverlay: true,
          onSeekApplied: (newStart) => {
            if (state.inPlaceSession && state.inPlaceSession.sessionId === res.SessionId) {
              state.inPlaceSession.startSeconds = newStart;
            }
            updateOsdButtonState();
          },
          onSessionLost: (resumeSec) => {
            if (state.overlayRecovering) return;
            const cur = state.inPlaceSession;
            if (!cur || cur.sessionId !== res.SessionId) return;
            const curOrig = getOriginalVideoElement();
            if (!curOrig || !curOrig.isConnected || !isMediaPlaybackActive()) return;
            state.overlayRecovering = true;
            applyRealtimeOptions(
              cur.itemId,
              state.lastOptions.res,
              state.lastOptions.modelId,
              state.lastOptions.codec,
              state.lastOptions.precision,
              state.lastOptions.deinterlace,
              state.lastOptions.dedupMode,
              Math.floor(Math.max(0, resumeSec || 0) * 10000000),
              { silent: true }
            ).finally(() => {
              state.overlayRecovering = false;
            });
          },
        });

        let prep = { supported: false, reason: 'Overlay MSE preparation failed.' };
        try {
          prep = await msePlayer.prepare();
        } catch (prepErr) {
          prep = { supported: false, reason: prepErr.message };
        }

        if (prep.supported) {
          await msePlayer.attachOverlay(liveOrigVideo);
          state.inPlaceSession = {
            sessionId: res.SessionId,
            itemId,
            videoEl: liveOrigVideo,
            isOverlay: true,
            originalSrc: null,
            startSeconds: msePlayer.startSeconds,
            totalDurationSeconds,
            modelId: res.ModelId,
            codec: res.Codec,
            precision: res.Precision,
            outputWidth: res.TargetWidth,
            outputHeight: res.TargetHeight,
            burnedSubtitleStreamIndex: res.BurnedSubtitleStreamIndex ?? null,
            bitmapSubtitleIndices: Array.isArray(res.BitmapSubtitleIndices) ? res.BitmapSubtitleIndices : [],
            player: msePlayer,
          };
          closeRealtimePopover();
          if (!silent) {
            showToast(
              `AI Upscale active: ${res.ModelId || 'auto'} → ${outLabel} (seamless overlay)`,
              4500
            );
          }
          setTimeout(() => fetchCurrentPlaybackState(), 1200);
          return;
        }

        // If a non-H.264 codec failed MSE on Web, retry once in-place with H.264 overlay
        // rather than falling back to SendPlayCommand (which would start a new stream).
        msePlayer.destroy();
        const usedCodec = String(res.Codec || codec || '').toLowerCase();
        const alreadyRetriedH264 = Boolean(extraOpts && extraOpts.retriedH264);
        if (!alreadyRetriedH264 && usedCodec && !usedCodec.includes('h264') && supportedCodecs.includes('h264_nvenc')) {
          try {
            await apiJson(`AIUpscale/Sessions/${encodeURIComponent(res.SessionId)}`, { method: 'DELETE' });
          } catch (_) {}
          return applyRealtimeOptions(
            itemId,
            resChoice,
            modelId,
            'h264_nvenc',
            precision,
            deinterlace,
            dedupMode,
            positionTicks,
            { ...(extraOpts || {}), retriedH264: true }
          );
        }

        // Only fall back to session switch when the browser has no supported MSE video codecs at all.
        if (supportedCodecs.length === 0) {
          const fbRes = await apiJson('AIUpscale/Playback/FallbackSwitch', {
            method: 'POST',
            body: JSON.stringify({
              DeviceId: deviceId || undefined,
              ItemId: itemId,
              SessionId: res.SessionId,
            }),
          });

          if (fbRes && fbRes.SwitchedViaSession) {
            closeRealtimePopover();
            const atSuffix = res.PositionTicks > 0 ? ` (from ${formatTicksClock(res.PositionTicks)})` : '';
            showToast(
              `AI Upscale active (session switch fallback): ${res.ModelId || 'auto'} → ${outLabel}${atSuffix}`,
              5500
            );
            setTimeout(() => fetchCurrentPlaybackState(), 1500);
            return;
          }
        }
        try {
          await apiJson(`AIUpscale/Sessions/${encodeURIComponent(res.SessionId)}`, { method: 'DELETE' });
        } catch (_) {}
        throw new Error(prep.reason || 'Browser MSE could not play the AI overlay stream.');
      }

      if (res && res.SwitchedViaSession) {
        closeRealtimePopover();
        const atSuffix = res.PositionTicks > 0 ? ` (from ${formatTicksClock(res.PositionTicks)})` : '';
        showToast(
          `AI Upscale active on ${res.Client || (isJellyfinMediaPlayer() ? 'Jellyfin Media Player' : 'player')}: ${res.ModelId || 'auto'} → ${outLabel}${atSuffix}`,
          5000
        );
        setTimeout(() => fetchCurrentPlaybackState(), 1500);
      } else if (res && res.PlaylistUrl) {
        // Native HLS fallback (e.g. Safari without MSE) when server session could not receive PlayNow.
        if (!liveOrigVideo) {
          throw new Error('Could not send Play command to active player session.');
        }
        const originalSrc = liveOrigVideo.currentSrc || liveOrigVideo.src;
        liveOrigVideo.src = apiUrl(res.PlaylistUrl);
        liveOrigVideo.play().catch(() => {});
        state.inPlaceSession = {
          sessionId: res.SessionId,
          itemId,
          videoEl: liveOrigVideo,
          isOverlay: false,
          originalSrc,
          startSeconds: (res.PositionTicks || 0) / 10000000,
          totalDurationSeconds: res.RunTimeTicks > 0 ? res.RunTimeTicks / 10000000 : 0,
          modelId: res.ModelId,
          codec: res.Codec,
          precision: res.Precision,
          outputWidth: res.TargetWidth,
          outputHeight: res.TargetHeight,
          burnedSubtitleStreamIndex: res.BurnedSubtitleStreamIndex ?? null,
          bitmapSubtitleIndices: Array.isArray(res.BitmapSubtitleIndices) ? res.BitmapSubtitleIndices : [],
          player: null,
        };
        closeRealtimePopover();
        showToast(`AI Upscale active: ${res.ModelId} → ${outLabel}`, 5000);
      }
    } catch (err) {
      if (recBox && recBox.isConnected) {
        recBox.classList.remove('is-active');
        recBox.textContent = `Error: ${err.message}`;
      }
      if (applyBtn && applyBtn.isConnected) {
        applyBtn.disabled = false;
        applyBtn.textContent = prevApplyText || 'Enable Real-Time Upscale';
      }
      if (!silent) {
        showToast(`Real-time AI Upscale failed: ${err.message}`, 7000);
      }
    } finally {
      if (btn) btn.classList.remove('aiu-busy');
      updateOsdButtonState();
    }
  }

  async function disableRealtimeUpscale(itemId) {
    const btn = document.querySelector('#aiupscale-osd-toggle');
    if (btn) btn.classList.add('aiu-busy');

    try {
      if (state.inPlaceSession) {
        await stopInPlaceSession(true);
      } else {
        const serverTicks = state.playbackState ? state.playbackState.PositionTicks : 0;
        const positionTicks = getLivePositionTicks(serverTicks, true, false);
        await apiJson('AIUpscale/Playback/Restore', {
          method: 'POST',
          body: JSON.stringify({
            DeviceId: getDeviceId() || undefined,
            ItemId: itemId,
            PositionTicks: positionTicks,
            PositionIsAbsolute: false,
          }),
        });
        setTimeout(() => fetchCurrentPlaybackState(), 1200);
      }
      closeRealtimePopover();
      showToast('AI Upscale disabled — restored original stream.', 4000);
    } catch (err) {
      showToast(`Failed to restore original stream: ${err.message}`, 6000);
    } finally {
      if (btn) btn.classList.remove('aiu-busy');
      updateOsdButtonState();
    }
  }

  async function openRealtimeOptionsPopover() {
    if (state.popoverOpen) {
      closeRealtimePopover();
      return;
    }

    state.popoverOpen = true;
    const screenRes = getClientFullscreenResolution();

    const pop = document.createElement('div');
    pop.id = 'aiupscale-rt-popover';
    pop.className = 'aiu-rt-popover';
    pop.setAttribute('role', 'dialog');
    pop.setAttribute('aria-label', 'Real-Time AI Upscaling Options');
    pop.innerHTML = `
      <div class="aiu-rt-header">
        <div class="aiu-rt-title-wrap">
          <h4 class="aiu-rt-title">Real-Time AI Upscale</h4>
          <span class="aiu-rt-pill" id="aiu-rt-state-pill">Checking…</span>
          <span class="aiu-rt-pill is-client" id="aiu-rt-client-pill" style="display:none;"></span>
        </div>
        <button type="button" class="aiu-btn" id="aiu-rt-close" style="padding:4px 9px;">✕</button>
      </div>
      <div class="aiu-rt-body">
        <div class="aiu-rt-meta">
          <span id="aiu-rt-item-name">Detecting playing media…</span>
          <span id="aiu-rt-source-res"></span>
        </div>
        <div class="aiu-rt-status-box" id="aiu-rt-rec-box">Analyzing metadata &amp; GPU real-time benchmarks…</div>
        <div class="aiu-rt-timeline" id="aiu-rt-timeline" style="display:none;">
          <div class="aiu-rt-timeline-header">
            <span>Movie Timeline</span>
            <span id="aiu-rt-timeline-clock">0:00 / 0:00</span>
          </div>
          <div class="aiu-rt-timeline-controls">
            <input id="aiu-rt-timeline-slider" type="range" min="0" max="100" value="0" aria-label="Seek real movie timestamp" />
            <button type="button" class="aiu-btn" id="aiu-rt-timeline-jump" style="padding:5px 10px;">Jump</button>
          </div>
        </div>
        <div class="aiu-grid-2">
          <div class="aiu-field">
            <label for="aiu-rt-res">Target Resolution</label>
            <select id="aiu-rt-res">
              <option value="auto">Auto (Display: ${screenRes.width}×${screenRes.height})</option>
              <option value="720">720p (HD)</option>
              <option value="1080">1080p (Full HD)</option>
              <option value="1440">1440p (QHD)</option>
              <option value="2160">4K UHD (2160p)</option>
            </select>
          </div>
          <div class="aiu-field">
            <label for="aiu-rt-precision">Precision</label>
            <select id="aiu-rt-precision">
              <option value="auto">Auto (Recommended)</option>
              <option value="fp16">FP16 (Tensor Cores)</option>
              <option value="fp32">FP32 (Pascal / Exact)</option>
            </select>
          </div>
        </div>
        <div class="aiu-field">
          <label for="aiu-rt-model">Real-Time AI Model</label>
          <select id="aiu-rt-model">
            <option value="auto">Auto (Recommended)</option>
          </select>
        </div>
        <div class="aiu-grid-2">
          <div class="aiu-field">
            <label for="aiu-rt-codec">Stream Encoder</label>
            <select id="aiu-rt-codec">
              <option value="">Server Default</option>
              <option value="h264_nvenc">H.264 NVENC (broadest support)</option>
              <option value="hevc_nvenc">HEVC NVENC (high quality · ideal for JMP)</option>
              <option value="av1_nvenc">AV1 NVENC (RTX 40/50 · Ada+)</option>
            </select>
          </div>
          <div class="aiu-field">
            <label for="aiu-rt-deinterlace">Deinterlace</label>
            <select id="aiu-rt-deinterlace">
              <option value="auto">Auto (DVD / Broadcast)</option>
              <option value="off">Off</option>
              <option value="bwdif">BWDIF / YADIF CUDA</option>
              <option value="ivtc">IVTC (29.97 → 23.976)</option>
            </select>
          </div>
        </div>
        <div class="aiu-field">
          <label for="aiu-rt-dedup">Frame Upscaling (Cut Animation Buffering)</label>
          <select id="aiu-rt-dedup">
            <option value="auto">Auto (Server Default / Smart Dedup)</option>
            <option value="anime_aggressive">Anime Aggressive Dedup (Skip near-duplicates)</option>
            <option value="every_2nd">Partial: Every 2nd Frame (12 fps AI · ~2× faster)</option>
            <option value="every_3rd">Partial: Every 3rd Frame (8 fps AI · ~3× faster)</option>
            <option value="off">All Frames (No skipping)</option>
          </select>
        </div>
      </div>
      <div class="aiu-rt-footer">
        <button type="button" class="aiu-btn aiu-btn-danger" id="aiu-rt-disable" style="display:none;">Disable (Original)</button>
        <button type="button" class="aiu-btn aiu-btn-primary" id="aiu-rt-apply" disabled>Enable Real-Time Upscale</button>
      </div>`;

    // Prevent clicks/keys inside the popover from toggling Jellyfin playback or closing the OSD.
    ['click', 'mousedown', 'pointerdown', 'touchstart'].forEach((ev) => {
      pop.addEventListener(ev, (e) => e.stopPropagation());
    });
    pop.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Escape') closeRealtimePopover();
    });

    document.body.appendChild(pop);
    pop.querySelector('#aiu-rt-close').addEventListener('click', closeRealtimePopover);

    // Restore last chosen preferences in the dropdowns.
    pop.querySelector('#aiu-rt-res').value = state.lastOptions.res || 'auto';
    pop.querySelector('#aiu-rt-codec').value = state.lastOptions.codec || '';
    pop.querySelector('#aiu-rt-precision').value = state.lastOptions.precision || 'auto';
    pop.querySelector('#aiu-rt-deinterlace').value = state.lastOptions.deinterlace || 'auto';
    pop.querySelector('#aiu-rt-dedup').value = state.lastOptions.dedupMode || 'auto';

    // Load live playback session + models + real-time recommendation.
    const playback = await fetchCurrentPlaybackState();
    const itemId =
      (playback && playback.HasActivePlayback && playback.ItemId) ||
      extractItemIdFromVideoSrc() ||
      extractItemIdFromUrl();

    const statePill = pop.querySelector('#aiu-rt-state-pill');
    const clientPill = pop.querySelector('#aiu-rt-client-pill');
    const itemNameEl = pop.querySelector('#aiu-rt-item-name');
    const sourceResEl = pop.querySelector('#aiu-rt-source-res');
    const recBox = pop.querySelector('#aiu-rt-rec-box');
    const modelSelect = pop.querySelector('#aiu-rt-model');
    const applyBtn = pop.querySelector('#aiu-rt-apply');
    const disableBtn = pop.querySelector('#aiu-rt-disable');

    const active = isRealtimeActiveNow();
    if (statePill) {
      statePill.textContent = active ? 'Active' : 'Off';
      statePill.classList.toggle('is-active', active);
    }

    const clientName = (playback && playback.Client) || (isJellyfinMediaPlayer() ? 'Jellyfin Media Player' : 'Jellyfin Web');
    if (clientPill && clientName) {
      clientPill.textContent = clientName;
      clientPill.style.display = 'inline-flex';
    }

    if (!itemId) {
      itemNameEl.textContent = 'No active playback detected';
      recBox.textContent = 'Start playing a video to enable real-time NVIDIA AI upscaling.';
      return;
    }

    itemNameEl.textContent = (playback && playback.ItemName) || 'Active Video';
    if (playback && playback.SourceWidth > 0 && playback.SourceHeight > 0) {
      sourceResEl.textContent = `Source: ${playback.SourceWidth}×${playback.SourceHeight}`;
    }

    if (active) {
      const rt = state.inPlaceSession || (playback && playback.ActiveRealtimeSession);
      applyBtn.textContent = 'Apply Options';
      disableBtn.style.display = 'inline-block';
      recBox.classList.add('is-active');
      if (rt) {
        const w = rt.OutputWidth || rt.outputWidth;
        const h = rt.OutputHeight || rt.outputHeight;
        const m = rt.ModelId || rt.modelId;
        const c = (rt.Codec || rt.codec) ? ` · ${rt.Codec || rt.codec}` : '';
        const modeLabel = state.inPlaceSession
          ? (state.inPlaceSession.isOverlay ? 'Seamless Overlay (No New Stream)' : 'In-Place (No Reload)')
          : 'Session Stream';
        const absTicks = getResolvedAbsoluteMovieTicks(playback);
        const totalTicks = (playback && playback.RunTimeTicks) ||
          (state.inPlaceSession && state.inPlaceSession.totalDurationSeconds > 0
            ? Math.round(state.inPlaceSession.totalDurationSeconds * 10000000)
            : 0);
        const timeInfo = absTicks > 0
          ? `<br><span style="opacity:0.85;">Movie position: ${escapeHtml(formatTicksClock(absTicks))}${totalTicks > 0 ? ` / ${escapeHtml(formatTicksClock(totalTicks))}` : ''}</span>`
          : '';
        recBox.innerHTML = `<strong>Active (${escapeHtml(modeLabel)}):</strong> ${escapeHtml(m)} → ${escapeHtml(w)}×${escapeHtml(h)}${escapeHtml(c)}${timeInfo}`;
        if (h && ['720', '1080', '1440', '2160'].includes(String(h))) {
          pop.querySelector('#aiu-rt-res').value = String(h);
        }
        if (rt.Codec || rt.codec) {
          pop.querySelector('#aiu-rt-codec').value = rt.Codec || rt.codec;
        }
        if (rt.Precision || rt.precision) {
          pop.querySelector('#aiu-rt-precision').value = rt.Precision || rt.precision;
        }
        if (rt.DedupMode || rt.dedupMode) {
          const dm = rt.DedupMode || rt.dedupMode;
          const dmSel = pop.querySelector('#aiu-rt-dedup');
          if (dmSel && Array.from(dmSel.options).some((o) => o.value === dm)) {
            dmSel.value = dm;
          }
        }

        // For session-switched streams (e.g. JMP / mpv) where the player's own scrubber starts at 0:00,
        // expose a direct Movie Timeline scrubber in the popover that preserves the full movie timeline.
        const timelineBox = pop.querySelector('#aiu-rt-timeline');
        const timelineSlider = pop.querySelector('#aiu-rt-timeline-slider');
        const timelineClock = pop.querySelector('#aiu-rt-timeline-clock');
        const timelineJump = pop.querySelector('#aiu-rt-timeline-jump');
        if (!state.inPlaceSession && totalTicks > 0 && timelineBox && timelineSlider && timelineClock && timelineJump) {
          const totalSec = Math.max(1, Math.floor(totalTicks / 10000000));
          const curSec = Math.min(totalSec, Math.max(0, Math.floor(absTicks / 10000000)));
          timelineSlider.max = String(totalSec);
          timelineSlider.value = String(curSec);
          timelineClock.textContent = `${formatTicksClock(curSec * 10000000)} / ${formatTicksClock(totalTicks)}`;
          timelineBox.style.display = 'flex';
          timelineSlider.addEventListener('input', () => {
            const targetSec = parseInt(timelineSlider.value, 10) || 0;
            timelineClock.textContent = `${formatTicksClock(targetSec * 10000000)} / ${formatTicksClock(totalTicks)}`;
          });
          timelineJump.addEventListener('click', () => {
            const targetSec = parseInt(timelineSlider.value, 10) || 0;
            applyRealtimeOptions(
              itemId,
              pop.querySelector('#aiu-rt-res').value,
              modelSelect.value,
              pop.querySelector('#aiu-rt-codec').value,
              pop.querySelector('#aiu-rt-precision').value,
              pop.querySelector('#aiu-rt-deinterlace').value,
              pop.querySelector('#aiu-rt-dedup').value,
              targetSec * 10000000
            );
          });
        }
      }
    }

    applyBtn.disabled = false;

    try {
      const [rec, models] = await Promise.all([
        apiJson(`AIUpscale/Recommend/${encodeURIComponent(itemId)}?mode=realtime`).catch(() => null),
        apiJson('AIUpscale/Models').catch(() => []),
      ]);

      if (rec && !active) {
        recBox.innerHTML = `<strong>Recommended:</strong> ${escapeHtml(rec.Explanation || rec.RecommendedModelName)}`;
      }

      const sortedModels = (models || []).slice().sort((a, b) => {
        const score = (x) =>
          (x.engine_ready ? 40 : 0) +
          (x.installed || (x.spec && x.spec.builtin) ? 20 : 0) +
          (x.spec && x.spec.speed_tier === 'realtime' ? 10 : 0);
        return score(b) - score(a);
      });

      sortedModels.forEach((m) => {
        if (!m.spec) return;
        const opt = document.createElement('option');
        opt.value = m.spec.id;
        const tags = [];
        if (m.spec.speed_tier === 'realtime') tags.push('Real-time');
        if (m.engine_ready) tags.push('TRT Ready');
        else if (!m.installed && !m.spec.builtin) tags.push('Not Installed');
        if (rec && m.spec.id === rec.RecommendedModelId) tags.push('★ Recommended');
        const suffix = tags.length ? ` [${tags.join(' · ')}]` : '';
        opt.textContent = `${m.spec.name} (${m.spec.scale}x)${suffix}`;
        if (!m.installed && !m.spec.builtin) {
          opt.disabled = true;
        }
        modelSelect.appendChild(opt);
      });

      const activeModel =
        (playback && playback.ActiveRealtimeSession && playback.ActiveRealtimeSession.ModelId) ||
        state.lastOptions.modelId ||
        'auto';
      if (Array.from(modelSelect.options).some((o) => o.value === activeModel && !o.disabled)) {
        modelSelect.value = activeModel;
      }
    } catch (err) {
      if (!active) {
        recBox.textContent = `Could not fetch model catalog: ${err.message}`;
      }
    }

    applyBtn.addEventListener('click', () => {
      applyRealtimeOptions(
        itemId,
        pop.querySelector('#aiu-rt-res').value,
        modelSelect.value,
        pop.querySelector('#aiu-rt-codec').value,
        pop.querySelector('#aiu-rt-precision').value,
        pop.querySelector('#aiu-rt-deinterlace').value,
        pop.querySelector('#aiu-rt-dedup').value
      );
    });

    disableBtn.addEventListener('click', () => disableRealtimeUpscale(itemId));
  }

  function injectOsdToggleButton() {
    const osdBar =
      document.querySelector('.videoOsdBottom .buttons.focuscontainer-x') ||
      document.querySelector('.videoOsdBottom .buttons') ||
      document.querySelector('.osdControls .buttons');

    if (!osdBar) {
      // If playback ended and OSD left the DOM, close any open popover cleanly.
      if (state.popoverOpen && !document.querySelector('#videoOsdPage')) {
        closeRealtimePopover();
      }
      return;
    }

    if (document.querySelector('#aiupscale-osd-toggle')) return;

    const btn = document.createElement('button');
    btn.id = 'aiupscale-osd-toggle';
    btn.type = 'button';
    btn.className = 'aiu-osd-btn autoSize';
    btn.innerHTML = '<span class="aiu-osd-dot"></span><span class="aiu-osd-label">AI Upscale</span>';
    btn.title = 'Real-Time NVIDIA AI Upscaling Options';
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      openRealtimeOptionsPopover();
    });

    // Place cleanly right before Jellyfin's Settings gear button when present.
    const settingsBtn = osdBar.querySelector('.btnVideoOsdSettings');
    if (settingsBtn && settingsBtn.parentElement === osdBar) {
      osdBar.insertBefore(btn, settingsBtn);
    } else {
      osdBar.appendChild(btn);
    }

    updateOsdButtonState();
    fetchCurrentPlaybackState();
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
                <option value="2">Replace original (archive old to trash)</option>
              </select>
            </div>
          </div>
          <div class="aiu-grid-2">
            <div class="aiu-field">
              <label for="aiu-deinterlace">Deinterlace / IVTC Pre-Filter</label>
              <select id="aiu-deinterlace">
                <option value="auto">Auto (detect interlaced DVD/broadcast)</option>
                <option value="off">Off</option>
                <option value="bwdif">BWDIF / YADIF CUDA</option>
                <option value="ivtc">IVTC (29.97i → 23.976p)</option>
              </select>
            </div>
            <div class="aiu-field">
              <label for="aiu-bitdepth">Output Bit Depth / HDR10</label>
              <select id="aiu-bitdepth">
                <option value="auto">Auto (preserve 10-bit / HDR10)</option>
                <option value="8">8-bit</option>
                <option value="10">10-bit (Main10)</option>
              </select>
            </div>
          </div>
          <div class="aiu-preview-panel">
            <div class="aiu-preview-controls">
              <div class="aiu-field" style="flex:0 0 130px;">
                <label for="aiu-preview-ts">Timestamp (sec)</label>
                <input id="aiu-preview-ts" type="number" min="0" step="5" value="30" />
              </div>
              <button type="button" class="aiu-btn" id="aiu-preview-btn">Preview Before / After</button>
              <span class="aiu-preview-meta" id="aiu-preview-meta">Compare original vs AI frame before queueing</span>
            </div>
            <div id="aiu-preview-stage-wrap" style="display:none;">
              <div class="aiu-wipe-stage">
                <img id="aiu-preview-orig" class="aiu-wipe-img" alt="Original frame" />
                <img id="aiu-preview-up" class="aiu-wipe-overlay" alt="Upscaled frame" />
                <div id="aiu-preview-divider" class="aiu-wipe-divider"></div>
                <span class="aiu-wipe-badge is-left">Original</span>
                <span class="aiu-wipe-badge is-right">AI Upscaled</span>
              </div>
              <input id="aiu-preview-slider" class="aiu-wipe-slider" type="range" min="0" max="100" value="50" aria-label="Before and after split slider" />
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
    const previewBtn = backdrop.querySelector('#aiu-preview-btn');
    const previewMeta = backdrop.querySelector('#aiu-preview-meta');
    const previewWrap = backdrop.querySelector('#aiu-preview-stage-wrap');
    const previewOrig = backdrop.querySelector('#aiu-preview-orig');
    const previewUp = backdrop.querySelector('#aiu-preview-up');
    const previewDivider = backdrop.querySelector('#aiu-preview-divider');
    const previewSlider = backdrop.querySelector('#aiu-preview-slider');

    const updateWipe = (pct) => {
      const clamped = Math.max(0, Math.min(100, Number(pct)));
      previewUp.style.clipPath = `inset(0 0 0 ${clamped}%)`;
      previewDivider.style.left = `${clamped}%`;
    };
    previewSlider.addEventListener('input', (e) => updateWipe(e.target.value));

    previewBtn.addEventListener('click', async () => {
      previewBtn.disabled = true;
      previewBtn.textContent = 'Rendering preview…';
      previewMeta.textContent = 'Running single-frame inference on worker…';
      try {
        const res = await apiJson('AIUpscale/Preview', {
          method: 'POST',
          body: JSON.stringify({
            ItemId: itemId,
            ModelId: modelSelect.value || 'auto',
            TimestampSeconds: Math.max(0, parseFloat(backdrop.querySelector('#aiu-preview-ts').value) || 30),
            TargetHeight: parseInt(backdrop.querySelector('#aiu-res').value, 10) || 1080,
            Deinterlace: backdrop.querySelector('#aiu-deinterlace').value || 'auto',
            Format: 'png',
          }),
        });
        const mime = res.mime_type || 'image/png';
        previewOrig.src = `data:${mime};base64,${res.original_base64}`;
        previewUp.src = `data:${mime};base64,${res.upscaled_base64}`;
        previewWrap.style.display = 'block';
        previewSlider.value = '50';
        updateWipe(50);
        previewMeta.textContent = `${res.model_id} · ${res.source_width}×${res.source_height} → ${res.output_width}×${res.output_height} (${res.inference_ms} ms)`;
      } catch (err) {
        previewMeta.textContent = `Preview failed: ${err.message}`;
      } finally {
        previewBtn.disabled = false;
        previewBtn.textContent = 'Preview Before / After';
      }
    });

    try {
      const [rec, models] = await Promise.all([
        apiJson(`AIUpscale/Recommend/${encodeURIComponent(itemId)}?mode=preupscale`),
        apiJson('AIUpscale/Models').catch(() => []),
      ]);

      recBox.innerHTML = `<strong>Recommendation:</strong> ${escapeHtml(rec.Explanation || rec.RecommendedModelName)}`;

      (models || []).forEach((m) => {
        if (!m.spec) return;
        const opt = document.createElement('option');
        opt.value = m.spec.id;
        const suffix = m.installed || m.spec.builtin ? '' : ' [Not Installed]';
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
        Deinterlace: backdrop.querySelector('#aiu-deinterlace').value || 'auto',
        BitDepth: backdrop.querySelector('#aiu-bitdepth').value || 'auto',
        BypassScheduleWindow: true,
      };
      try {
        await apiJson('AIUpscale/Jobs', {
          method: 'POST',
          body: JSON.stringify(payload),
        });
        closeModal();
        showToast('Pre-upscale job queued (crash-safe chunk caching enabled).', 5000);
        state.queueHidden = false;
        saveQueueHiddenPreference(false);
        state.queueExpanded = true;
        state.emptyQueuePolls = 0;
        scheduleQueuePoll(0);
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
        if (sel.parentElement) sel.parentElement.appendChild(badge);
      }
    });
  }

  function isElementVisible(el) {
    if (!el || !el.isConnected) return false;
    if (el.classList && el.classList.contains('hide')) return false;
    if (typeof el.closest === 'function' && el.closest('.hide')) return false;
    if (el.hidden) return false;
    const style = window.getComputedStyle ? window.getComputedStyle(el) : el.style;
    if (style && (style.display === 'none' || style.visibility === 'hidden')) return false;
    return true;
  }

  function isJellyfinPlayerViewActive() {
    if (document.fullscreenElement || document.webkitFullscreenElement) return true;

    const hash = window.location.hash || '';
    if (/^#?!\/(?:video|nowplaying)(?:[/?#]|$)/i.test(hash)) return true;

    const playbackSelectors = [
      '#videoOsdPage',
      '.videoPlayerContainer',
      '.htmlvideoplayer',
      '.videoOsdBottom',
      '#nowPlayingPage',
    ];
    for (const sel of playbackSelectors) {
      if (isElementVisible(document.querySelector(sel))) {
        return true;
      }
    }

    const videos = document.querySelectorAll('video');
    for (const v of videos) {
      if (v.classList && (v.classList.contains('aiu-overlay-video') || v.classList.contains('backdropVideo'))) continue;
      if (typeof v.closest === 'function' && v.closest('.backdropContainer')) continue;
      if (isElementVisible(v) && (v.currentSrc || v.src || v.readyState > 0)) {
        return true;
      }
    }

    return false;
  }

  function isMediaPlaybackActive() {
    return Boolean(state.inPlaceSession) || isJellyfinPlayerViewActive();
  }

  function removeQueueWidgets() {
    const drawer = document.querySelector('#aiupscale-queue-drawer');
    if (drawer) drawer.remove();
    const restoreBtn = document.querySelector('#aiupscale-queue-restore');
    if (restoreBtn) restoreBtn.remove();
  }

  function renderQueueWidget() {
    const active = state.activeJobs || [];
    if (active.length === 0 || isMediaPlaybackActive()) {
      removeQueueWidgets();
      return;
    }

    if (state.queueHidden) {
      const drawer = document.querySelector('#aiupscale-queue-drawer');
      if (drawer) drawer.remove();

      let restoreBtn = document.querySelector('#aiupscale-queue-restore');
      if (!restoreBtn) {
        restoreBtn = document.createElement('button');
        restoreBtn.id = 'aiupscale-queue-restore';
        restoreBtn.type = 'button';
        restoreBtn.className = 'aiu-queue-restore-btn';
        restoreBtn.title = 'Show AI Upscale Queue widget';
        restoreBtn.setAttribute('aria-label', 'Show AI Upscale Queue widget');
        restoreBtn.addEventListener('click', () => {
          state.queueHidden = false;
          saveQueueHiddenPreference(false);
          renderQueueWidget();
          scheduleQueuePoll(0);
        });
        document.body.appendChild(restoreBtn);
      }
      restoreBtn.innerHTML = `<span class="aiu-queue-restore-dot"></span><span>AI Queue (${active.length})</span>`;
      return;
    }

    const restoreBtn = document.querySelector('#aiupscale-queue-restore');
    if (restoreBtn) restoreBtn.remove();

    let drawer = document.querySelector('#aiupscale-queue-drawer');
    if (!drawer) {
      drawer = document.createElement('div');
      drawer.id = 'aiupscale-queue-drawer';
      drawer.className = 'aiu-queue-drawer';
      document.body.appendChild(drawer);
    }

    const failedCount = active.filter((j) => j.State === 'Failed').length;
    const clearFailedBtnHtml = failedCount > 0
      ? `<div style="margin-top:8px;text-align:right;"><button type="button" class="aiu-btn aiu-btn-danger" id="aiu-queue-clear-failed" style="padding:4px 10px;font-size:12px;">Clear Failed (${failedCount})</button></div>`
      : '';

    const itemsHtml = state.queueExpanded
      ? `<div class="aiu-queue-list">${active
          .map((j) => {
            const fpsVal = Number(j.AvgFps || 0);
            const isRunning = ['Processing', 'Analyzing', 'Muxing', 'Finalizing'].includes(j.State);
            const fpsBadge = fpsVal > 0
              ? `${fpsVal.toFixed(1)} FPS`
              : (isRunning ? '0.0 FPS' : '—');
            const etaPart = isRunning && Number(j.EtaSeconds || 0) > 0
              ? ` · ETA ${Math.ceil(j.EtaSeconds / 60)}m`
              : '';
            return `
          <div>
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
              <span><strong>${escapeHtml(j.ItemName)}</strong> (${escapeHtml(j.TargetHeight)}p)</span>
              <span style="font-family:monospace;font-weight:700;font-size:11px;color:#66d2f7;white-space:nowrap;">${escapeHtml(fpsBadge)}</span>
            </div>
            <div class="aiu-progress-track">
              <div class="aiu-progress-fill" style="width:${Math.min(100, j.ProgressPercent || 0)}%"></div>
            </div>
            <div>${escapeHtml(j.State)} · ${(j.ProgressPercent || 0).toFixed(1)}% (${escapeHtml(j.CompletedChunks)}/${escapeHtml(j.TotalChunks)} chunks)${escapeHtml(etaPart)}</div>
          </div>`;
          })
          .join('')}${clearFailedBtnHtml}</div>`
      : '';

    drawer.innerHTML = `
      <div class="aiu-queue-header" id="aiu-queue-toggle">
        <span>AI Upscale Queue (${active.length} active)</span>
        <span class="aiu-queue-header-actions">
          <button type="button" class="aiu-queue-icon-btn" id="aiu-queue-expand-btn" title="${state.queueExpanded ? 'Collapse queue' : 'Expand queue'}" aria-label="${state.queueExpanded ? 'Collapse queue' : 'Expand queue'}">${state.queueExpanded ? '▾' : '▴'}</button>
          <button type="button" class="aiu-queue-icon-btn" id="aiu-queue-hide-btn" title="Hide AI Upscale Queue widget" aria-label="Hide AI Upscale Queue widget">✕</button>
        </span>
      </div>
      ${itemsHtml}`;

    drawer.querySelector('#aiu-queue-toggle').addEventListener('click', () => {
      state.queueExpanded = !state.queueExpanded;
      renderQueueWidget();
    });

    const hideBtn = drawer.querySelector('#aiu-queue-hide-btn');
    if (hideBtn) {
      hideBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        state.queueHidden = true;
        saveQueueHiddenPreference(true);
        renderQueueWidget();
      });
    }

    const clearFailedBtn = drawer.querySelector('#aiu-queue-clear-failed');
    if (clearFailedBtn) {
      clearFailedBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        clearFailedBtn.disabled = true;
        try {
          await apiJson('AIUpscale/Jobs/Clear', { method: 'DELETE' });
          await refreshQueueDrawer();
        } catch (err) {
          showToast(`Failed to clear queue: ${err.message}`, 5000);
          clearFailedBtn.disabled = false;
        }
      });
    }
  }

  function syncQueueWidgetVisibility() {
    const inPlayback = isMediaPlaybackActive();
    if (inPlayback) {
      if (state.queuePollTimer) {
        window.clearTimeout(state.queuePollTimer);
        state.queuePollTimer = null;
      }
      removeQueueWidgets();
      state.wasInPlayback = true;
      return;
    }

    if (state.wasInPlayback) {
      state.wasInPlayback = false;
      renderQueueWidget();
      state.emptyQueuePolls = 0;
      scheduleQueuePoll(500);
    } else if ((state.activeJobs || []).length > 0) {
      const hasDrawer = Boolean(document.querySelector('#aiupscale-queue-drawer'));
      const hasRestore = Boolean(document.querySelector('#aiupscale-queue-restore'));
      if ((!state.queueHidden && !hasDrawer) || (state.queueHidden && !hasRestore)) {
        renderQueueWidget();
      }
    }
  }

  function scheduleQueuePoll(delayMs) {
    if (state.queuePollTimer) {
      window.clearTimeout(state.queuePollTimer);
      state.queuePollTimer = null;
    }
    if (document.hidden || isMediaPlaybackActive() || delayMs === null || delayMs === undefined) {
      return;
    }
    state.queuePollTimer = window.setTimeout(async () => {
      state.queuePollTimer = null;
      await refreshQueueDrawer();
    }, Math.max(0, delayMs));
  }

  async function refreshQueueDrawer() {
    if (document.hidden || !getApiClient()) return;
    if (isMediaPlaybackActive()) {
      removeQueueWidgets();
      state.wasInPlayback = true;
      return;
    }

    let jobs = [];
    try {
      jobs = await apiJson('AIUpscale/Jobs');
    } catch (_) {
      state.emptyQueuePolls = (state.emptyQueuePolls || 0) + 1;
      if (state.emptyQueuePolls < 3) {
        scheduleQueuePoll(30000);
      }
      return;
    }

    const active = (jobs || []).filter(
      (j) => j.State !== 'Completed' && j.State !== 'Cancelled'
    );
    state.activeJobs = active;

    if (active.length === 0) {
      removeQueueWidgets();
      state.emptyQueuePolls = (state.emptyQueuePolls || 0) + 1;
      // Back off when idle (30s -> 60s -> pause until modal enqueue or visibility change).
      if (state.emptyQueuePolls === 1) {
        scheduleQueuePoll(30000);
      } else if (state.emptyQueuePolls === 2) {
        scheduleQueuePoll(60000);
      }
      return;
    }

    state.emptyQueuePolls = 0;
    renderQueueWidget();
    scheduleQueuePoll(8000);
  }

  function scanDom() {
    if (state.inPlaceSession) {
      const active = state.inPlaceSession;
      if (active.videoEl && !active.videoEl.isConnected) {
        const replacementVideo = getOriginalVideoElement();
        if (active.isOverlay && active.player && replacementVideo && isJellyfinPlayerViewActive()) {
          // Jellyfin recreated the <video> node (e.g. during an audio track switch): rebind seamlessly!
          active.videoMissingSince = 0;
          active.videoEl = replacementVideo;
          active.player.rebindOriginalVideo(replacementVideo);
        } else if (active.isOverlay && isJellyfinPlayerViewActive()) {
          // During language switches Jellyfin briefly detaches <video> while awaiting PlaybackInfo;
          // wait up to 5s for the replacement <video> before tearing down the overlay session.
          const now = Date.now();
          if (!active.videoMissingSince) {
            active.videoMissingSince = now;
          }
          if (now - active.videoMissingSince > 5000) {
            stopInPlaceSession(false);
          } else {
            scheduleScanDom();
          }
        } else {
          stopInPlaceSession(false);
        }
      } else {
        if (active.videoMissingSince) {
          active.videoMissingSince = 0;
        }
        if (active.isOverlay && !isJellyfinPlayerViewActive()) {
          stopInPlaceSession(false);
        }
      }
    }
    injectOsdToggleButton();
    syncQueueWidgetVisibility();
    if (!document.querySelector('#aiupscale-osd-toggle')) {
      injectItemUpscaleButton();
      decorateAiVersionBadges();
    }
  }

  let domScanTimer = null;
  function scheduleScanDom() {
    if (domScanTimer !== null) return;
    domScanTimer = window.setTimeout(() => {
      domScanTimer = null;
      scanDom();
    }, 250);
  }

  document.addEventListener('click', (e) => {
    if (!state.popoverOpen) return;
    const pop = document.querySelector('#aiupscale-rt-popover');
    const toggle = document.querySelector('#aiupscale-osd-toggle');
    if (pop && !pop.contains(e.target) && (!toggle || !toggle.contains(e.target))) {
      closeRealtimePopover();
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (state.queuePollTimer) {
        window.clearTimeout(state.queuePollTimer);
        state.queuePollTimer = null;
      }
    } else {
      state.emptyQueuePolls = 0;
      scheduleQueuePoll(1000);
    }
  });

  window.addEventListener('hashchange', syncQueueWidgetVisibility);
  window.addEventListener('popstate', syncQueueWidgetVisibility);
  document.addEventListener('fullscreenchange', syncQueueWidgetVisibility);
  document.addEventListener('webkitfullscreenchange', syncQueueWidgetVisibility);

  const observer = new MutationObserver(() => scheduleScanDom());
  observer.observe(document.documentElement, { childList: true, subtree: true });

  window.addEventListener('beforeunload', () => {
    if (state.inPlaceSession) {
      stopInPlaceSession(false, true);
    }
  });

  installPlaybackNetworkObserver();
  state.emptyQueuePolls = 0;
  scheduleQueuePoll(2000);
  state.playbackPollTimer = window.setInterval(() => {
    if (
      !document.hidden &&
      document.querySelector('#aiupscale-osd-toggle') &&
      (isRealtimeActiveNow() || state.popoverOpen)
    ) {
      fetchCurrentPlaybackState();
    }
  }, 15000);
  scanDom();
})();
