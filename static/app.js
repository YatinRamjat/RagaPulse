/* RagaPulse Interactive HTML5 Canvas + Web Audio DSP Workstation */

const state = {
  tracks: [],
  currentTrack: null,
  analysisData: null,
  filterData: null,
  filterMode: "raw",
  cutoffHz: 800,
  highCutoffHz: 4000,
  peaksDb: new Array(64).fill(-85),
  audioCtx: null,
  analyser: null,
  biquad: null,
  gainNode: null,
  sourceNode: null,
  animId: null,
  specCacheCanvas: null,
  specCacheTrack: null,
  specCacheSizeKey: null,
  loadSeq: 0,
};

const els = {
  trackList: document.getElementById("trackList"),
  trackCount: document.getElementById("trackCount"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  audio: document.getElementById("audioPlayer"),
  playBtn: document.getElementById("playBtn"),
  playIcon: document.getElementById("playIcon"),
  playLabel: document.getElementById("playLabel"),
  currentTime: document.getElementById("currentTime"),
  totalTime: document.getElementById("totalTime"),
  volumeSlider: document.getElementById("volumeSlider"),
  statusPill: document.getElementById("statusPill"),
  fftModeBadge: document.getElementById("fftModeBadge"),
  specHover: document.getElementById("specHover"),
  waveformCanvas: document.getElementById("waveformCanvas"),
  fftCanvas: document.getElementById("fftCanvas"),
  spectrogramCanvas: document.getElementById("spectrogramCanvas"),
  radarCanvas: document.getElementById("radarCanvas"),
  filterCanvas: document.getElementById("filterCanvas"),
  bandMeters: document.getElementById("bandMeters"),
  filterPills: document.getElementById("filterPills"),
  cutoffSlider: document.getElementById("cutoffSlider"),
  cutoffLabel: document.getElementById("cutoffLabel"),
  highCutoffWrap: document.getElementById("highCutoffWrap"),
  highCutoffSlider: document.getElementById("highCutoffSlider"),
  highCutoffLabel: document.getElementById("highCutoffLabel"),
};

function fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function sizeCanvas(canvas) {
  const wrapper = canvas.parentElement;
  const w = Math.max(120, Math.floor(wrapper ? wrapper.clientWidth : canvas.clientWidth || 300));
  const h = Math.max(80, Math.floor(wrapper ? wrapper.clientHeight : canvas.clientHeight || 220));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.floor(w * dpr);
  const targetH = Math.floor(h * dpr);

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function paintCanvasBg(ctx, w, h) {
  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, w, h);
}

function downsamplePeaks(arr, targetCount) {
  if (!Array.isArray(arr) || arr.length === 0 || targetCount <= 0) return [];
  if (arr.length <= targetCount) {
    return arr.map((v) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0));
  }
  const out = new Array(targetCount);
  const step = arr.length / targetCount;
  for (let i = 0; i < targetCount; i++) {
    const start = Math.floor(i * step);
    const end = Math.min(arr.length, Math.max(start + 1, Math.floor((i + 1) * step)));
    let maxVal = 0;
    for (let j = start; j < end; j++) {
      const val = arr[j];
      if (Number.isFinite(val) && val > maxVal) maxVal = val;
    }
    out[i] = Math.max(0, Math.min(1, maxVal));
  }
  return out;
}

function initWebAudio() {
  if (state.audioCtx) return;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const ctx = new AudioCtx();
  const source = ctx.createMediaElementSource(els.audio);
  const biquad = ctx.createBiquadFilter();
  const analyser = ctx.createAnalyser();
  const gain = ctx.createGain();

  analyser.fftSize = 4096;
  analyser.smoothingTimeConstant = 0.78;
  gain.gain.value = parseFloat(els.volumeSlider.value);

  source.connect(biquad);
  biquad.connect(analyser);
  analyser.connect(gain);
  gain.connect(ctx.destination);

  state.audioCtx = ctx;
  state.sourceNode = source;
  state.biquad = biquad;
  state.analyser = analyser;
  state.gainNode = gain;
  syncWebAudioFilter();
}

function syncWebAudioFilter() {
  if (!state.biquad || !state.audioCtx) return;
  const b = state.biquad;
  if (state.filterMode === "raw") {
    b.type = "allpass";
    b.frequency.value = 1000;
  } else if (state.filterMode === "lowpass") {
    b.type = "lowpass";
    b.frequency.value = state.cutoffHz;
    b.Q.value = 0.707;
  } else if (state.filterMode === "highpass") {
    b.type = "highpass";
    b.frequency.value = state.cutoffHz;
    b.Q.value = 0.707;
  } else if (state.filterMode === "bandpass") {
    b.type = "bandpass";
    const center = Math.sqrt(state.cutoffHz * Math.max(state.highCutoffHz, state.cutoffHz + 50));
    const bw = Math.max(50, state.highCutoffHz - state.cutoffHz);
    b.frequency.value = center;
    b.Q.value = Math.max(0.4, center / bw);
  }
}

async function fetchTracks() {
  const res = await fetch("/api/tracks");
  const data = await res.json();
  state.tracks = data.tracks || [];
  els.trackCount.textContent = String(state.tracks.length);
  renderTrackList();
  if (state.tracks.length > 0 && !state.currentTrack) {
    await selectTrack(state.tracks[0].filename);
  }
}

function renderTrackList() {
  els.trackList.innerHTML = "";
  for (const t of state.tracks) {
    const li = document.createElement("li");
    li.className = "track-item" + (t.filename === state.currentTrack ? " active" : "");
    li.innerHTML = `
      <span class="track-name" title="${t.filename}">${t.filename}</span>
      <span class="track-tag">${t.format}</span>
    `;
    li.addEventListener("click", () => selectTrack(t.filename));
    els.trackList.appendChild(li);
  }
}

async function selectTrack(filename) {
  const seq = ++state.loadSeq;
  state.currentTrack = filename;
  state.peaksDb.fill(-85);
  state.specCacheCanvas = null;
  state.specCacheTrack = null;
  state.specCacheSizeKey = null;
  renderTrackList();

  els.audio.pause();
  els.audio.src = `/api/audio/${encodeURIComponent(filename)}`;
  els.playBtn.disabled = false;
  els.playIcon.textContent = "▶";
  els.playLabel.textContent = "Play";
  els.statusPill.textContent = "ANALYZING";
  els.statusPill.className = "pill pill-idle";

  const [anaRes] = await Promise.all([
    fetch(`/api/analyze/${encodeURIComponent(filename)}`),
    refreshFilterComparison(),
  ]);
  if (seq !== state.loadSeq) return;
  state.analysisData = await anaRes.json();
  els.statusPill.textContent = "IDLE";
  updateDashboardUI();
  renderAllCanvases();
}

async function refreshFilterComparison() {
  if (!state.currentTrack) return;
  const params = new URLSearchParams({
    mode: state.filterMode,
    cutoff: String(state.cutoffHz),
  });
  if (state.filterMode === "bandpass") {
    params.set("high_cutoff", String(Math.max(state.highCutoffHz, state.cutoffHz + 50)));
  }
  const res = await fetch(
    `/api/filter/${encodeURIComponent(state.currentTrack)}?${params.toString()}`
  );
  state.filterData = await res.json();
  drawFilterChart();
}

function updateDashboardUI() {
  const d = state.analysisData;
  if (!d) return;
  const a = d.analysis;
  const p = d.profile;

  els.totalTime.textContent = fmtTime(a.duration);
  els.currentTime.textContent = fmtTime(0);

  document.getElementById("profileBadge").textContent = p.primary_profile;
  document.getElementById("profileSummary").textContent = p.summary;

  const tagBox = document.getElementById("tagContainer");
  tagBox.innerHTML = p.tags.map((t) => `<span class="tag-pill">${t}</span>`).join("");

  document.getElementById("scoreBrightVal").textContent = p.brightness_score.toFixed(1);
  document.getElementById("scoreBrightBar").style.width = `${p.brightness_score}%`;
  document.getElementById("scoreBassVal").textContent = p.bass_weight.toFixed(1);
  document.getElementById("scoreBassBar").style.width = `${p.bass_weight}%`;
  document.getElementById("scoreDriveVal").textContent = p.rhythmic_drive.toFixed(1);
  document.getElementById("scoreDriveBar").style.width = `${p.rhythmic_drive}%`;

  document.getElementById("kpiBpm").textContent =
    a.estimated_bpm > 0 ? `${a.estimated_bpm.toFixed(1)}` : "N/A";
  document.getElementById("kpiCentroid").textContent = `${Math.round(a.spectral_centroid_hz)} Hz`;
  document.getElementById("kpiRolloff").textContent = `${Math.round(a.spectral_rolloff_hz)} Hz`;
  document.getElementById("kpiCrest").textContent = `${a.crest_factor_db.toFixed(1)} dB`;
  document.getElementById("kpiRms").textContent = `${a.rms_db.toFixed(1)} / ${a.peak_db.toFixed(1)}`;
  document.getElementById("kpiZcr").textContent = `${a.zero_crossing_rate.toFixed(4)}`;

  renderBandMeters(a.bands);
}

function renderBandMeters(bands) {
  const colors = ["#e879f9", "#60a5fa", "#22d3ee", "#10b981", "#fbbf24", "#f43f5e"];
  els.bandMeters.innerHTML = bands
    .map(
      (b, idx) => `
      <div class="band-row">
        <div class="band-meta">
          <span>${b.name} <span style="color:#64748b">(${b.low_hz}-${b.high_hz >= 1000 ? b.high_hz / 1000 + "k" : b.high_hz}Hz)</span></span>
          <span>${b.percentage.toFixed(1)}% · ${b.level_db.toFixed(1)}dB</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.min(100, b.percentage)}%;background:${colors[idx % colors.length]}"></div>
        </div>
      </div>`
    )
    .join("");
}

function infernoColor(t) {
  const x = Math.max(0, Math.min(1, t));
  const stops = [
    [7, 10, 18],
    [59, 15, 112],
    [140, 41, 129],
    [222, 73, 104],
    [254, 159, 109],
    [252, 253, 191],
  ];
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const r = Math.round(stops[idx][0] + frac * (stops[idx + 1][0] - stops[idx][0]));
  const g = Math.round(stops[idx][1] + frac * (stops[idx + 1][1] - stops[idx][1]));
  const b = Math.round(stops[idx][2] + frac * (stops[idx + 1][2] - stops[idx][2]));
  return `rgb(${r},${g},${b})`;
}

function drawWaveform() {
  const { ctx, w, h } = sizeCanvas(els.waveformCanvas);
  paintCanvasBg(ctx, w, h);
  if (!state.analysisData || !state.analysisData.analysis) return;

  const rawEnv = state.analysisData.analysis.waveform_envelope || [];
  const rawOnsets = state.analysisData.analysis.onset_envelope || [];
  const dur = Math.max(state.analysisData.analysis.duration || 1, 0.01);
  const midY = h / 2;

  ctx.strokeStyle = "#162032";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(w, midY);
  ctx.stroke();

  const maxBars = Math.max(32, Math.floor(w / 3));
  const env = downsamplePeaks(rawEnv, maxBars);
  if (env.length > 0) {
    const barW = w / env.length;
    for (let i = 0; i < env.length; i++) {
      const amp = Math.max(1, env[i] * (h * 0.42));
      const x = i * barW;
      ctx.fillStyle = "rgba(34, 211, 238, 0.72)";
      ctx.fillRect(x, midY - amp, Math.max(1, barW - 1), amp * 2);
    }
  }

  // Subtle onset transient overlay
  const onsets = downsamplePeaks(rawOnsets, maxBars);
  if (onsets.length > 1) {
    ctx.strokeStyle = "rgba(251, 191, 36, 0.5)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < onsets.length; i++) {
      const x = (i / (onsets.length - 1)) * w;
      const y = h - 6 - onsets[i] * (h * 0.35);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Playhead cursor
  const progress = Math.max(0, Math.min(1, (els.audio.currentTime || 0) / dur));
  const px = progress * w;
  ctx.strokeStyle = "#f43f5e";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, h);
  ctx.stroke();
}

function drawFFT() {
  const { ctx, w, h } = sizeCanvas(els.fftCanvas);
  paintCanvasBg(ctx, w, h);
  if (!state.analysisData || !state.analysisData.analysis) return;

  const padL = 36;
  const padB = 22;
  const plotW = Math.max(40, w - padL - 10);
  const plotH = Math.max(40, h - padB - 12);
  const minDb = -85;
  const maxDb = 0;

  // Grid lines
  ctx.strokeStyle = "#162032";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "10px Consolas, monospace";
  for (const db of [0, -20, -40, -60, -80]) {
    const y = 12 + ((maxDb - db) / (maxDb - minDb)) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - 10, y);
    ctx.stroke();
    ctx.fillText(`${db}`, 4, y + 3);
  }

  let liveBars = null;
  if (state.analyser && state.audioCtx && !els.audio.paused) {
    const bins = new Float32Array(state.analyser.frequencyBinCount);
    state.analyser.getFloatFrequencyData(bins);
    const sr = state.audioCtx.sampleRate || 44100;
    const nBins = bins.length;
    liveBars = new Array(64);
    for (let i = 0; i < 64; i++) {
      const fLo = 20 * Math.pow(1000, i / 64);
      const fHi = 20 * Math.pow(1000, (i + 1) / 64);
      const idxLo = Math.max(0, Math.floor((fLo / (sr / 2)) * nBins));
      const idxHi = Math.min(nBins - 1, Math.ceil((fHi / (sr / 2)) * nBins));
      let peak = minDb;
      for (let k = idxLo; k <= idxHi; k++) {
        const val = bins[k];
        if (Number.isFinite(val) && val > peak) peak = val;
      }
      liveBars[i] = Math.max(minDb, Math.min(maxDb, peak));
    }
  }

  const staticBars = state.analysisData.analysis.spectrum_bars_db || [];
  const bars = liveBars || staticBars;
  if (!bars.length) return;
  const bw = plotW / bars.length;

  for (let i = 0; i < bars.length; i++) {
    const raw = Number.isFinite(bars[i]) ? bars[i] : minDb;
    const db = Math.max(minDb, Math.min(maxDb, raw));
    const prevPeak = Number.isFinite(state.peaksDb[i]) ? state.peaksDb[i] : minDb;
    state.peaksDb[i] = Math.max(db, prevPeak - 0.65);

    const norm = (db - minDb) / (maxDb - minDb);
    const barH = Math.max(0, norm * plotH);
    const x = padL + i * bw;
    const y = 12 + plotH - barH;

    const hue = 290 - (i / bars.length) * 240;
    ctx.fillStyle = `hsla(${hue}, 85%, 58%, 0.85)`;
    ctx.fillRect(x + 1, y, Math.max(1.5, bw - 2), barH);

    // Peak hold cap
    const peakNorm = (state.peaksDb[i] - minDb) / (maxDb - minDb);
    const py = 12 + plotH - Math.max(0, Math.min(1, peakNorm)) * plotH;
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(x + 1, py - 1.5, Math.max(1.5, bw - 2), 2);
  }

  // Frequency labels
  const marks = [
    ["20Hz", 0],
    ["100Hz", 0.23],
    ["500Hz", 0.46],
    ["2kHz", 0.67],
    ["8kHz", 0.87],
    ["20kHz", 0.98],
  ];
  ctx.fillStyle = "#64748b";
  for (const [label, frac] of marks) {
    ctx.fillText(label, padL + frac * Math.max(10, plotW - 28), h - 5);
  }
}

function drawSpectrogram() {
  const { ctx, w, h } = sizeCanvas(els.spectrogramCanvas);
  paintCanvasBg(ctx, w, h);
  if (!state.analysisData || !state.analysisData.analysis) return;

  const { spectrogram_db: mat, duration } = state.analysisData.analysis;
  const nRows = Array.isArray(mat) ? mat.length : 0;
  const nCols = nRows > 0 && Array.isArray(mat[0]) ? mat[0].length : 0;
  if (!nRows || !nCols) return;

  const padL = 40;
  const padB = 20;
  const plotW = Math.max(40, w - padL - 8);
  const plotH = Math.max(40, h - padB - 10);
  const sizeKey = `${Math.floor(plotW)}x${Math.floor(plotH)}`;

  if (
    !state.specCacheCanvas ||
    state.specCacheTrack !== state.currentTrack ||
    state.specCacheSizeKey !== sizeKey
  ) {
    const off = document.createElement("canvas");
    off.width = Math.ceil(plotW);
    off.height = Math.ceil(plotH);
    const octx = off.getContext("2d");
    const cw = plotW / nCols;
    const ch = plotH / nRows;
    for (let r = 0; r < nRows; r++) {
      const row = mat[nRows - 1 - r];
      for (let c = 0; c < nCols; c++) {
        const val = Number.isFinite(row[c]) ? row[c] : -90;
        const norm = (val + 90) / 85;
        octx.fillStyle = infernoColor(norm);
        octx.fillRect(c * cw, r * ch, cw + 0.7, ch + 0.7);
      }
    }
    state.specCacheCanvas = off;
    state.specCacheTrack = state.currentTrack;
    state.specCacheSizeKey = sizeKey;
  }

  ctx.drawImage(state.specCacheCanvas, padL, 10, plotW, plotH);

  // Playhead line
  const progress = Math.max(0, Math.min(1, (els.audio.currentTime || 0) / Math.max(duration, 0.01)));
  const px = padL + progress * plotW;
  ctx.strokeStyle = "rgba(34, 211, 238, 0.9)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(px, 10);
  ctx.lineTo(px, 10 + plotH);
  ctx.stroke();

  ctx.fillStyle = "#64748b";
  ctx.font = "10px Consolas, monospace";
  ctx.fillText("16kHz", 3, 18);
  ctx.fillText("1kHz", 6, 10 + plotH * 0.48);
  ctx.fillText("20Hz", 6, 10 + plotH);
  ctx.fillText("0.0s", padL, h - 4);
  ctx.fillText(`${duration.toFixed(1)}s`, padL + Math.max(0, plotW - 32), h - 4);
}

function drawRadar() {
  const { ctx, w, h } = sizeCanvas(els.radarCanvas);
  paintCanvasBg(ctx, w, h);
  if (!state.analysisData || !state.analysisData.analysis || !state.analysisData.profile) return;

  const { analysis: a, profile: p } = state.analysisData;
  const metrics = [
    ["Bright", (p.brightness_score || 0) / 100],
    ["Bass", (p.bass_weight || 0) / 100],
    ["Drive", (p.rhythmic_drive || 0) / 100],
    ["Crest", Math.min(1, (a.crest_factor_db || 0) / 22)],
    ["ZCR", Math.min(1, (a.zero_crossing_rate || 0) / 0.25)],
  ];

  const cx = w / 2;
  const cy = h / 2 + 4;
  const radius = Math.max(24, Math.min(w, h) * 0.34);
  const n = metrics.length;

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (const ring of [0.33, 0.66, 1.0]) {
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const ang = -Math.PI / 2 + (i % n) * ((2 * Math.PI) / n);
      const x = cx + Math.cos(ang) * radius * ring;
      const y = cy + Math.sin(ang) * radius * ring;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px Consolas, monospace";
  for (let i = 0; i < n; i++) {
    const ang = -Math.PI / 2 + i * ((2 * Math.PI) / n);
    const x = cx + Math.cos(ang) * (radius + 16);
    const y = cy + Math.sin(ang) * (radius + 16);
    ctx.textAlign = "center";
    ctx.fillText(metrics[i][0], x, y + 3);
  }

  ctx.beginPath();
  for (let i = 0; i <= n; i++) {
    const rawVal = metrics[i % n][1];
    const val = Number.isFinite(rawVal) ? rawVal : 0.08;
    const ang = -Math.PI / 2 + (i % n) * ((2 * Math.PI) / n);
    const x = cx + Math.cos(ang) * radius * Math.max(0.08, Math.min(1, val));
    const y = cy + Math.sin(ang) * radius * Math.max(0.08, Math.min(1, val));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.fillStyle = "rgba(34, 211, 238, 0.22)";
  ctx.fill();
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawFilterChart() {
  const { ctx, w, h } = sizeCanvas(els.filterCanvas);
  paintCanvasBg(ctx, w, h);
  if (!state.filterData) return;

  const { original_db: orig, filtered_db: flt } = state.filterData;
  if (!Array.isArray(orig) || !Array.isArray(flt) || orig.length === 0) return;

  const padL = 34;
  const padB = 20;
  const plotW = Math.max(40, w - padL - 10);
  const plotH = Math.max(40, h - padB - 10);
  const minDb = -90;
  const maxDb = 0;

  ctx.strokeStyle = "#162032";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "10px Consolas, monospace";
  for (const db of [0, -30, -60, -90]) {
    const y = 10 + ((maxDb - db) / (maxDb - minDb)) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - 10, y);
    ctx.stroke();
    ctx.fillText(`${db}`, 4, y + 3);
  }

  const drawCurve = (vals, color, dashed) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (dashed) ctx.setLineDash([4, 4]);
    ctx.beginPath();
    for (let i = 0; i < vals.length; i++) {
      const raw = Number.isFinite(vals[i]) ? vals[i] : minDb;
      const db = Math.max(minDb, Math.min(maxDb, raw));
      const x = padL + (i / Math.max(vals.length - 1, 1)) * plotW;
      const y = 10 + ((maxDb - db) / (maxDb - minDb)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  drawCurve(orig, "rgba(34, 211, 238, 0.55)", true);
  drawCurve(flt, "#fbbf24", false);

  ctx.fillStyle = "#22d3ee";
  ctx.fillText("--- Raw", padL + 6, 20);
  ctx.fillStyle = "#fbbf24";
  ctx.fillText(`─── Filtered (${state.filterMode})`, padL + 66, 20);
}

function renderAllCanvases() {
  drawWaveform();
  drawFFT();
  drawSpectrogram();
  drawRadar();
  drawFilterChart();
}

function animationLoop() {
  els.currentTime.textContent = fmtTime(els.audio.currentTime);
  drawWaveform();
  drawFFT();
  drawSpectrogram();
  if (!els.audio.paused && !els.audio.ended) {
    state.animId = requestAnimationFrame(animationLoop);
  }
}

els.playBtn.addEventListener("click", async () => {
  initWebAudio();
  if (state.audioCtx && state.audioCtx.state === "suspended") {
    await state.audioCtx.resume();
  }
  if (els.audio.paused) {
    await els.audio.play();
    els.playIcon.textContent = "❚❚";
    els.playLabel.textContent = "Pause";
    els.statusPill.textContent = "LIVE 60FPS";
    els.statusPill.className = "pill pill-live";
    els.fftModeBadge.textContent = "Live WebAudio";
    animationLoop();
  } else {
    els.audio.pause();
    els.playIcon.textContent = "▶";
    els.playLabel.textContent = "Play";
    els.statusPill.textContent = "PAUSED";
    els.statusPill.className = "pill pill-idle";
    els.fftModeBadge.textContent = "Static DSP";
    if (state.animId) cancelAnimationFrame(state.animId);
    renderAllCanvases();
  }
});

els.audio.addEventListener("ended", () => {
  els.playIcon.textContent = "▶";
  els.playLabel.textContent = "Play";
  els.statusPill.textContent = "IDLE";
  els.statusPill.className = "pill pill-idle";
  els.fftModeBadge.textContent = "Static DSP";
  if (state.animId) cancelAnimationFrame(state.animId);
  renderAllCanvases();
});

els.volumeSlider.addEventListener("input", () => {
  if (state.gainNode) state.gainNode.gain.value = parseFloat(els.volumeSlider.value);
  els.audio.volume = parseFloat(els.volumeSlider.value);
});

els.waveformCanvas.addEventListener("click", (e) => {
  if (!state.analysisData) return;
  const rect = els.waveformCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  els.audio.currentTime = frac * (state.analysisData.analysis.duration || 0);
  els.currentTime.textContent = fmtTime(els.audio.currentTime);
  drawWaveform();
  drawSpectrogram();
});

els.spectrogramCanvas.addEventListener("mousemove", (e) => {
  if (!state.analysisData) return;
  const rect = els.spectrogramCanvas.getBoundingClientRect();
  const xFrac = Math.max(0, Math.min(1, (e.clientX - rect.left - 40) / Math.max(1, rect.width - 48)));
  const yFrac = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top - 10) / Math.max(1, rect.height - 30)));
  const { spectrogram_times: times, spectrogram_freqs: freqs, spectrogram_db: mat } =
    state.analysisData.analysis;
  const r = Math.min(freqs.length - 1, Math.max(0, Math.round(yFrac * (freqs.length - 1))));
  const c = Math.min(times.length - 1, Math.max(0, Math.round(xFrac * (times.length - 1))));
  const db = mat[r]?.[c] ?? -90;
  els.specHover.textContent = `${times[c]?.toFixed(2)}s · ${Math.round(freqs[r] || 0)} Hz · ${db.toFixed(1)} dB`;
});

els.filterPills.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  for (const b of els.filterPills.querySelectorAll("button")) b.classList.remove("active");
  btn.classList.add("active");
  state.filterMode = btn.dataset.mode;
  els.highCutoffWrap.classList.toggle("hidden", state.filterMode !== "bandpass");
  syncWebAudioFilter();
  await refreshFilterComparison();
});

let filterTimer = null;
function onSliderChange() {
  state.cutoffHz = parseFloat(els.cutoffSlider.value);
  state.highCutoffHz = parseFloat(els.highCutoffSlider.value);
  els.cutoffLabel.textContent = `${Math.round(state.cutoffHz)} Hz`;
  els.highCutoffLabel.textContent = `${Math.round(state.highCutoffHz)} Hz`;
  syncWebAudioFilter();
  clearTimeout(filterTimer);
  filterTimer = setTimeout(refreshFilterComparison, 80);
}

els.cutoffSlider.addEventListener("input", onSliderChange);
els.highCutoffSlider.addEventListener("input", onSliderChange);

// Drag & Drop Upload
async function uploadFiles(files) {
  if (!files || !files.length) return;
  const form = new FormData();
  form.append("file", files[0]);
  const res = await fetch("/api/upload", { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    alert(err.detail || "Upload failed");
    return;
  }
  const uploaded = await res.json();
  await fetchTracks();
  await selectTrack(uploaded.filename);
}

els.dropZone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", () => uploadFiles(els.fileInput.files));
els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("dragover");
});
els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

let resizeRaf = null;
function scheduleCanvasRedraw() {
  if (resizeRaf) cancelAnimationFrame(resizeRaf);
  resizeRaf = requestAnimationFrame(() => {
    resizeRaf = null;
    renderAllCanvases();
  });
}

if (typeof ResizeObserver !== "undefined") {
  const ro = new ResizeObserver(() => scheduleCanvasRedraw());
  for (const c of [
    els.waveformCanvas,
    els.fftCanvas,
    els.spectrogramCanvas,
    els.radarCanvas,
    els.filterCanvas,
  ]) {
    if (c && c.parentElement) ro.observe(c.parentElement);
  }
}

window.addEventListener("resize", scheduleCanvasRedraw);
fetchTracks();
