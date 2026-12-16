# RagaPulse

**RagaPulse** is a modular Python Digital Signal Processing (DSP) audio analyzer, Rich terminal spectrum visualizer, and interactive FastAPI + HTML5 Canvas DSP studio.

It converts raw audio (`.wav`, `.flac`, `.ogg`, `.mp3`) into spectral, temporal, and rhythmic telemetry—including Hann-windowed FFT, STFT spectrograms, 6-band energy splits, autocorrelation BPM estimation, zero-phase Butterworth filter comparisons, and deterministic acoustic profiling (with optional local Ollama LLM enrichment).

---

## Architecture

```text
RagaPulse/
├── ragapulse/
│   ├── __init__.py
│   ├── __main__.py          # Entry point for `python -m ragapulse`
│   ├── audio_io.py          # Audio loader (WAV/FLAC/OGG/MP3) + synthetic sample generator
│   ├── dsp_engine.py        # FFT, STFT spectrogram, 6-band split, centroid/rolloff/ZCR, BPM, SOS filters
│   ├── classifier.py        # Acoustic profile & 0-100 scoring + optional Ollama hook
│   ├── terminal_viz.py      # Rich panels, batch comparison table & live spectrum monitor
│   ├── cli.py               # Typer CLI (analyze, batch, play-viz, generate-samples, serve)
│   └── web_app.py           # FastAPI REST API + static studio server
├── static/
│   ├── index.html           # Dark-mode DSP Workstation UI
│   ├── styles.css           # Studio layout & responsive CSS grid
│   └── app.js               # HTML5 Canvas visualizers + Web Audio API AnalyserNode/BiquadFilter
├── samples/                 # Standalone synthetic 44.1 kHz test tracks
└── tests/                   # Pytest suite (audio I/O, DSP math, classifier, CLI, FastAPI)
```

---

## DSP Pipeline & Mathematical Summary

1. **Hann-Windowed Welch FFT & Log Spectrum**:
   Audio is segmented into overlapping Hann-windowed frames (`n_fft = 8192`), transformed via `scipy.fft.rfft`, power-averaged across frames, and converted to dBFS:
   $$M_{\text{dB}}(f) = 20 \log_{10}(\max(|X(f)|, 10^{-6}))$$
   For visualizers, bins are aggregated into 64 logarithmically spaced bands from `20 Hz` to `20 kHz`.

2. **6-Band Frequency Energy Split**:
   Spectral power $|X(f)|^2$ is integrated across six perceptual bands:
   - **Sub-Bass** (`20–60 Hz`)
   - **Bass** (`60–250 Hz`)
   - **Low-Mid** (`250–500 Hz`)
   - **Mid/Vocals** (`500 Hz–2 kHz`)
   - **Presence** (`2–6 kHz`)
   - **Brilliance/Air** (`6–20 kHz`)

3. **Spectral Centroid & 85% Rolloff**:
   - **Power Spectral Centroid**: $C = \frac{\sum f \cdot |X(f)|^2}{\sum |X(f)|^2}$ (brightness in Hz).
   - **Spectral Rolloff**: Frequency $f_r$ below which $85\%$ of cumulative spectral power resides.
   - **Zero-Crossing Rate (ZCR)**: Rate of adjacent sign changes indicating percussiveness/noisiness.

4. **STFT Time-Frequency Spectrogram**:
   Computed via `scipy.signal.stft` (`nperseg = 1024`, 75% overlap, Hann window) and downsampled onto a logarithmic frequency grid for JSON export and Canvas heatmap rendering.

5. **Onset Envelope & Autocorrelation BPM Estimator**:
   Positive half-wave rectified log-magnitude spectral flux (weighted with low-band kick flux) forms the onset strength envelope. Normalized autocorrelation over lags corresponding to `65–185 BPM`, combined with a gentle log-normal tempo prior and parabolic peak interpolation, yields sub-frame tempo estimates.

6. **Zero-Phase Butterworth Filters**:
   `scipy.signal.butter(..., output="sos")` + `sosfiltfilt` implements numerically stable 4th-order Low-Pass, High-Pass, and Band-Pass filters for raw-vs-filtered spectrum inspection.

---

## Installation

Create and activate an isolated virtual environment inside the repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Generate the 3 standalone synthetic test tracks in `.\samples\`:

```powershell
.\.venv\Scripts\python.exe -m ragapulse generate-samples
```

---

## CLI Usage & Terminal Preview

```powershell
# Analyze a single audio track with multi-panel Rich report
.\.venv\Scripts\python.exe -m ragapulse analyze samples/01_synth_arpeggio_128bpm.wav

# Analyze and export full DSP telemetry to JSON (optionally enrich via local Ollama)
.\.venv\Scripts\python.exe -m ragapulse analyze samples/01_synth_arpeggio_128bpm.wav --export-json out.json

# Batch-scan a folder, print sortable summary table, and save analysis_report.json
.\.venv\Scripts\python.exe -m ragapulse batch samples --sort-by bpm

# Real-time terminal spectrum monitor (--headless for non-interactive/CI snapshots)
.\.venv\Scripts\python.exe -m ragapulse play-viz samples/03_frequency_sweep_chirp.wav --duration 3
```

### Sample Terminal Output

```text
┌────────────────────────── RagaPulse DSP Analyzer ───────────────────────────┐
│ 01_synth_arpeggio_128bpm.wav  (WAV · 44,100 Hz · 2ch · 10.00s)              │
│ Profile: High-Energy Percussive    128 BPM    Warm Low-End                  │
└─────────────────────────────────────────────────────────────────────────────┘
              RagaPulse Batch Analysis (3 tracks, sorted by bpm)
┌──────────────────────────────┬───────┬───────┬──────────┬──────┬────────┬─────────────────────────┐
│ Track                        │   Dur │   BPM │ Centroid │ Bass │ Bright │ Profile                 │
├──────────────────────────────┼───────┼───────┼──────────┼──────┼────────┼─────────────────────────┤
│ 01_synth_arpeggio_128bpm.wav │ 10.0s │ 128.4 │   773 Hz │  100 │     15 │ High-Energy Percussive  │
│ 02_sub_bass_ambient_90bpm…   │ 10.0s │ 126.1 │    71 Hz │  100 │      1 │ Warm Sub-Bass Groove    │
│ 03_frequency_sweep_chirp.wav │ 10.0s │ 117.4 │ 2,260 Hz │   48 │     58 │ Bright Melodic/Vocal    │
└──────────────────────────────┴───────┴───────┴──────────┴──────┴────────┴─────────────────────────┘
```

---

## Web Studio

Launch the FastAPI + HTML5 Canvas DSP Workstation:

```powershell
.\.venv\Scripts\python.exe -m ragapulse serve --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

### Web Studio Capabilities
- **60fps Real-Time FFT Spectrum & Peak-Hold**: Driven by Web Audio API `AnalyserNode` synced with HTML5 `<audio>` playback.
- **Interactive STFT Spectrogram Heatmap**: Perceptual inferno colormap with live playhead and hover crosshair `(time, Hz, dB)`.
- **Waveform & Onset Scrubber**: Click anywhere on the waveform to seek.
- **6-Band Energy Meters & Sonic Radar**: Visualizes Brightness, Bass Weight, Rhythmic Drive, Crest Factor, and ZCR.
- **Butterworth Filter Playground**: Toggle `Raw` / `Low-Pass` / `High-Pass` / `Band-Pass` with live cutoff sliders, comparing Python SOS-filtered spectra while filtering real-time audio playback.
- **Drag-and-Drop Upload**: Upload local `.wav`, `.mp3`, `.flac`, or `.ogg` tracks into `.\uploads\`.

### REST API Endpoints
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Web Studio UI |
| `GET` | `/api/tracks` | Lists available sample and uploaded tracks |
| `GET` | `/api/analyze/{filename}` | Full DSP analysis, bands, spectrogram, and acoustic profile |
| `GET` | `/api/filter/{filename}?mode=lowpass&cutoff=800` | Raw vs. Butterworth-filtered spectrum comparison |
| `GET` | `/api/audio/{filename}` | Streams audio file for browser playback |
| `POST` | `/api/upload` | Validates and stores uploaded audio in `.\uploads\` |

---

## Testing & Linting

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check .
```

## License

MIT License — see [LICENSE](LICENSE).
