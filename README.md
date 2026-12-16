# RagaPulse

> **Precision Digital Signal Processing (DSP) audio analyzer, Rich terminal spectrum visualizer, interactive Web Studio, and native Desktop workstation in Python.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NumPy & SciPy](https://img.shields.io/badge/DSP-NumPy%20%7C%20SciPy-013243?logo=scipy&logoColor=white)](https://scipy.org/)
[![Rich CLI](https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-06B6D4)](https://rich.readthedocs.io/)
[![PyWebView](https://img.shields.io/badge/Desktop-PyWebView-8B5CF6)](https://pywebview.flowrl.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

---

## Overview & Key Capabilities

**RagaPulse** transforms raw audio files into spectral, temporal, and rhythmic telemetry across three synchronized interfaces—with **zero external system `ffmpeg` installation required** (`imageio-ffmpeg` is bundled directly into the Python environment):

1. **Native Desktop App (`ragapulse-app`)**
   - Launches an embedded FastAPI backend on an ephemeral localhost port and opens a native dark-mode desktop window (`1360x860`) via **PyWebView** (with automatic browser fallback if WebView2 is unavailable).
2. **Interactive Browser Web Studio (`ragapulse-web`)**
   - **Real-Time 60fps FFT & Peak-Hold Visualizer**: Powered by Web Audio API `AnalyserNode` synced with HTML5 `<audio>` playback.
   - **Interactive STFT Spectrogram Heatmap**: Perceptual inferno colormap with live playhead and hover `(time, Hz, dB)` readout.
   - **Waveform & Onset Scrubber**: DPR-locked responsive HTML5 `<canvas>` containers with click-to-seek across short clips and multi-minute songs.
   - **6-Band Frequency Meters & Sonic Radar**: Visualizes Brightness, Bass Weight, Rhythmic Drive, Crest Factor, and ZCR.
   - **Butterworth Filter Playground**: Switch between `Raw`, `Low-Pass`, `High-Pass`, and `Band-Pass` modes with real-time `BiquadFilterNode` playback filtering and Python SOS frequency response overlays.
   - **Drag-and-Drop Media Upload**: Supports `.wav`, `.flac`, `.ogg`, `.mp3`, `.mp4`, `.m4a`, and `.aac` (with automatic HTTP `206` byte-range WAV streaming).
3. **Rich Terminal CLI (`ragapulse`)**
   - Multi-panel track telemetry (`analyze`), sortable multi-track batch tables + JSON export (`batch`), and frame-synced terminal spectrum monitoring (`play-viz`).
   - Built-in synthetic multi-frequency test signal generator (`generate-samples`) and optional local **Ollama** (`localhost:11434`) mastering commentary (`--ollama`) with a 2-second timeout fallback.

---

## Architecture

```mermaid
flowchart LR
    A["Audio Media<br/>WAV · FLAC · OGG · MP3 · MP4 · M4A · AAC"] --> B["Audio I/O<br/>soundfile + bundled imageio-ffmpeg + mutagen"]
    B --> C["Core DSP Engine<br/>Welch FFT · STFT · 6-Band Split · BPM · SOS Filters"]
    C --> D["Acoustic Classifier<br/>Deterministic Heuristic + Optional Ollama"]
    D --> E["Typer + Rich CLI<br/>analyze · batch · play-viz"]
    D --> F["FastAPI REST Backend<br/>JSON Telemetry · Filter API · Range Audio"]
    F --> G["Web Studio UI<br/>HTML5 Canvas + Web Audio API"]
    F --> H["Native Desktop App<br/>PyWebView Window"]
```

---

## DSP Pipeline & Mathematical Reference

| Stage / Metric | Algorithm & Implementation | Engineering Purpose |
| :--- | :--- | :--- |
| **Windowed FFT** | Overlapping Hann-windowed Welch `rfft` (`n_fft = 8192`), `20 log10(|X|)` | Full-track power spectral density & 64-bar log spectrum (`20 Hz–20 kHz`) |
| **6-Band Energy Split** | Integrated `|X(f)|^2` across Sub-Bass (`20–60`), Bass (`60–250`), Low-Mid (`250–500`), Mid/Vocals (`500–2k`), Presence (`2k–6k`), Brilliance (`6k–20k` Hz) | Normalized tonal balance (`%`) and per-band levels (`dB`) |
| **STFT Spectrogram** | `scipy.signal.stft` (`nperseg = 1024`, 75% overlap, Hann) downsampled onto log frequency grid | Time-frequency heatmap matrix for JSON & Canvas rendering |
| **Spectral Centroid** | Power-weighted mean frequency $\sum f \cdot |X(f)|^2 / \sum |X(f)|^2$ | Perceived tonal brightness (`Hz`) |
| **Spectral Rolloff (85%)** | Cumulative spectral energy threshold $f_r$ containing 85% of total power | Upper-frequency energy concentration (`Hz`) |
| **Zero-Crossing Rate** | Normalized sign-change fraction across samples | Percussiveness, sibilance, and noise content indicator |
| **Dynamics & Crest Factor** | Peak dBFS, RMS dBFS, `Peak - RMS`, and 95th–10th percentile active-frame RMS spread | Headroom, punch, and loudness compression diagnostics |
| **Tempo & Onset Envelope** | Positive half-wave log-magnitude spectral flux + low-band flux + autocorrelation (`65–185 BPM`) with log-normal prior & parabolic peak refinement | Beat transient envelope and tempo (`BPM`) estimation |
| **Digital Filter Preview** | 4th-order `scipy.signal.butter(..., output="sos")` + zero-phase `sosfiltfilt` | Numerically stable Low-Pass, High-Pass, and Band-Pass spectrum comparison |

---

## Quickstart & Installation

`imageio-ffmpeg` bundles a static `ffmpeg` binary inside `.venv`, so no system-wide `ffmpeg` setup is required.

```powershell
# 1. Clone and enter the repository
git clone https://github.com/your-username/RagaPulse.git
cd RagaPulse

# 2. Create and activate an isolated virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 3. Install RagaPulse in editable mode with all media, web, desktop, and dev dependencies
.\.venv\Scripts\pip.exe install -e .[dev]
```

*(Optional)* Regenerate the 3 synthetic 44.1 kHz WAV diagnostic tracks in `.\samples\`:

```powershell
.\.venv\Scripts\ragapulse.exe generate-samples
```

---

## Launching RagaPulse

### 1. Native Desktop App
```powershell
.\.venv\Scripts\ragapulse-app.exe
# Or via Python module:
.\.venv\Scripts\python.exe -m ragapulse app
```

### 2. Browser Web Studio
```powershell
.\.venv\Scripts\ragapulse-web.exe --host 127.0.0.1 --port 8000
# Or via Python module:
.\.venv\Scripts\python.exe -m ragapulse serve --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.

### 3. Terminal CLI
```powershell
# Multi-panel Rich DSP report for a single audio track
.\.venv\Scripts\ragapulse.exe analyze samples/01_synth_arpeggio_128bpm.wav

# Export full DSP telemetry JSON (and optionally query local Ollama)
.\.venv\Scripts\ragapulse.exe analyze samples/01_synth_arpeggio_128bpm.wav --export-json report.json --ollama

# Batch scan a directory, display sortable summary table, and save analysis_report.json
.\.venv\Scripts\ragapulse.exe batch samples --sort-by bpm

# Frame-by-frame terminal spectrum visualizer (--headless for CI/non-interactive output)
.\.venv\Scripts\ragapulse.exe play-viz samples/03_frequency_sweep_chirp.wav --duration 3
```

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the dark-mode HTML5 Canvas Web Studio UI |
| `GET` | `/api/tracks` | Lists all available tracks across `samples/` and `uploads/` |
| `GET` | `/api/analyze/{filename}` | Runs full DSP analysis, 6-band split, STFT matrix, and acoustic profiling |
| `GET` | `/api/filter/{filename}?mode=lowpass&cutoff=800` | Compares original vs. SOS Butterworth-filtered 64-band spectra |
| `GET` | `/api/audio/{filename}` | Streams native audio or Range-seekable WAV (`206 Partial Content`) for `.mp4`/`.aac` |
| `POST` | `/api/upload` | Validates and stores uploaded `.wav`/`.flac`/`.ogg`/`.mp3`/`.mp4`/`.m4a`/`.aac` files in `uploads/` |

---

## Project Structure

```text
RagaPulse/
├── pyproject.toml           # Package metadata, dependencies, and console scripts
├── requirements.txt         # Pinned dependency list
├── LICENSE                  # MIT License
├── README.md
├── ragapulse/
│   ├── __init__.py
│   ├── __main__.py          # `python -m ragapulse` entry point
│   ├── audio_io.py          # Audio loader (soundfile + bundled ffmpeg) & sample generator
│   ├── dsp_engine.py        # FFT, STFT, 6-band split, centroid, rolloff, ZCR, BPM, SOS filters
│   ├── classifier.py        # Deterministic acoustic profiler & optional Ollama hook
│   ├── terminal_viz.py      # Rich terminal report panels, batch table, and live spectrum
│   ├── cli.py               # Typer CLI & entry points
│   ├── web_app.py           # FastAPI backend & Range-capable audio streaming
│   └── desktop_app.py       # PyWebView native window launcher + headless health check
├── static/
│   ├── index.html           # Studio workstation layout
│   ├── styles.css           # Dark studio theme & fixed DPR-safe .canvas-wrapper styles
│   └── app.js               # HTML5 Canvas renderers & Web Audio API sync
├── samples/                 # Built-in synthetic 44.1 kHz diagnostic tracks
└── tests/
    ├── test_audio_io.py     # Audio loading, bundled ffmpeg MP3/MP4/M4A decoding & metadata
    ├── test_dsp_engine.py   # FFT accuracy, STFT, BPM, bands, filters, edge cases
    ├── test_classifier.py   # Acoustic scoring, silent input & Ollama mock/fallback
    ├── test_cli.py          # End-to-end CLI & desktop headless checks
    └── test_web_app.py      # FastAPI endpoints, multi-minute & MP4 Range tests, asset integrity
```

---

## Testing & Code Quality

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check .
```

## License

Released under the **MIT License** — see [LICENSE](LICENSE).
