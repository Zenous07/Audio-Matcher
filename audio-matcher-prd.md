# PRD: Mani Audio Matcher

## 1. Overview

| Field | Detail |
|---|---|
| **Project Name** | Mani Audio Matcher |
| **Type** | Local desktop web app (runs in browser, no cloud) |
| **Goal** | Upload an audio clip → find the most acoustically similar files from a 500-file library |
| **Similarity Type** | Acoustic / voice (not transcript, not keyword) |
| **Output** | Scrollable ranked list with scores + playback |

---

## 2. Problem Statement

The Mani project has a library of ~500 short speech recordings (~10s each). When a new audio clip comes in, the team needs to quickly identify which existing file(s) it most closely resembles acoustically — by voice characteristics like tone, pitch, and cadence — not by what words are spoken. This must work **fully offline**, be **fast**, and require **no ML expertise** to operate day-to-day.

---

## 3. Goals & Non-Goals

### Goals
- Match a new audio clip against 500 files in under 2 seconds
- Return a scrollable ranked list (top N, configurable)
- Show a human-readable similarity score (0–100%) per result
- Allow in-app playback of matched files for quick confirmation
- Work fully locally — no API calls, no internet required
- One-time index build; fast re-index when library changes

### Non-Goals
- Transcript or speech-to-text matching
- Real-time streaming audio input
- Cloud deployment or multi-user access
- Speaker identification / labeling
- Handling non-speech audio (music, SFX)

---

## 4. Users

| User | Description |
|---|---|
| **Operator** | Developer who sets up the app, builds the index, runs the server |
| **Daily User** | Team member who uploads audio and reads results (no CLI needed) |

---

## 5. Functional Requirements

### FR-1: Index Builder (`build_index.py`)
- Scan a configurable folder path for all `.mp3` files
- Extract a 256-dim voice embedding per file using `resemblyzer`
- Convert mp3 → wav in-memory (no temp files written) via `pydub`
- Save outputs to `index/` directory:
  - `embeddings.npy` — raw numpy array of all vectors
  - `filenames.json` — ordered list of filenames matching embedding rows
  - `faiss.index` — the searchable FAISS index (cosine similarity)
- Print progress bar during indexing (`tqdm`)
- Print summary on completion: files indexed, time taken, any skipped files
- Skip and log corrupted or unreadable files without crashing
- Support `--folder` CLI arg to override default audio directory

### FR-2: Query Engine
- Load FAISS index + filenames map at app startup (cached in memory)
- Accept an uploaded audio file (mp3 or wav)
- Extract embedding of the uploaded file using same resemblyzer pipeline
- Run FAISS nearest-neighbor search
- Return top N results (default: 20, configurable in `config.py`)
- Convert FAISS cosine distance → similarity percentage (0–100%)
- Results sorted descending by similarity score

### FR-3: Gradio Web UI (`app.py`)
- Single-page layout with two columns:
  - **Left**: Upload panel + search controls
  - **Right**: Results panel (scrollable)
- Upload widget accepts `.mp3` and `.wav`
- After upload, auto-trigger search (no extra button click needed)
- Each result row shows:
  - Rank number (#1, #2 …)
  - Filename (truncated with tooltip if long)
  - Similarity score as a visual progress bar + percentage text
  - Inline audio player to play the matched file
- "Re-index Library" button in the UI that runs `build_index.py` in a subprocess and shows a progress spinner
- Status bar at top showing: index loaded, total files indexed, last index build time

### FR-4: Configuration (`config.py`)

```python
AUDIO_FOLDER   = "audios/"          # path to your 500 mp3s
INDEX_FOLDER   = "index/"           # where index files are saved
TOP_K          = 20                 # number of results to return
MIN_SCORE      = 0.0                # filter results below this % (0 = show all)
APP_PORT       = 7860               # Gradio local port
```

---

## 6. Non-Functional Requirements

| Requirement | Target |
|---|---|
| **Query latency** | < 2 seconds end-to-end (upload → results) |
| **Index build time** | < 10 minutes for 500 files |
| **Index size on disk** | < 50 MB |
| **Supported OS** | macOS, Linux, Windows |
| **Python version** | 3.9+ |
| **Internet required** | Only for first-time model download (resemblyzer pretrained weights ~50MB); never after |

---

## 7. Tech Stack

| Layer | Technology | Reason |
|---|---|---|
| Embedding model | `resemblyzer` | Pretrained speaker encoder, ideal for short speech clips |
| Audio decoding | `pydub` + `ffmpeg` | Handles mp3 → wav conversion robustly |
| Similarity search | `faiss-cpu` | Fast, local, production-grade nearest-neighbor |
| UI | `gradio` | Zero-config local web UI, built-in audio player |
| Numerics | `numpy` | Embedding storage and math |
| Progress | `tqdm` | Index build progress bar |

---

## 8. Data Flow

```
┌─────────────────────────────────────────────────────────┐
│                    BUILD INDEX (once)                   │
│                                                         │
│  audios/*.mp3                                           │
│       │                                                 │
│       ▼                                                 │
│  pydub: mp3 → wav (in-memory)                          │
│       │                                                 │
│       ▼                                                 │
│  resemblyzer: wav → 256-dim embedding                  │
│       │                                                 │
│       ▼                                                 │
│  FAISS index + embeddings.npy + filenames.json         │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    QUERY (per upload)                   │
│                                                         │
│  User uploads audio                                     │
│       │                                                 │
│       ▼                                                 │
│  pydub: decode → wav                                   │
│       │                                                 │
│       ▼                                                 │
│  resemblyzer: wav → 256-dim embedding                  │
│       │                                                 │
│       ▼                                                 │
│  FAISS: cosine search → top K distances + indices      │
│       │                                                 │
│       ▼                                                 │
│  Map indices → filenames, convert distance → score %   │
│       │                                                 │
│       ▼                                                 │
│  Gradio UI: ranked list with players                   │
└─────────────────────────────────────────────────────────┘
```

---

## 9. File Structure

```
mani-audio-matcher/
├── audios/                        # Your 500 mp3 files (you populate this)
├── index/
│   ├── embeddings.npy             # Auto-generated
│   ├── filenames.json             # Auto-generated
│   └── faiss.index                # Auto-generated
├── build_index.py                 # Run once (or after library changes)
├── app.py                         # Main app — run this daily
├── config.py                      # All tuneable settings
├── requirements.txt
└── README.md
```

---

## 10. User Journeys

### Journey 1 — First-Time Setup (Operator)

```
1. Clone repo / copy files
2. pip install -r requirements.txt
3. Place 500 mp3s in audios/
4. python build_index.py          ← runs once, ~5 mins
5. python app.py                  ← open browser at localhost:7860
```

### Journey 2 — Daily Use

```
1. python app.py
2. Open browser → localhost:7860
3. Drag & drop audio clip into upload box
4. Scroll ranked results, listen to top matches
5. Done
```

### Journey 3 — Library Updated (new mp3s added)

```
Option A: Click "Re-index Library" button in UI
Option B: python build_index.py --folder audios/
```

---

## 11. Error Handling

| Scenario | Behavior |
|---|---|
| Corrupted mp3 in library | Skipped during index build, logged to console |
| Index not built yet | UI shows clear "Index not found — please run build_index.py" message |
| Uploaded file unreadable | UI shows inline error, does not crash |
| resemblyzer model not downloaded | Clear message: "Downloading model weights (one-time, ~50MB)…" |
| ffmpeg not installed | Startup check prints: "ffmpeg not found — install via brew/apt/choco" |

---

## 12. Milestones

| Milestone | Deliverable |
|---|---|
| **M1** | `config.py` + `requirements.txt` + `build_index.py` working |
| **M2** | Query engine working (CLI test, no UI) |
| **M3** | `app.py` Gradio UI with upload + results list |
| **M4** | Inline audio playback + similarity progress bars |
| **M5** | Re-index button + status bar + error states |
| **M6** | README + full local test with 500 files |
