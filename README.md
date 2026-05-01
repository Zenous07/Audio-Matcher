# 🎧 Mani Audio Matcher

A powerful, local-first audio similarity search tool designed to identify matching voices and acoustic characteristics within a large audio library.

## 🌟 Features

- **Acoustic Fingerprinting**: Matches audio based on voice characteristics (tone, pitch, cadence) rather than transcripts or keywords.
- **Lightning Fast**: Search through hundreds of files in under 2 seconds using FAISS (Facebook AI Similarity Search).
- **Fully Offline**: All processing happens locally. No data is ever uploaded to the cloud, ensuring total privacy.
- **Premium UI**: Modern, single-page web interface built with Gradio, featuring:
  - Drag-and-drop audio upload.
  - Ranked results with similarity percentages.
  - Visual similarity progress bars.
  - Inline audio players for instant comparison.
- **Smart Indexing**: One-click re-indexing to keep your library up to date.

---

## 🛠️ Installation

### 1. Prerequisites
- **Python 3.9+**
- **FFmpeg**: Required for audio decoding.
  - *Windows*: Install via [Chocolatey](https://chocolatey.org/) (`choco install ffmpeg`) or download from [ffmpeg.org](https://ffmpeg.org/download.html).
  - *macOS*: `brew install ffmpeg`
  - *Linux*: `sudo apt install ffmpeg`

### 2. Setup
Clone the repository and install dependencies:

```bash
# Install core dependencies
pip install -r requirements.txt

# Note: On Windows, if webrtcvad fails to build, use:
pip install webrtcvad-wheels
```

---

## 🚀 Quick Start

### 1. Prepare your Library
Place your collection of audio files (`.mp3` or `.wav`) into the `audios/` directory.

### 2. Build the Acoustic Index
Before searching, you must index your library. This process extracts voice embeddings for every file.
```bash
python build_index.py
```
*Tip: For ~500 files, this takes approximately 5–10 minutes depending on your CPU.*

### 3. Launch the Application
Run the Gradio web server:
```bash
python app.py
```
Open your browser and navigate to **`http://localhost:7860`**.

---

## ⚙️ Configuration

You can customize the application by editing `config.py`:

| Setting | Default | Description |
|---|---|---|
| `AUDIO_FOLDER` | `"audios/"` | Path to your audio library. |
| `INDEX_FOLDER` | `"index/"` | Where index and metadata are stored. |
| `TOP_K` | `20` | Number of matches to show in results. |
| `MIN_SCORE` | `0.0` | Minimum similarity % to display (0–100). |
| `APP_PORT` | `7860` | Local port for the web interface. |

---

## 🧠 Technical Details

### How it Works
1.  **Embedding Extraction**: Uses the `resemblyzer` pretrained Speaker Encoder (based on the GE2E loss) to derive a 256-dimensional vector for each audio clip.
2.  **Normalization**: All vectors are L2-normalized to allow cosine similarity search via dot product.
3.  **FAISS Search**: The index uses `IndexFlatIP` (Inner Product) on normalized vectors, which is mathematically equivalent to Cosine Similarity.
4.  **Scoring**: The similarity score is calculated as `(cosine_similarity * 100)`, where 100% is an identical acoustic match.

---

## ❓ Troubleshooting

### "webrtcvad" Installation Error (Windows)
If you see `Microsoft Visual C++ 14.0 or greater is required`, don't worry. Simply run:
```bash
pip install webrtcvad-wheels
```

### "ffmpeg not found"
Ensure FFmpeg is in your system's PATH. You can verify this by running `ffmpeg -version` in your terminal.

### Low Similarity Scores
Voice similarity is sensitive to background noise and audio quality. For best results, use clean speech clips of 5–15 seconds.

---

## 📄 License
MIT License. Created for the Mani Project.
