# Japanese Subtitle Generator (English & Bangla)

A **100% local, GPU-accelerated** subtitle generator that transcribes Japanese videos/anime with `faster-whisper` and translates dialogue into **natural spoken English** and **everyday cholito Bangla (চলিত বাংলা)** using a local uncensored LLM (`llama.cpp` + `Gemma-3-12B-it-abliterated`).

No cloud API keys, no usage limits, and no internet required after setup.

---

## Features

- **100% Local & Private** — Runs completely on your PC (tuned for NVIDIA GPUs such as RTX 3060 12 GB).
- **Separate Language Modes** — Choose interactively or via `--lang`:
  - `[1]` English only (`.en.ass` / `.en.srt`)
  - `[2]` Bangla only (`.bn.ass` / `.bn.srt`)
  - `[3]` Both English & Bangla (separate files)
- **Natural Tone & Pronoun Matching** — Uses context-windowed batching (24 lines + 6 prior lines) so character pronouns, gender, and Bangla register (`তুই / তুমি / আপনি`) stay consistent across scenes.
- **Pure Bengali Script Cleanup** — Automatically strips stray non-Bengali characters from Bangla lines and normalizes Unicode (`NFC`).
- **Low-Volume & Whisper Recall** — Extracts audio with FFmpeg dynamic loudness normalization (`dynaudnorm`) and defaults to `vad_filter=False` so quiet/whispered or BGM-covered voices aren't dropped.
- **Interactive Terminal Selector** — Pick videos by number, drag-and-drop/paste a path, browse folders, or press `g` for a GUI file picker.
- **Resume-Safe Caching**
  - Japanese transcript cached to `<video>.ja.json` so re-translating skips Whisper.
  - LLM translation saved incrementally after every chunk (`<video>.tr.json`, `<video>.en.tr.json`, or `<video>.bn.tr.json`) so interrupted runs resume automatically.
- **PermissionError Fallback** — If a subtitle file is locked by a video player or in a protected folder, automatically saves to `<video>_new.<ext>` or `.\output\` and prints the exact path.
- **Optional NLLB Fallback** — Supports `--backend nllb` if you prefer `facebook/nllb-200-*` over `llama.cpp`.

---

## Project Structure

```text
Japanese-sub-generator/
├── select_and_sub_local.py   # Main script (CLI + interactive terminal picker)
├── requirements.txt          # Python dependencies (excluding CUDA PyTorch)
├── .gitignore                # Ignores venv, models, llama_cpp, outputs, videos
├── README.md                 # Documentation
├── LICENSE                   # MIT License
├── llama_cpp/                # (Downloaded locally, ignored by git) llama-server.exe + CUDA DLLs
├── models/                   # (Downloaded locally, ignored by git) GGUF model file
└── output/                   # (Created only if fallback save is needed, ignored by git)
```

---

## Prerequisites

- **Windows 10/11** (x64) — Linux/macOS also work with a native `llama-server` build and `--llama-server` flag.
- **Python 3.10+**
- **FFmpeg** installed and available in `PATH` (`ffmpeg -version`).
- **NVIDIA GPU** with **12 GB VRAM recommended** (for `Gemma-3-12B-it-abliterated` `Q4_K_M`, ~6.8 GB).
  - For 6–8 GB VRAM GPUs, use a smaller GGUF (e.g. Q3/Q4 7B–8B) or pass `--gpu-layers` to offload partially.

---

## Setup Guide (Step by Step)

### 1. Clone the repository
```powershell
git clone https://github.com/FahiimReza/Japanese-sub-generator.git
cd Japanese-sub-generator
```

### 2. Create a virtual environment and install dependencies
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip

# Install PyTorch with CUDA 12.4 (skip/adjust if using CPU or another CUDA version)
.\venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install project packages
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Download `llama.cpp` (Windows CUDA 12.4)
Download the latest Windows CUDA 12.4 binaries and CUDA runtime DLLs from:
- https://github.com/ggml-org/llama.cpp/releases

Extract **both** zip files into `.\llama_cpp\` so that `.\llama_cpp\llama-server.exe` and `cudart64_12.dll` / `cublas64_12.dll` sit in the same folder:
- `llama-<build>-bin-win-cuda-12.4-x64.zip`
- `cudart-llama-bin-win-cuda-12.4-x64.zip`

Verify it works:
```powershell
.\llama_cpp\llama-server.exe --version
```

### 4. Download the default GGUF model
Download `mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf` (~6.8 GB) into `.\models\`:

```powershell
New-Item -ItemType Directory -Force -Path "models" | Out-Null
curl.exe -L --fail -C - `
  -o "models\mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf" `
  "https://huggingface.co/bartowski/mlabonne_gemma-3-12b-it-abliterated-GGUF/resolve/main/mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf"
```

---

## Usage

### Interactive mode (1 command)
```powershell
.\venv\Scripts\python.exe select_and_sub_local.py
```

1. Select a video from the numbered list (or paste/drag a video or folder path, or press `g` for GUI picker).
2. Choose subtitle language:
   ```text
   Select subtitle language:
     [1] English only
     [2] Bangla only
     [3] Both (English + Bangla) [default]
   ```
3. Wait for Whisper transcription → local `llama.cpp` translation → subtitle save.

Outputs are saved next to your video (e.g. `episode.en.ass`, `episode.en.srt`, `episode.bn.ass`, `episode.bn.srt`).

### Common examples
```powershell
# Start terminal picker in a specific folder
.\venv\Scripts\python.exe select_and_sub_local.py --dir "D:\Anime"

# Run directly on a file with Bangla only
.\venv\Scripts\python.exe select_and_sub_local.py "D:\Anime\ep01.mp4" --lang 2

# Ignore cached translation checkpoint and re-translate from scratch
.\venv\Scripts\python.exe select_and_sub_local.py --retranslate

# Ignore cached .ja.json transcript and re-run Whisper
.\venv\Scripts\python.exe select_and_sub_local.py --retranscribe

# Faster batched Whisper with sensitive VAD (may miss very quiet whispers)
.\venv\Scripts\python.exe select_and_sub_local.py --fast-vad

# Use legacy NLLB translation backend instead of llama.cpp
.\venv\Scripts\python.exe select_and_sub_local.py --backend nllb --nllb-model facebook/nllb-200-distilled-1.3B
```

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `video` | *(prompt)* | Path to video file. Opens terminal selector if omitted. |
| `--dir DIR` | current folder | Folder to list videos from in terminal selector. |
| `--gui` | `False` | Use GUI file picker instead of terminal selector. |
| `--lang` | *(prompt)* | `1`/`en` (English), `2`/`bn` (Bangla), or `3`/`both`. |
| `--backend` | `llm` | `llm` (local `llama.cpp`) or `nllb` (Transformers NLLB). |
| `--llama-server` | `.\llama_cpp\llama-server.exe` | Path to `llama-server` binary. |
| `--llm-model` | `.\models\mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf` | Path to GGUF model. |
| `--chunk-size` | `24` | Number of lines per LLM request. |
| `--context-lines` | `6` | Previous lines included for tone/pronoun consistency. |
| `--ctx-size` | `8192` | `llama-server` context window size. |
| `--gpu-layers` | `99` | Number of LLM layers offloaded to GPU (`-ngl`). |
| `--whisper-model` | `large-v3-turbo` | `faster-whisper` model name (e.g. `large-v3`, `large-v3-turbo`). |
| `--fast-vad` | `False` | Enable batched Whisper with sensitive VAD (`threshold=0.15`). |
| `--bn-font` | `Nirmala UI` (Win) / `Noto Sans Bengali` | Font name written to `.bn.ass` style. |
| `--no-srt` | `False` | Write `.ass` only (skip `.srt`). |
| `--retranscribe` | `False` | Ignore cached `<video>.ja.json` and run Whisper again. |
| `--retranslate` | `False` | Ignore cached `<video>.tr.json` checkpoint and re-translate. |
| `--nllb-model` | `facebook/nllb-200-distilled-1.3B` | Hugging Face model ID when `--backend nllb` is used. |
| `--bn-mode` | `pivot` | For NLLB backend: `pivot` (`JA→EN→BN`) or `direct` (`JA→BN`). |
| `--batch-size` | `16` | Batch size for `--fast-vad` and NLLB backend. |
| `--beams` | `4` | Beam search size for NLLB backend. |

---

## Caching, Resuming & File Safety

- **Japanese transcript cache:** Saved to `<video>.ja.json` right after Whisper finishes. Re-running skips transcription unless `--retranscribe` is passed.
- **Translation checkpoints:** Saved atomically after every LLM chunk:
  - Both: `<video>.tr.json`
  - English only: `<video>.en.tr.json`
  - Bangla only: `<video>.bn.tr.json`
  If a run crashes or is stopped with `Ctrl+C`, re-running automatically resumes from the last completed chunk.
- **Locked/protected folders:** On `PermissionError`, the script logs the exact folder and filename and falls back to `<video>_new.<ext>` or `.\output\<filename>`.

---

## Troubleshooting

- **`ffmpeg` not found:** Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) and restart your terminal.
- **Bangla renders as boxes (`□□□`):** Make sure `Nirmala UI` (built into Windows) or `Noto Sans Bengali` is installed, or pass `--bn-font "Your Bengali Font"`.
- **CUDA out of memory:** Lower `--gpu-layers` (e.g. `25`), lower `--ctx-size 4096`, or use a smaller GGUF model.
- **Very quiet dialogue missed:** Run with `--retranscribe` (without `--fast-vad`). The script already applies `dynaudnorm` and disables VAD by default for maximum recall.
- **Missing CUDA DLLs in `llama-server`:** Make sure both the `llama-bin` zip and the `cudart-llama-bin` zip are extracted into the exact same `llama_cpp/` folder.

---

## Credits

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [pysubs2](https://github.com/tkarabela/pysubs2)
- Quantized GGUF model by [bartowski](https://huggingface.co/bartowski/mlabonne_gemma-3-12b-it-abliterated-GGUF) (based on `mlabonne/gemma-3-12b-it-abliterated`)

## License

Released under the [MIT License](LICENSE).
