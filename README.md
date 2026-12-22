---
title: Voice
description: Burmese text-to-speech with your own voice recording
sdk: gradio
sdk_version: "6.15.0"
python_version: "3.12.12"
app_file: gpu_app.py
license: apache-2.0
models:
  - aungzaythant/Howard-0.6B
---

# Voice — Burmese Text-to-Speech

Voice uses Howard 0.6B to read Burmese text, including Burmese-English mixed text. Upload a WAV recording of your own voice, enter the text you want spoken, and download the generated WAV. The app uses Qwen's x-vector-only cloning mode, so it does not ask for a transcript of the uploaded recording; voice similarity may be lower than transcript-assisted cloning.

## Quick start on your computer

Download [the GPU branch ZIP](https://github.com/htet-creates/Voice/archive/refs/heads/gpu-local.zip) and extract it to a short, writable path such as `C:\Voice`. Install 64-bit Python 3.12 and update your NVIDIA driver for CUDA 12.8. The first run needs internet access and several GB of free disk space for PyTorch and the model (about 2.5 GB of weights).

- **Windows x64 + NVIDIA** — Double-click `Start-Voice.bat`. Keep the terminal open. No PowerShell activation or Git is required.
- **Linux x86-64 + NVIDIA or Apple Silicon Mac** — Run `bash start-voice.sh` from the extracted folder. Mac support is experimental.

The launcher creates a separate environment, installs packages once, checks the GPU and opens the local app in your browser. If the browser stays closed, open the localhost URL printed in the terminal. Upload a 2–30 second WAV, type Burmese text and press **အသံထုတ်ရန်**. Use the download control in the audio player to save the WAV. Stop with Ctrl+C.

If installation fails, check the first error in the console. On Windows, enable long paths in the Python installer if you see a path length error. If the GPU check fails, run `nvidia-smi` and check the driver. If the model download is interrupted, restart the launcher to reuse the cache. To rebuild packages, rename the `.voice-env` folder and restart. SoX and flash-attn warnings can appear on startup. Howard uses the 12 Hz tokenizer and PyTorch SDPA.

## Manual local installation

Run these commands on the computer with the GPU. A browser connected to Colab or Spaces uses the server's GPU. Install Python 3.12. For NVIDIA on Windows or Linux, update the driver and check that `nvidia-smi` shows your card.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS instead
# source .venv/bin/activate
```

For NVIDIA install the CUDA 12.8 wheels first (requires a compatible driver).

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

On Apple Silicon use native arm64 Python and skip the CUDA command. MPS support is experimental. On supported AMD Linux systems install the matching PyTorch 2.8 ROCm wheels first. ROCm also uses the torch.cuda interface.

```bash
python -m pip install -r requirements-local.txt
python local_gpu.py
python gpu_app.py
```

The check prints the GPU and runs a small matrix multiplication. The app repeats it before downloading Howard. There is no automatic CPU fallback. Open the localhost URL printed by Gradio. Use one section per line (up to 16 lines). To select a second NVIDIA card set `$env:CUDA_VISIBLE_DEVICES="1"` in PowerShell or `export CUDA_VISIBLE_DEVICES=1` on Linux before starting Python.

## Quick run in Google Colab

Open the prepared notebook directly in Colab: [Voice Burmese TTS](https://colab.research.google.com/github/htet-creates/Voice/blob/gpu-local/Voice_Colab.ipynb).

1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Run the following in a notebook cell. This downloads the repository and model, installs dependencies, and starts the app:

```bash
!git clone --branch gpu-local https://github.com/htet-creates/Voice.git
%cd Voice
!pip install -r requirements-local.txt
!python gpu_app.py
```

4. When the server starts, open the `gradio.live` link printed in the output. Leave the notebook running while using the app. Running in Colab avoids this app's Hugging Face ZeroGPU quota, but it does not provide unlimited free GPU use: free Colab access, GPU availability, and session duration are limited and controlled by Google. The notebook must stay running while the app is in use.

## Uploading a voice reference

- WAV files only; use a clear recording between 2 and 30 seconds.
- No transcript of the uploaded recording is required. The app uses x-vector-only mode; voice similarity may be lower than when a reference transcript is provided.
- Use your own voice or a voice for which you have explicit permission.
- You can reuse the recording for multiple generations. Gradio checks its tracked temporary files every ten minutes and removes entries older than an hour. Local temporary files may persist after shutdown.
- Disclose that generated speech is AI-generated when listeners could mistake it for a real recording.

## License and attribution

The app and Howard 0.6B are distributed under Apache License 2.0. Include `LICENSE`, `NOTICE`, and `UPSTREAM-LICENSE.txt` when redistributing. Upstream Qwen materials remain subject to their applicable license. Model: [Howard 0.6B](https://huggingface.co/aungzaythant/Howard-0.6B).
