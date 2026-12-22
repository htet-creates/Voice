#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=.voice-env/bin/python
if [[ ! -x "$py" ]]; then
    python3.12 -m venv .voice-env
fi
if [[ ! -f .voice-env/local-v1.ok ]]; then
    case "$(uname -s)" in
        Linux)
            "$py" -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
            ;;
        Darwin)
            if [[ "$(uname -m)" != arm64 ]]; then
                echo 'Use native arm64 Python on Apple Silicon.' >&2
                exit 1
            fi
            ;;
        *) echo 'Use Start-Voice.bat on Windows.' >&2; exit 1 ;;
    esac
    "$py" -m pip install -r requirements-local.txt
    "$py" -m pip check
    touch .voice-env/local-v1.ok
fi
"$py" local_gpu.py
export VOICE_OPEN_BROWSER=1
exec "$py" gpu_app.py
