import os
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
if os.environ.get("SPACE_ID"):
    import spaces

import torch
from local_gpu import select_gpu
from gradio.data_classes import FileData
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel

MODEL_ID = "aungzaythant/Howard-0.6B"
MODEL_REVISION = "e599d7f8fd1744dba6f2eb6a3a4a35bf4009620e"
MAX_CHARACTERS = 1000
MAX_CHUNK_CHARACTERS = 140
MAX_CHUNKS = 16
MAX_REFERENCE_BYTES = 15 * 1024 * 1024
MAX_REFERENCE_SECONDS = 30
SAMPLE_RATE = 24_000
TEMP_ROOT = Path(os.environ.get("GRADIO_TEMP_DIR") or (Path(tempfile.gettempdir()) / "gradio")).resolve()

if os.environ.get("SPACE_ID"):
    device = "cuda"
    model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    device, model_dtype = select_gpu(torch)

model_path = snapshot_download(
    MODEL_ID,
    revision=MODEL_REVISION,
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "preprocessor_config.json",
        "speech_tokenizer/*",
        "tokenizer_config.json",
        "vocab.json",
    ],
)
model = Qwen3TTSModel.from_pretrained(
    model_path,
    device_map=device,
    dtype=model_dtype,
    attn_implementation="sdpa",
)

def gpu_duration(chunks, reference_audio_path):
    return min(90, 45 + sum(map(len, chunks)) // 20)


def gpu_or_local(function):
    """Use ZeroGPU on Hugging Face Spaces and run directly elsewhere."""
    if os.environ.get("SPACE_ID"):
        return spaces.GPU(duration=gpu_duration)(function)
    return function


@gpu_or_local
def generate_on_gpu(chunks, reference_audio_path):
    reference, reference_rate = sf.read(reference_audio_path, dtype="float32")
    if reference.ndim == 2:
        reference = reference.mean(axis=1)
    prompt = model.create_voice_clone_prompt(
        ref_audio=(reference, reference_rate),
        ref_text=None,
        x_vector_only_mode=True,
    )
    with torch.inference_mode():
        torch.manual_seed(42)
        return model.generate_voice_clone(
            text=chunks,
            language="Auto",
            voice_clone_prompt=prompt,
            non_streaming_mode=True,
            max_new_tokens=340,
            temperature=0.65,
            top_p=0.90,
            subtalker_temperature=0.15,
        )


def cleanup_upload(path: Path) -> None:
    """Remove only temporary uploads created under Gradio's temporary directory."""
    try:
        resolved = path.resolve()
        resolved.relative_to(TEMP_ROOT)
        resolved.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def generate(chunks: list[str], reference_audio: FileData) -> FileData:
    """Create speech using an uploaded reference voice without a transcript."""
    if not isinstance(chunks, list) or not 1 <= len(chunks) <= MAX_CHUNKS:
        raise gr.Error("Enter the text you want spoken.")
    if any(not isinstance(chunk, str) for chunk in chunks):
        raise gr.Error("Text must be valid strings.")
    chunks = [chunk.strip() for chunk in chunks]
    if not all(chunks):
        raise gr.Error("Please fill in every text section.")
    if sum(map(len, chunks)) > MAX_CHARACTERS:
        raise gr.Error(f"Enter {MAX_CHARACTERS} characters or fewer.")
    if any(len(chunk) > MAX_CHUNK_CHARACTERS for chunk in chunks):
        raise gr.Error(f"Split text into sections of {MAX_CHUNK_CHARACTERS} characters or fewer.")
    if any("\x00" in chunk or any(0xD800 <= ord(char) <= 0xDFFF for char in chunk) for chunk in chunks):
        raise gr.Error("Text contains invalid Unicode characters.")
    if isinstance(reference_audio, FileData):
        uploaded_path = reference_audio.path
    elif isinstance(reference_audio, dict):
        uploaded_path = reference_audio.get("path")
    elif isinstance(reference_audio, (str, os.PathLike)):
        uploaded_path = os.fspath(reference_audio)
    else:
        uploaded_path = getattr(reference_audio, "path", None)
    if not uploaded_path:
        raise gr.Error("Upload a WAV recording of your voice.")

    audio_path = Path(uploaded_path)
    try:
        if audio_path.suffix.lower() != ".wav":
            raise gr.Error("Only WAV audio files are accepted.")
        if not audio_path.is_file() or audio_path.stat().st_size > MAX_REFERENCE_BYTES:
            raise gr.Error("The audio file is missing or exceeds 15 MB.")
        try:
            info = sf.info(str(audio_path))
        except Exception as exc:
            raise gr.Error("Could not read the WAV file. Please check the file.") from exc
        if info.duration < 2 or info.duration > MAX_REFERENCE_SECONDS:
            raise gr.Error("The voice recording must be between 2 and 30 seconds long.")

        wavs, sample_rate = generate_on_gpu(chunks, str(audio_path))
        if sample_rate != SAMPLE_RATE or len(wavs) != len(chunks):
            raise gr.Error("Speech generation failed. Please try again.")
        if any(wav.ndim != 1 or not wav.size or not np.isfinite(wav).all() for wav in wavs):
            raise gr.Error("Speech generation failed. Please try again.")

        pause = np.zeros(SAMPLE_RATE // 6, dtype=np.float32)
        clips = [wavs[0]]
        for wav in wavs[1:]:
            clips.extend((pause, wav))
        audio = np.concatenate(clips)

        output_dir = Path(os.environ.get("GRADIO_TEMP_DIR") or (Path(tempfile.gettempdir()) / "gradio"))
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".wav", delete=False) as file:
            output = Path(file.name)
        try:
            sf.write(output, audio, sample_rate, subtype="PCM_16")
        except Exception:
            output.unlink(missing_ok=True)
            raise
        return FileData(path=str(output), orig_name="voice-speech.wav", mime_type="audio/wav")
    finally:
        cleanup_upload(audio_path)


def speak(text, recording):
    chunks = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not recording:
        raise gr.Error("Upload a WAV recording of your voice.")
    return generate(chunks, FileData(path=str(recording))).path


with gr.Blocks(title="Voice") as demo:
    gr.Markdown(f"# Voice · မြန်မာစာမှ အသံသို့\nGPU · {device}")
    recording = gr.File(label="Your voice · WAV · 2–30 seconds", file_types=[".wav"])
    script = gr.Textbox(label="Text · up to 140 characters per line, 1000 total", lines=5)
    button = gr.Button("အသံထုတ်ရန်", variant="primary")
    output = gr.Audio(label="Generated speech", interactive=False)
    gr.api(generate, api_name="generate", concurrency_id="gpu", concurrency_limit=1, time_limit=120)
    button.click(speak, [script, recording], output, api_visibility="private",
                 concurrency_id="gpu", concurrency_limit=1)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1",
        ssr_mode=False,
        share=os.environ.get("COLAB_RELEASE_TAG") is not None,
    )
