"""Check the local PyTorch GPU before downloading model weights."""


def select_gpu(torch):
    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        device = f"cuda:{index}"
        name = torch.cuda.get_device_name(index)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    elif torch.backends.mps.is_available():
        device, name, dtype = "mps", "Apple Metal", torch.float32
    else:
        raise RuntimeError(
            f"No usable GPU found by PyTorch {torch.__version__}. "
            "For NVIDIA, check nvidia-smi and install CUDA PyTorch as shown in README.md. "
            "On Apple Silicon use native arm64 Python with MPS."
        )
    print(f"Voice GPU: {name} ({device}, {dtype})", flush=True)
    probe = torch.ones((8, 8), device=device, dtype=dtype)
    if (probe @ probe)[0, 0].item() != 8:
        raise RuntimeError("GPU calculation failed.")
    return device, dtype


if __name__ == "__main__":
    import torch

    select_gpu(torch)
    print("GPU check passed.")
