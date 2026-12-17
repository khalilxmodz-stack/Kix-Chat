"""Compare greedy generation in PyTorch with the native C++ inference runtime."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import torch

from byte_tokenizer import ByteTokenizer
from kix_model import KixLanguageModel, ModelConfig
from model_format import write_kix_model, write_kix_quantized_model


def python_greedy(model: KixLanguageModel, prompt: str, count: int) -> bytes:
    tokens = ByteTokenizer.encode(prompt)
    generated: list[int] = []
    model.eval()
    with torch.no_grad():
        for _ in range(count):
            context = tokens[-model.config.block_size:]
            input_ids = torch.tensor([context], dtype=torch.long)
            logits, _ = model(input_ids)
            next_token = int(torch.argmax(logits[0, -1]).item())
            generated.append(next_token)
            tokens.append(next_token)
    return bytes(generated)


def quantized_reference(model: KixLanguageModel, bits: int) -> KixLanguageModel:
    """Build a PyTorch reference with the same symmetric weight quantization."""
    reference = KixLanguageModel(model.config).eval()
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    qmax = 127 if bits == 8 else 7
    for name, value in state.items():
        if value.ndim == 2:
            maximum = float(value.abs().max().item())
            scale = maximum / qmax if maximum > 0.0 else 1.0
            state[name] = torch.round(value / scale).clamp(-qmax, qmax) * scale
    reference.load_state_dict(state, strict=True)
    return reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    if not args.binary.is_file():
        raise FileNotFoundError(f"Native inference CLI not found: {args.binary}")

    torch.manual_seed(20261217)
    config = ModelConfig(
        vocab_size=256,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    model = KixLanguageModel(config).eval()

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        prompts = ["Kix:", "مرحبا", "Local AI"]
        formats = [
            ("fp32", model, lambda path: write_kix_model(model, path)),
            ("int8", quantized_reference(model, 8),
             lambda path: write_kix_quantized_model(model, path, bits=8)),
            ("int4", quantized_reference(model, 4),
             lambda path: write_kix_quantized_model(model, path, bits=4)),
        ]
        for name, reference, exporter in formats:
            model_path = root / f"parity-{name}.kix"
            exporter(model_path)
            for prompt in prompts:
                expected = python_greedy(reference, prompt, 8)
                result = subprocess.run(
                    [str(args.binary.resolve()), str(model_path), prompt, "8"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                actual = bytes.fromhex(result.stdout.strip())
                if actual != expected:
                    raise AssertionError(
                        f"Native/{name} PyTorch mismatch for {prompt!r}: "
                        f"expected={expected.hex()} actual={actual.hex()}"
                    )
    print("PyTorch ↔ C++ greedy token parity: passed (FP32/INT8/INT4, 3 prompts × 8 tokens)")


if __name__ == "__main__":
    main()
