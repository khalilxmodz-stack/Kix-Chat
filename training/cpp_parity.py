"""Compare greedy generation in PyTorch with the native C++ inference runtime."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import torch

from byte_tokenizer import ByteTokenizer
from kix_model import KixLanguageModel, ModelConfig
from model_format import write_kix_model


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
        model_path = Path(directory) / "parity.kix"
        write_kix_model(model, model_path)
        prompts = ["Kix:", "مرحبا", "Local AI"]
        for prompt in prompts:
            expected = python_greedy(model, prompt, 8)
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
                    f"Native/PyTorch mismatch for {prompt!r}: "
                    f"expected={expected.hex()} actual={actual.hex()}"
                )
    print("PyTorch ↔ C++ greedy token parity: passed (3 prompts × 8 tokens)")


if __name__ == "__main__":
    main()
