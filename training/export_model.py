"""Export a trained Kix PyTorch checkpoint to the C++-readable KIXM format."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from kix_model import KixLanguageModel, ModelConfig
from model_format import validate_kix_model, write_kix_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "kix-byte-transformer-v1":
        raise ValueError("Unsupported Kix checkpoint format")
    config = ModelConfig(**checkpoint["model_config"])
    model = KixLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    result = write_kix_model(model, args.output)
    validation = validate_kix_model(args.output)
    print(f"Exported {result['format']} to {result['path']}")
    print(f"Size: {result['bytes']:,} bytes | tensors: {validation['tensor_count']}")
    print("Native loader format validation: passed")


if __name__ == "__main__":
    main()
