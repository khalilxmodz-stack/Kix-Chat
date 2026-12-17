"""Train Kix from random initialization with GPU mixed precision and resumable checkpoints."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import torch

from byte_tokenizer import ByteTokenizer
from kix_model import KixLanguageModel, ModelConfig


def get_batch(data: torch.Tensor, batch_size: int, block_size: int,
              device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if data.numel() <= block_size:
        raise ValueError("training split must contain more bytes than block_size")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(model: KixLanguageModel, train_data: torch.Tensor,
                  validation_data: torch.Tensor, batch_size: int,
                  block_size: int, device: torch.device,
                  iterations: int = 10) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    results = []
    for split in (train_data, validation_data):
        values = []
        for _ in range(iterations):
            x, y = get_batch(split, batch_size, block_size, device)
            _, loss = model(x, y)
            assert loss is not None
            values.append(float(loss.item()))
        results.append(sum(values) / len(values))
    model.train(was_training)
    return results[0], results[1]


def save_checkpoint(path: Path, model: KixLanguageModel,
                    optimizer: torch.optim.Optimizer, step: int,
                    best_validation: float, config: ModelConfig,
                    device: torch.device) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "kix-byte-transformer-v1",
        "stage": "pretraining",
        "model_config": model.config_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_steps": step,
        "best_validation_loss": best_validation,
        "tokenizer": "utf8-byte-v1",
        "rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if device.type == "cuda":
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/curated_corpus.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/kix-pretrain.pt"))
    parser.add_argument("--resume", type=Path, help="Resume an existing Kix checkpoint.")
    parser.add_argument("--steps", type=int, default=10000,
                        help="Total optimizer steps, not additional steps after resume.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--embedding-size", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--require-cuda", action="store_true",
                        help="Fail rather than silently training on CPU.")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in ("steps", "batch_size", "gradient_accumulation",
                 "checkpoint_interval", "log_interval"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda was set, but CUDA is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if args.precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 training requires CUDA; use fp32 or bf16 on CPU")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        print("Warning: this GPU has no native BF16 support; falling back to FP16.")
        args.precision = "fp16"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    if not args.data.is_file():
        raise FileNotFoundError(f"Training corpus not found: {args.data}")
    raw = args.data.read_text(encoding="utf-8")
    encoded = ByteTokenizer.encode(raw)
    if len(encoded) < args.block_size * 2 + 2:
        raise ValueError("Corpus is too small for the selected block size.")
    tokens = torch.tensor(encoded, dtype=torch.long)
    split = int(0.98 * len(tokens))
    train_data, validation_data = tokens[:split], tokens[split:]
    if validation_data.numel() <= args.block_size:
        raise ValueError("Validation split is too small; add more corpus data.")

    config = ModelConfig(
        vocab_size=ByteTokenizer.vocab_size, block_size=args.block_size,
        n_layer=args.layers, n_head=args.heads, n_embd=args.embedding_size,
        dropout=0.1,
    )
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "kix-byte-transformer-v1":
            raise ValueError("Unsupported resume checkpoint format")
        config = ModelConfig(**checkpoint["model_config"])
        if config.block_size != args.block_size and args.block_size != 256:
            raise ValueError("Resume checkpoint block_size differs from requested value")
    config.validate()
    model = KixLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    start_step, best_validation = 0, float("inf")
    if args.resume:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint.get("training_steps", 0))
        best_validation = float(checkpoint.get("best_validation_loss", float("inf")))
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"])
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        if device.type == "cuda" and "cuda_rng_state_all" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])

    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda" and args.precision == "fp16")
    )
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    print(f"Device: {device} | precision: {args.precision}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training bytes: {len(train_data):,} | validation bytes: {len(validation_data):,}")
    print(f"Starting at optimizer step {start_step}; target {args.steps}")

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        for _ in range(args.gradient_accumulation):
            x, y = get_batch(train_data, args.batch_size, config.block_size, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=(device.type == "cuda" and args.precision != "fp32")):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / args.gradient_accumulation
            scaler.scale(scaled_loss).backward()
            last_loss = loss
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_interval == 0 or step == 1 or step == args.steps:
            train_loss, validation_loss = estimate_loss(
                model, train_data, validation_data, args.batch_size,
                config.block_size, device,
            )
            best_validation = min(best_validation, validation_loss)
            print(f"step {step:>8} | batch {float(last_loss):.4f} | "
                  f"train {train_loss:.4f} | val {validation_loss:.4f}")
        if step % args.checkpoint_interval == 0 or step == args.steps:
            save_checkpoint(args.output, model, optimizer, step,
                            best_validation, config, device)
            print(f"Saved resumable checkpoint: {args.output} (step {step})")


if __name__ == "__main__":
    main()
