"""Memory-mapped, resumable Kix pretraining from UTF-8 bytes."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from kix_model import KixLanguageModel, ModelConfig
except ImportError:
    from training.kix_model import KixLanguageModel, ModelConfig


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample tiny batches from a uint8 memory map; never copy the whole corpus."""
    if data.ndim != 1 or data.dtype != np.uint8:
        raise TypeError("training data must be a one-dimensional uint8 byte array")
    if data.size <= block_size:
        raise ValueError("training split must contain more bytes than block_size")
    generator = rng or np.random.default_rng()
    starts = generator.integers(0, data.size - block_size, size=batch_size)
    batch = np.empty((batch_size, block_size + 1), dtype=np.uint8)
    for row, start in enumerate(starts):
        offset = int(start)
        batch[row] = data[offset:offset + block_size + 1]
    x = torch.from_numpy(batch[:, :-1].astype(np.int64, copy=False)).to(
        device, non_blocking=True
    )
    y = torch.from_numpy(batch[:, 1:].astype(np.int64, copy=False)).to(
        device, non_blocking=True
    )
    return x, y


@torch.inference_mode()
def estimate_loss(
    model: KixLanguageModel,
    train_data: np.ndarray,
    validation_data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
    rng: np.random.Generator,
    iterations: int = 10,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    results: list[float] = []
    for split in (train_data, validation_data):
        values: list[float] = []
        for _ in range(iterations):
            x, y = get_batch(split, batch_size, block_size, device, rng)
            _, loss = model(x, y)
            assert loss is not None
            values.append(float(loss.item()))
        results.append(sum(values) / len(values))
    model.train(was_training)
    return results[0], results[1]


def max_rss_bytes() -> int | None:
    try:
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS reports bytes.
        return value if __import__("sys").platform == "darwin" else value * 1024
    except (ImportError, OSError, ValueError):
        return None


def memory_snapshot(device: torch.device) -> dict[str, int | None]:
    return {
        "process_max_rss_bytes": max_rss_bytes(),
        "cuda_allocated_bytes": (
            int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else None
        ),
        "cuda_peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "cuda_reserved_bytes": (
            int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else None
        ),
    }


def append_metrics(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(
    path: Path,
    model: KixLanguageModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    best_validation: float,
    config: ModelConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "kix-byte-transformer-v1",
        "stage": "pretraining",
        "model_config": model.config_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "training_steps": step,
        "best_validation_loss": best_validation,
        "tokenizer": "utf8-byte-v1",
        "rng_state": torch.get_rng_state(),
        "numpy_rng_state": rng.bit_generator.state,
        "python_rng_state": random.getstate(),
        "training_options": {
            "sdpa": model.use_sdpa,
            "gradient_checkpointing": model.gradient_checkpointing,
        },
    }
    if device.type == "cuda":
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/clean_corpus.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/kix-pretrain.pt"))
    parser.add_argument("--metrics", type=Path, default=None,
                        help="JSONL metrics file (defaults to OUTPUT.metrics.jsonl).")
    parser.add_argument("--resume", type=Path, help="Resume an existing Kix checkpoint.")
    parser.add_argument("--steps", type=int, default=10000,
                        help="Total optimizer steps, not additional steps after resume.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--embedding-size", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Trade extra compute for lower activation memory.")
    parser.add_argument("--sdpa", action="store_true",
                        help="Use PyTorch scaled-dot-product attention when available.")
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--eval-iterations", type=int, default=10)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--require-cuda", action="store_true",
                        help="Fail rather than silently training on CPU.")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in ("steps", "batch_size", "gradient_accumulation",
                 "checkpoint_interval", "log_interval", "eval_iterations"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if not 0.0 < args.validation_fraction < 0.5:
        raise ValueError("validation-fraction must be between 0 and 0.5")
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
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    if not args.data.is_file():
        raise FileNotFoundError(f"Training corpus not found: {args.data}")
    byte_count = args.data.stat().st_size
    if byte_count == 0:
        raise ValueError("Training corpus is empty.")
    # A UTF-8 byte tokenizer is identity on the corpus file: mmap avoids keeping
    # raw text + Python integers + a second full LongTensor in host RAM.
    tokens = np.memmap(args.data, dtype=np.uint8, mode="r")
    split = int((1.0 - args.validation_fraction) * tokens.size)
    train_data, validation_data = tokens[:split], tokens[split:]
    if train_data.size <= args.block_size or validation_data.size <= args.block_size:
        raise ValueError("Train/validation split is too small for the selected block size.")

    config = ModelConfig(
        vocab_size=256, block_size=args.block_size,
        n_layer=args.layers, n_head=args.heads, n_embd=args.embedding_size,
        dropout=0.1,
    )
    checkpoint: dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "kix-byte-transformer-v1":
            raise ValueError("Unsupported resume checkpoint format")
        config = ModelConfig(**checkpoint["model_config"])
        if config.block_size != args.block_size and args.block_size != 256:
            raise ValueError("Resume checkpoint block_size differs from requested value")
    config.validate()
    model = KixLanguageModel(config).to(device)
    model.use_sdpa = bool(args.sdpa)
    model.gradient_checkpointing = bool(args.gradient_checkpointing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
        foreach=False,
    )
    start_step, best_validation = 0, float("inf")
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint.get("training_steps", 0))
        best_validation = float(checkpoint.get("best_validation_loss", float("inf")))
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"])
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        if "numpy_rng_state" in checkpoint:
            np_rng.bit_generator.state = checkpoint["numpy_rng_state"]
        if device.type == "cuda" and "cuda_rng_state_all" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])

    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda" and args.precision == "fp16")
    )
    if checkpoint is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    metrics_path = args.metrics or args.output.with_suffix(args.output.suffix + ".metrics.jsonl")
    print(f"Device: {device} | precision: {args.precision} | sdpa: {args.sdpa}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Memory-mapped corpus: {byte_count:,} bytes (no full in-memory token copy)")
    print(f"Train bytes: {train_data.size:,} | validation bytes: {validation_data.size:,}")
    print(f"Gradient checkpointing: {args.gradient_checkpointing}")
    print(f"Starting at optimizer step {start_step}; target {args.steps}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    last_log_time = time.monotonic()
    for step in range(start_step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        last_loss: torch.Tensor | None = None
        for _ in range(args.gradient_accumulation):
            x, y = get_batch(
                train_data, args.batch_size, config.block_size, device, np_rng
            )
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype,
                enabled=(device.type == "cuda" and args.precision != "fp32"),
            ):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / args.gradient_accumulation
            scaler.scale(scaled_loss).backward()
            last_loss = loss
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        should_log = step % args.log_interval == 0 or step == 1 or step == args.steps
        if should_log:
            train_loss, validation_loss = estimate_loss(
                model, train_data, validation_data, args.batch_size,
                config.block_size, device, np_rng, args.eval_iterations,
            )
            best_validation = min(best_validation, validation_loss)
            elapsed = time.monotonic() - last_log_time
            record: dict[str, Any] = {
                "step": step,
                "batch_loss": float(last_loss.item()) if last_loss is not None else None,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "best_validation_loss": best_validation,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds_since_previous_log": elapsed,
                "corpus_bytes": byte_count,
                **memory_snapshot(device),
            }
            append_metrics(metrics_path, record)
            print(
                f"step {step:>8} | batch {record['batch_loss']:.4f} | "
                f"train {train_loss:.4f} | val {validation_loss:.4f} | "
                f"RAM max {record['process_max_rss_bytes']} | "
                f"VRAM peak {record['cuda_peak_allocated_bytes']}"
            )
            last_log_time = time.monotonic()

        if step % args.checkpoint_interval == 0 or step == args.steps:
            save_checkpoint(
                args.output, model, optimizer, scaler, step,
                best_validation, config, device, np_rng,
            )
            print(f"Saved resumable checkpoint: {args.output} (step {step})")


if __name__ == "__main__":
    main()
