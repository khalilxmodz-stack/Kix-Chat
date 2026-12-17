"""Train Kix's experimental byte-level Transformer from random initialization."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from byte_tokenizer import ByteTokenizer
from kix_model import KixLanguageModel, ModelConfig


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if data.numel() <= block_size:
        raise ValueError("training split must contain more bytes than block_size")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,))
    inputs = torch.stack([data[start : start + block_size] for start in starts])
    targets = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return inputs.to(device), targets.to(device)


@torch.no_grad()
def estimate_loss(
    model: KixLanguageModel,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    iterations: int = 10,
) -> tuple[float, float]:
    model.eval()
    results: list[float] = []
    for split in (train_data, validation_data):
        losses = []
        for _ in range(iterations):
            inputs, targets = get_batch(split, batch_size, block_size, device)
            _, loss = model(inputs, targets)
            assert loss is not None
            losses.append(float(loss.item()))
        results.append(sum(losses) / len(losses))
    model.train()
    return results[0], results[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/bootstrap_corpus.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/kix-0.1.pt"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--embedding-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.log_interval < 1:
        raise ValueError("steps, batch-size, and log-interval must be positive")
    if not args.data.is_file():
        raise FileNotFoundError(f"Training corpus not found: {args.data}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    text = args.data.read_text(encoding="utf-8")
    encoded = ByteTokenizer.encode(text)
    if len(encoded) < args.block_size * 2 + 2:
        raise ValueError(
            "Corpus is too small for the selected block size; add more licensed text "
            "or reduce --block-size."
        )

    all_tokens = torch.tensor(encoded, dtype=torch.long)
    split_index = int(0.9 * len(all_tokens))
    train_data = all_tokens[:split_index]
    validation_data = all_tokens[split_index:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = ModelConfig(
        vocab_size=ByteTokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.layers,
        n_head=args.heads,
        n_embd=args.embedding_size,
        dropout=0.1,
    )
    config.validate()
    model = KixLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training bytes: {len(train_data):,}; validation bytes: {len(validation_data):,}")

    for step in range(1, args.steps + 1):
        inputs, targets = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(inputs, targets)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            train_loss, validation_loss = estimate_loss(
                model,
                train_data,
                validation_data,
                args.batch_size,
                args.block_size,
                device,
            )
            print(
                f"step {step:>6} | train loss {train_loss:.4f} "
                f"| validation loss {validation_loss:.4f}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "kix-byte-transformer-v1",
            "model_config": model.config_dict(),
            "model_state_dict": model.state_dict(),
            "training_steps": args.steps,
            "tokenizer": "utf8-byte-v1",
        },
        args.output,
    )
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
