"""Supervised instruction tuning of Kix from reviewed conversation JSONL."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

try:
    from byte_tokenizer import ByteTokenizer
    from kix_model import KixLanguageModel, ModelConfig
except ImportError:  # Allows import as training.instruction_tune in unit tests.
    from training.byte_tokenizer import ByteTokenizer
    from training.kix_model import KixLanguageModel, ModelConfig


def encode_conversation(record: dict[str, Any]) -> tuple[list[int], list[bool]]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Each JSONL row must contain a non-empty messages array")
    tokens: list[int] = []
    assistant_targets: list[bool] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Conversation messages must be objects")
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Each message requires role system/user/assistant and string content")
        prefix = ByteTokenizer.encode(f"<|{role}|>\n")
        body = ByteTokenizer.encode(content.strip() + "\n")
        tokens.extend(prefix)
        assistant_targets.extend([False] * len(prefix))
        tokens.extend(body)
        assistant_targets.extend([role == "assistant"] * len(body))
    if not any(assistant_targets):
        raise ValueError("Conversation contains no assistant response to train on")
    return tokens, assistant_targets


def make_windows(tokens: list[int], target_mask: list[bool],
                 block_size: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    windows = []
    for start in range(0, len(tokens) - 1, block_size):
        segment = tokens[start:start + block_size + 1]
        mask_segment = target_mask[start:start + block_size + 1]
        if len(segment) < 2:
            continue
        x = torch.zeros(block_size, dtype=torch.long)
        y = torch.zeros(block_size, dtype=torch.long)
        mask = torch.zeros(block_size, dtype=torch.float32)
        length = len(segment) - 1
        x[:length] = torch.tensor(segment[:-1], dtype=torch.long)
        y[:length] = torch.tensor(segment[1:], dtype=torch.long)
        mask[:length] = torch.tensor(mask_segment[1:], dtype=torch.float32)
        if mask.sum().item() > 0:
            windows.append((x, y, mask))
    return windows


def load_conversations(path: Path, block_size: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    windows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                tokens, mask = encode_conversation(record)
                windows.extend(make_windows(tokens, mask, block_size))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid conversation at line {line_number}: {error}") from error
    if not windows:
        raise ValueError("No assistant-targeted training windows were found")
    return windows


def save_tuned(path: Path, model: KixLanguageModel,
               optimizer: torch.optim.Optimizer, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "kix-byte-transformer-v1",
        "stage": "instruction-tuning",
        "model_config": model.config_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_steps": step,
        "tokenizer": "utf8-byte-v1",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Reviewed JSONL conversations with messages[].")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kix-instruct.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda was set, but CUDA is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()) else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    if base.get("format") != "kix-byte-transformer-v1":
        raise ValueError("Base checkpoint is not a supported Kix checkpoint")
    config = ModelConfig(**base["model_config"])
    windows = load_conversations(args.data, config.block_size)
    model = KixLanguageModel(config).to(device)
    model.load_state_dict(base["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=0.01)
    print(f"Device: {device} | conversations windows: {len(windows)}")
    model.train()
    for step in range(1, args.steps + 1):
        batch = random.choices(windows, k=args.batch_size)
        x = torch.stack([row[0] for row in batch]).to(device)
        y = torch.stack([row[1] for row in batch]).to(device)
        mask = torch.stack([row[2] for row in batch]).to(device)
        logits, _ = model(x)
        losses = F.cross_entropy(
            logits.reshape(-1, config.vocab_size), y.reshape(-1), reduction="none"
        ).view_as(mask)
        loss = (losses * mask).sum() / mask.sum().clamp_min(1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"instruction step {step:>6} | assistant-token loss {loss.item():.4f}")
        if step % 500 == 0 or step == args.steps:
            save_tuned(args.output, model, optimizer, step)
            print(f"Saved instruction-tuned checkpoint: {args.output}")


if __name__ == "__main__":
    main()
