"""Train Kix Video's compact neural motion prior on generated scene tracks."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

INPUT_SIZE = 41
OUTPUT_SIZE = 14
TEXT_FEATURES = 24
LATENT_FEATURES = 8
VOCABULARY = """chicken cat dog robot potato banana pizza toaster astronaut wizard fish bus moon volcano underwater kitchen spoon socks dinosaur toilet sandwich bicycle cloud penguin doctor spaghetti castle microwave ghost duck submarine watermelon jumping sleeping dancing exploding backwards tiny gigantic invisible rubbery confused angry happy square floating purple neon muddy slippery dramatic terrible""".split()


def prompt_features(prompt: str) -> np.ndarray:
    """Hash English word tokens into the same 24 signed features used by Android."""
    features = np.zeros(TEXT_FEATURES, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9']+", prompt.lower())
    for token in tokens:
        value = 2166136261
        for byte in token.encode("utf-8"):
            value ^= byte
            value = (value * 16777619) & 0xFFFFFFFF
        features[value % TEXT_FEATURES] += -1.0 if value & 0x40000000 else 1.0
    features /= max(1.0, math.sqrt(len(tokens)))
    return features


class VideoMotionNetwork(nn.Module):
    """Small MLP that predicts a new actor's visual and motion state per frame."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUT_SIZE, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, OUTPUT_SIZE)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        value = torch.tanh(self.fc1(features))
        value = torch.tanh(self.fc2(value))
        return torch.tanh(self.fc3(value))


def build_training_data(samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Create prompt-conditioned motion examples; no recorded video is used."""
    if samples < 512:
        raise ValueError("samples must be at least 512")
    py_rng = random.Random(seed)
    rng = np.random.default_rng(seed)
    features = np.zeros((samples, INPUT_SIZE), dtype=np.float32)

    for index in range(samples):
        words = [py_rng.choice(VOCABULARY) for _ in range(py_rng.randint(5, 11))]
        features[index, :TEXT_FEATURES] = prompt_features(" ".join(words))
        phase = py_rng.random()
        features[index, 24:28] = (
            math.sin(phase * 2.0 * math.pi),
            math.cos(phase * 2.0 * math.pi),
            math.sin(phase * 4.0 * math.pi),
            math.cos(phase * 4.0 * math.pi),
        )
        features[index, 28:36] = rng.uniform(-1.0, 1.0, LATENT_FEATURES)
        features[index, 36] = py_rng.random()
        features[index, 37 + py_rng.randrange(4)] = 1.0

    # A fixed synthetic scene grammar supplies targets. The student network is
    # initialized independently and must learn this mapping from generated rows.
    teacher_rng = np.random.default_rng(seed + 71)
    text_weights = teacher_rng.normal(0.0, 0.34, (24, OUTPUT_SIZE)).astype(np.float32)
    latent_weights = teacher_rng.normal(0.0, 0.25, (8, OUTPUT_SIZE)).astype(np.float32)
    slot_weights = teacher_rng.normal(0.0, 0.25, (4, OUTPUT_SIZE)).astype(np.float32)
    bias = teacher_rng.normal(0.0, 0.22, OUTPUT_SIZE).astype(np.float32)
    latent = features[:, 28:36]
    raw = (
        features[:, :24] @ text_weights
        + latent @ latent_weights
        + features[:, 37:41] @ slot_weights
        + bias
    )
    phase = np.arctan2(features[:, 24], features[:, 25])
    chaos = features[:, 36]
    targets = np.zeros((samples, OUTPUT_SIZE), dtype=np.float32)
    targets[:, 0] = np.tanh(
        raw[:, 0] + np.sin(phase + raw[:, 1]) * (0.18 + chaos * 0.62) + latent[:, 0] * 0.10
    )
    targets[:, 1] = np.tanh(
        raw[:, 2] + np.cos(phase * 1.5 + raw[:, 3]) * (0.16 + chaos * 0.55) + latent[:, 1] * 0.10
    )
    targets[:, 2] = np.tanh(raw[:, 4] * 0.65 + latent[:, 2] * 0.25)
    targets[:, 3] = np.tanh(raw[:, 5] + np.sin(phase * 2.0 + raw[:, 6]) * (0.15 + chaos * 0.70))
    targets[:, 4] = np.tanh(raw[:, 7])
    targets[:, 5] = np.tanh(raw[:, 8])
    targets[:, 6] = np.tanh(raw[:, 9])
    targets[:, 7:11] = np.tanh(raw[:, 10:14])
    targets[:, 11] = np.tanh(raw[:, 11] + np.sin(phase * 4.0 + raw[:, 12]) * 0.55)
    targets[:, 12] = np.tanh(raw[:, 12] + np.cos(phase * 2.0 + raw[:, 5]) * 0.50)
    targets[:, 13] = np.tanh(raw[:, 13] + chaos * 0.35)
    return features, targets


def train_and_export(
    output: Path,
    steps: int = 1200,
    samples: int = 12000,
    batch_size: int = 128,
    seed: int = 20261220,
) -> dict[str, Any]:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    x_values, y_values = build_training_data(samples, seed)
    split = max(1, int(samples * 0.88))
    x_train = torch.from_numpy(x_values[:split])
    y_train = torch.from_numpy(y_values[:split])
    x_validation = torch.from_numpy(x_values[split:])
    y_validation = torch.from_numpy(y_values[split:])

    model = VideoMotionNetwork()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    model.train()
    initial_validation = F.mse_loss(model(x_validation), y_validation).item()
    for step in range(1, steps + 1):
        indices = torch.randint(0, len(x_train), (batch_size,))
        prediction = model(x_train[indices])
        loss = F.mse_loss(prediction, y_train[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == steps:
            print(f"video model step {step:>5}/{steps} | train batch MSE {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        validation_mse = F.mse_loss(model(x_validation), y_validation).item()

    layers = []
    for layer in (model.fc1, model.fc2, model.fc3):
        layers.append({
            "input_size": layer.in_features,
            "output_size": layer.out_features,
            "weights": layer.weight.detach().cpu().numpy().astype(np.float32).reshape(-1).tolist(),
            "bias": layer.bias.detach().cpu().numpy().astype(np.float32).tolist(),
        })

    payload: dict[str, Any] = {
        "format": "kix-video-motion-mlp-v1",
        "schema_version": 1,
        "input_size": INPUT_SIZE,
        "output_size": OUTPUT_SIZE,
        "hidden_activation": "tanh",
        "output_activation": "tanh",
        "layers": layers,
        "training": {
            "trained_from_scratch": True,
            "dataset": "synthetic-prompt-conditioned-motion-v1",
            "samples": samples,
            "training_samples": split,
            "validation_samples": samples - split,
            "steps": steps,
            "seed": seed,
            "initial_validation_mse": initial_validation,
            "validation_mse": validation_mse,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary.replace(output)
    print(
        f"Exported trained Kix Video model: {output} | samples={samples} | "
        f"validation MSE {initial_validation:.6f} -> {validation_mse:.6f}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    train_and_export(args.output, args.steps, args.samples, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
