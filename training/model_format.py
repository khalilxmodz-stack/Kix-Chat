"""Writer and validator for the portable KIXM v1 model format."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

MAGIC = b"KIXM"
VERSION = 1
ENDIAN_MARKER = 0x01020304
DTYPE_FLOAT32 = 1
MAX_MODEL_BYTES = 1024 * 1024 * 1024


def expected_tensor_shapes(config: dict[str, int | float]) -> dict[str, tuple[int, ...]]:
    vocab = int(config["vocab_size"])
    width = int(config["n_embd"])
    layers = int(config["n_layer"])
    block = int(config["block_size"])
    shapes: dict[str, tuple[int, ...]] = {
        "token_embedding.weight": (vocab, width),
        "position_embedding.weight": (block, width),
        "final_norm.weight": (width,),
        "final_norm.bias": (width,),
    }
    for layer in range(layers):
        prefix = f"blocks.{layer}."
        shapes.update({
            prefix + "ln_attention.weight": (width,),
            prefix + "ln_attention.bias": (width,),
            prefix + "attention.qkv.weight": (3 * width, width),
            prefix + "attention.qkv.bias": (3 * width,),
            prefix + "attention.projection.weight": (width, width),
            prefix + "attention.projection.bias": (width,),
            prefix + "ln_feed_forward.weight": (width,),
            prefix + "ln_feed_forward.bias": (width,),
            prefix + "feed_forward.network.0.weight": (4 * width, width),
            prefix + "feed_forward.network.0.bias": (4 * width,),
            prefix + "feed_forward.network.2.weight": (width, 4 * width),
            prefix + "feed_forward.network.2.bias": (width,),
        })
    return shapes


def fnv1a64(data: bytes) -> int:
    value = 14695981039346656037
    for byte in data:
        value ^= byte
        value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def _tensor_payload(tensor: torch.Tensor) -> bytes:
    array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return array.astype("<f4", copy=False).tobytes(order="C")


def write_kix_model(model: nn.Module, output: Path) -> dict[str, int | str]:
    """Write supported KixLanguageModel weights atomically as an FP32 KIXM file."""
    config = model.config_dict()  # type: ignore[attr-defined]
    if int(config["vocab_size"]) != 256:
        raise ValueError("KIXM v1 currently requires the UTF-8 byte vocabulary (256)")
    if int(config["n_embd"]) % int(config["n_head"]) != 0:
        raise ValueError("n_embd must be divisible by n_head")

    expected = expected_tensor_shapes(config)
    state = model.state_dict()
    tensors: list[tuple[str, tuple[int, ...], bytes]] = []
    for name, shape in sorted(expected.items()):
        if name not in state:
            raise ValueError(f"Checkpoint is missing required tensor: {name}")
        tensor = state[name]
        if tuple(tensor.shape) != shape:
            raise ValueError(f"Unexpected shape for {name}: {tuple(tensor.shape)}")
        payload = _tensor_payload(tensor)
        if len(payload) != int(np.prod(shape)) * 4:
            raise ValueError(f"Invalid encoded tensor size for {name}")
        tensors.append((name, shape, payload))

    # language_head.weight is intentionally not duplicated: Python ties it to
    # token_embedding.weight, and the native engine uses that same matrix.
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(MAGIC)
        stream.write(struct.pack(
            "<8I",
            VERSION,
            ENDIAN_MARKER,
            int(config["vocab_size"]),
            int(config["block_size"]),
            int(config["n_layer"]),
            int(config["n_head"]),
            int(config["n_embd"]),
            len(tensors),
        ))
        for name, shape, payload in tensors:
            encoded_name = name.encode("utf-8")
            if not encoded_name or len(encoded_name) > 160:
                raise ValueError(f"Tensor name is too long: {name}")
            stream.write(struct.pack("<H", len(encoded_name)))
            stream.write(encoded_name)
            stream.write(struct.pack("<I", len(shape)))
            stream.write(struct.pack("<" + "I" * len(shape), *shape))
            stream.write(struct.pack("<IQQ", DTYPE_FLOAT32, len(payload), fnv1a64(payload)))
            stream.write(payload)

    if temporary.stat().st_size > MAX_MODEL_BYTES:
        temporary.unlink(missing_ok=True)
        raise ValueError("KIX model exceeds the 1 GiB v1 safety limit")
    temporary.replace(output)
    return {
        "path": str(output),
        "bytes": output.stat().st_size,
        "tensor_count": len(tensors),
        "format": "KIXM v1 FP32",
    }


def validate_kix_model(path: Path) -> dict[str, int | str]:
    """Validate descriptors, tensor sizes, checksums and exact end-of-file."""
    file_size = path.stat().st_size
    if file_size < 36 or file_size > MAX_MODEL_BYTES:
        raise ValueError("KIX model file size is outside supported limits")

    with path.open("rb") as stream:
        if stream.read(4) != MAGIC:
            raise ValueError("Invalid KIXM signature")
        header = stream.read(32)
        if len(header) != 32:
            raise ValueError("Truncated KIXM header")
        version, endian, vocab, block, layers, heads, width, count = struct.unpack("<8I", header)
        if version != VERSION or endian != ENDIAN_MARKER or vocab != 256:
            raise ValueError("Unsupported KIXM version, byte order, or vocabulary")
        if not (1 <= block <= 2048 and 1 <= layers <= 32 and
                1 <= heads <= 32 and 1 <= width <= 2048 and width % heads == 0):
            raise ValueError("Invalid KIXM architecture dimensions")

        config = {
            "vocab_size": vocab, "block_size": block, "n_layer": layers,
            "n_head": heads, "n_embd": width,
        }
        expected = expected_tensor_shapes(config)
        if count != len(expected):
            raise ValueError("Unexpected KIXM tensor count")

        seen: set[str] = set()
        for _ in range(count):
            name_size_bytes = stream.read(2)
            if len(name_size_bytes) != 2:
                raise ValueError("Truncated tensor name size")
            name_size = struct.unpack("<H", name_size_bytes)[0]
            if not 0 < name_size <= 160:
                raise ValueError("Invalid tensor name size")
            name = stream.read(name_size).decode("utf-8")
            rank_bytes = stream.read(4)
            if len(rank_bytes) != 4:
                raise ValueError("Truncated tensor rank")
            rank = struct.unpack("<I", rank_bytes)[0]
            if rank not in (1, 2):
                raise ValueError("Invalid tensor rank")
            shape_data = stream.read(4 * rank)
            if len(shape_data) != 4 * rank:
                raise ValueError("Truncated tensor shape")
            shape = struct.unpack("<" + "I" * rank, shape_data)
            descriptor = stream.read(20)
            if len(descriptor) != 20:
                raise ValueError("Truncated tensor descriptor")
            dtype, byte_count, checksum = struct.unpack("<IQQ", descriptor)
            if name not in expected or name in seen or tuple(shape) != expected[name]:
                raise ValueError(f"Unknown, duplicate or malformed tensor: {name}")
            element_count = int(np.prod(shape))
            if dtype != DTYPE_FLOAT32 or byte_count != element_count * 4:
                raise ValueError(f"Invalid payload declaration for {name}")
            payload = stream.read(byte_count)
            if len(payload) != byte_count or fnv1a64(payload) != checksum:
                raise ValueError(f"Truncated or corrupt tensor payload: {name}")
            seen.add(name)

        if seen != set(expected) or stream.read(1):
            raise ValueError("KIXM file is incomplete or contains trailing data")

    return {
        "format": "KIXM v1 FP32",
        "bytes": file_size,
        "tensor_count": count,
        "vocab_size": vocab,
        "block_size": block,
        "layers": layers,
        "heads": heads,
        "embedding_size": width,
    }
