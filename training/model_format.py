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
QUANT_MAGIC = b"KIXQ"
VERSION = 1
ENDIAN_MARKER = 0x01020304
DTYPE_FLOAT32 = 1
DTYPE_INT8 = 2
DTYPE_INT4 = 3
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



def _quantize_matrix(tensor: torch.Tensor, bits: int) -> tuple[int, bytes, float]:
    array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    max_abs = float(np.max(np.abs(array))) if array.size else 0.0
    qmax = 127 if bits == 8 else 7
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    quantized = np.rint(array / scale).clip(-qmax, qmax).astype(np.int8).reshape(-1)
    if bits == 8:
        return DTYPE_INT8, quantized.tobytes(order="C"), scale
    unsigned = (quantized.astype(np.int16) & 0x0F).astype(np.uint8)
    if unsigned.size % 2:
        unsigned = np.concatenate([unsigned, np.zeros(1, dtype=np.uint8)])
    packed = (unsigned[0::2] | (unsigned[1::2] << 4)).astype(np.uint8)
    return DTYPE_INT4, packed.tobytes(order="C"), scale


def write_kix_quantized_model(
    model: nn.Module, output: Path, bits: int
) -> dict[str, int | str]:
    """Write KIXQ v1 with quantized rank-2 weights and FP32 norms/biases."""
    if bits not in (4, 8):
        raise ValueError("Quantization bits must be 4 or 8")
    config = model.config_dict()  # type: ignore[attr-defined]
    if int(config["vocab_size"]) != 256:
        raise ValueError("KIXQ v1 requires the UTF-8 byte vocabulary (256)")
    expected = expected_tensor_shapes(config)
    state = model.state_dict()
    tensors: list[tuple[str, tuple[int, ...], int, bytes, float]] = []
    for name, shape in sorted(expected.items()):
        if name not in state or tuple(state[name].shape) != shape:
            raise ValueError(f"Missing or malformed tensor: {name}")
        tensor = state[name]
        if len(shape) == 2:
            dtype, payload, scale = _quantize_matrix(tensor, bits)
        else:
            dtype, payload, scale = DTYPE_FLOAT32, _tensor_payload(tensor), 1.0
        elements = int(np.prod(shape))
        expected_bytes = elements * 4 if dtype == DTYPE_FLOAT32 else (
            elements if dtype == DTYPE_INT8 else (elements + 1) // 2
        )
        if len(payload) != expected_bytes:
            raise ValueError(f"Invalid quantized payload size for {name}")
        tensors.append((name, shape, dtype, payload, scale))

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(QUANT_MAGIC)
        stream.write(struct.pack(
            "<8I", VERSION, ENDIAN_MARKER, int(config["vocab_size"]),
            int(config["block_size"]), int(config["n_layer"]),
            int(config["n_head"]), int(config["n_embd"]), len(tensors)
        ))
        for name, shape, dtype, payload, scale in tensors:
            encoded_name = name.encode("utf-8")
            if not encoded_name or len(encoded_name) > 160:
                raise ValueError(f"Tensor name is too long: {name}")
            stream.write(struct.pack("<H", len(encoded_name)))
            stream.write(encoded_name)
            stream.write(struct.pack("<I", len(shape)))
            stream.write(struct.pack("<" + "I" * len(shape), *shape))
            stream.write(struct.pack("<IQQ", dtype, len(payload), fnv1a64(payload)))
            if dtype != DTYPE_FLOAT32:
                stream.write(struct.pack("<f", scale))
            stream.write(payload)

    if temporary.stat().st_size > MAX_MODEL_BYTES:
        temporary.unlink(missing_ok=True)
        raise ValueError("KIXQ model exceeds the 1 GiB safety limit")
    temporary.replace(output)
    return {
        "path": str(output), "bytes": output.stat().st_size,
        "tensor_count": len(tensors), "format": f"KIXQ v1 INT{bits}",
    }


def validate_kix_model(path: Path) -> dict[str, int | str]:
    """Validate KIXM FP32 and KIXQ mixed FP32/INT8/INT4 descriptors."""
    file_size = path.stat().st_size
    if file_size < 36 or file_size > MAX_MODEL_BYTES:
        raise ValueError("KIX model file size is outside supported limits")
    with path.open("rb") as stream:
        magic = stream.read(4)
        if magic not in (MAGIC, QUANT_MAGIC):
            raise ValueError("Invalid KIX model signature")
        quantized_format = magic == QUANT_MAGIC
        header = stream.read(32)
        if len(header) != 32:
            raise ValueError("Truncated KIX model header")
        version, endian, vocab, block, layers, heads, width, count = struct.unpack("<8I", header)
        if version != VERSION or endian != ENDIAN_MARKER or vocab != 256:
            raise ValueError("Unsupported KIX model version, byte order, or vocabulary")
        if not (1 <= block <= 2048 and 1 <= layers <= 32 and
                1 <= heads <= 32 and 1 <= width <= 2048 and width % heads == 0):
            raise ValueError("Invalid KIX architecture dimensions")
        config = {"vocab_size": vocab, "block_size": block, "n_layer": layers,
                  "n_head": heads, "n_embd": width}
        expected = expected_tensor_shapes(config)
        if count != len(expected):
            raise ValueError("Unexpected KIX tensor count")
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
            elements = int(np.prod(shape))
            scale = 1.0
            if dtype == DTYPE_FLOAT32:
                expected_bytes = elements * 4
            elif quantized_format and dtype in (DTYPE_INT8, DTYPE_INT4) and rank == 2:
                expected_bytes = elements if dtype == DTYPE_INT8 else (elements + 1) // 2
                scale_data = stream.read(4)
                if len(scale_data) != 4:
                    raise ValueError(f"Truncated quantization scale: {name}")
                scale = struct.unpack("<f", scale_data)[0]
            else:
                raise ValueError(f"Unsupported tensor dtype for {name}")
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid quantization scale for {name}")
            if byte_count != expected_bytes:
                raise ValueError(f"Invalid payload declaration for {name}")
            payload = stream.read(byte_count)
            if len(payload) != byte_count or fnv1a64(payload) != checksum:
                raise ValueError(f"Truncated or corrupt tensor payload: {name}")
            if dtype == DTYPE_INT8 and any(value == 128 for value in payload):
                raise ValueError(f"Invalid INT8 value in {name}")
            if dtype == DTYPE_INT4:
                if elements % 2 and payload[-1] >> 4:
                    raise ValueError(f"Invalid INT4 padding nibble in {name}")
                if any((value & 15) == 8 or (value >> 4) == 8 for value in payload):
                    raise ValueError(f"Invalid INT4 value in {name}")
            seen.add(name)
        if seen != set(expected) or stream.read(1):
            raise ValueError("KIX model is incomplete or contains trailing data")
    format_name = "KIXQ v1 mixed precision" if quantized_format else "KIXM v1 FP32"
    return {"format": format_name, "bytes": file_size, "tensor_count": count,
            "vocab_size": vocab, "block_size": block, "layers": layers,
            "heads": heads, "embedding_size": width}
