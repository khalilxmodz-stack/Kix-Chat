# KIXM v1 — portable FP32 model format

KIXM v1 is the first native model-file format consumed by the C++ Android runtime.
It contains raw FP32 tensors only; no executable code or serialized Python objects
are accepted by the native loader.

## Binary layout

All integer fields and float payloads are little-endian.

### Header (36 bytes)

| Field | Type | Value / meaning |
|---|---:|---|
| Magic | 4 bytes | ASCII `KIXM` |
| Version | u32 | `1` |
| Endian marker | u32 | `0x01020304` |
| Vocabulary | u32 | `256` (UTF-8 byte tokenizer) |
| Block size | u32 | Maximum context length |
| Layers | u32 | Transformer decoder blocks |
| Heads | u32 | Attention heads |
| Embedding width | u32 | Hidden size |
| Tensor count | u32 | Must match architecture |

### Tensor record

Each tensor is stored in sorted-name order by the Python exporter:

1. name length: u16;
2. UTF-8 tensor name;
3. rank: u32 (currently 1 or 2);
4. dimensions: rank × u32;
5. data type: u32 (`1` = FP32);
6. payload byte length: u64;
7. FNV-1a 64-bit checksum of payload bytes: u64;
8. contiguous row-major FP32 tensor payload.

The tied output projection reuses `token_embedding.weight`; it is not stored twice.

## Validation in the native loader

The C++ reader checks magic/version/endian, vocabulary, architecture limits,
exact expected tensor names and shapes, payload byte counts, finite FP32 values,
per-tensor checksums, file size limits, and absence of trailing bytes before
making the model available to inference.

Current hard limits: vocabulary 256, context 2048, 32 layers, 32 heads, hidden
width 2048, and model file size 1 GiB. These are defensive parser ceilings, not
recommended mobile model sizes.

## Export

```sh
python training/export_model.py \
  --checkpoint artifacts/kix-0.1.pt \
  --output artifacts/kix-0.1.kix
```

The Android app imports a `.kix` file selected by the user through the system
document picker. It copies the model into app-private storage and validates it
before enabling generation.

KIXM v1 is FP32 and intentionally prioritizes correctness. Quantized int8/int4
formats, signatures, and a memory-mapped loader are later format versions.
