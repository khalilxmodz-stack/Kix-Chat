# KIX model file formats

## KIXM v1 — FP32

The original `KIXM` format stores all tensors as little-endian FP32. It remains
supported for compatibility.

## KIXQ v1 — quantized weights

The `KIXQ` format uses the same architecture header and tensor-name/shape
inventory as KIXM v1. Each tensor descriptor is `<uint32 dtype, uint64 payload
bytes, uint64 FNV-1a checksum>`. Quantized tensors then carry one little-endian
FP32 scale before their packed payload.

- dtype 1: FP32. Used for LayerNorm parameters and biases.
- dtype 2: signed symmetric INT8, one byte per weight, scale = max(abs(weight))/127.
- dtype 3: signed symmetric INT4, two two's-complement nibbles per byte, scale =
  max(abs(weight))/7. The unused high nibble of an odd-length tensor is zero.

The exporter quantizes rank-2 matrices only and keeps rank-1 normalization/bias
vectors in FP32. The C++ reader validates dimensions, checksums, scale, legal
integer ranges and padding, then retains packed integer storage in memory. The
matmul reference path dequantizes individual weights during dot products; ARM
SIMD/NEON quantized kernels remain future optimization work.

Export:

```sh
python training/export_model.py --checkpoint artifacts/kix-instruct.pt \
  --output artifacts/kix-int8.kix --quantization int8
python training/export_model.py --checkpoint artifacts/kix-instruct.pt \
  --output artifacts/kix-int4.kix --quantization int4
```

Both files can be selected through the Android **Import KIX model** picker. INT8
and INT4 substantially reduce model-weight storage/RAM compared with FP32, but
the KV cache and intermediate activations remain FP32. Measure quality/perplexity
on held-out Arabic and English examples before choosing a deployment format.
