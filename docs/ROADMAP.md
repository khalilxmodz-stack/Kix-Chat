# Kix Chat roadmap

Status labels describe repository implementation, not model capability.

## Phase 0 — repository and Android foundation
- [x] Android application shell with no Internet permission.
- [x] C++ library and JNI bridge.
- [x] Shared UTF-8 byte tokenizer in C++ and Python.
- [x] Decoder-only Transformer initialized from random weights.
- [x] Next-token training loop and PyTorch checkpoint export.

## Phase 1 — native model execution
- [x] Versioned KIXM v1 FP32 model format and tensor checksums.
- [x] Defensive C++ model parser with architecture and tensor-shape validation.
- [x] C++ CPU implementation of LayerNorm, causal multi-head attention, GELU, residual blocks, and tied output projection.
- [x] JNI model loading and greedy text generation.
- [x] Android document-picker import into app-private model storage.
- [x] Unit tests for parser and invalid model input.
- [x] PyTorch-to-C++ greedy token parity test in CI.
- [x] Per-request KV cache and experimental INT8/INT4 export support.
- [ ] Optimized ARM SIMD/NEON kernels and on-device memory benchmarks.

## Phase 2 — trustworthy training data
- [x] Local dataset manifest schema and SHA-256 verification.
- [x] License allowlist and explicit rights-confirmation checks.
- [x] Corpus preparation report with source provenance.
- [x] Streaming Wikimedia XML importer with page/revision attribution output.
- [x] Resumable downloader for large Arabic/English Wikipedia article dumps.
- [x] Streaming corpus preparation and disk-backed duplicate indexes.
- [ ] Human legal review of each downloaded source and its attribution obligations.
- [ ] Add independently reviewed, high-quality Arabic and English datasets.
- [ ] Establish document-level train/validation/test splits and benchmark suites.

## Phase 3 — capable assistant behavior
- [x] Resumable pretraining checkpoints with optimizer/scaler/RNG state.
- [x] Train/validation loss logs and RAM/VRAM measurements.
- [x] Memory-mapped corpus loading, optional SDPA and activation checkpointing.
- [ ] Run a real long-duration GPU pretraining job and publish its metrics/checkpoint.
- [ ] Add Arabic/English instruction datasets with provenance and safety review.
- [ ] Evaluate factuality, reasoning, Arabic quality, and safety.
- [ ] Quantize the validated model for device memory and speed.

## Phase 4 — release quality
- [ ] Model metadata, signatures, and stronger cryptographic integrity.
- [ ] Model import diagnostics and disk/memory usage estimates.
- [ ] Streaming output, cancellation, and conversation history controls.
- [ ] Benchmark latency, memory, battery, and thermal behavior on ARMv7/ARM64 phones.
- [ ] Reproducible release builds and model cards.

The repository's small bootstrap corpus is only a software fixture. A downloader,
training loop, or passing CI suite is not evidence of a trained assistant: Kix
still needs a reviewed corpus, an actual GPU run, recorded validation metrics and
held-out quality evaluation.
