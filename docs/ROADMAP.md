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
- [ ] Quantized int8/int4 formats and mobile performance optimization.
- [ ] KV cache and incremental decoding.
- [ ] Native-versus-PyTorch numerical parity on a wider model/test matrix.

## Phase 2 — trustworthy training data
- [x] Local dataset manifest schema and SHA-256 verification.
- [x] License allowlist and explicit rights-confirmation checks.
- [x] Corpus preparation report with source provenance.
- [x] Streaming Wikimedia XML importer with page/revision attribution output.
- [ ] Add large, independently reviewed Arabic datasets.
- [ ] Add large, independently reviewed English datasets.
- [ ] Deduplicate, normalize, and filter low-quality or sensitive data.
- [ ] Establish train/validation/test splits and benchmark suites.

## Phase 3 — capable assistant behavior
- [ ] Scale pretraining with resumable checkpoints, schedules, and distributed training support.
- [ ] Add Arabic/English instruction datasets with provenance and safety review.
- [ ] Supervised instruction tuning and conversational formatting.
- [ ] Evaluate factuality, reasoning, Arabic quality, and safety.
- [ ] Quantize the validated model for device memory and speed.

## Phase 4 — release quality
- [ ] Model metadata, signatures, and stronger cryptographic integrity.
- [ ] Model import diagnostics and disk/memory usage estimates.
- [ ] Streaming output, cancellation, and conversation history controls.
- [ ] Benchmark latency, memory, battery, and thermal behavior on ARMv7/ARM64 phones.
- [ ] Reproducible release builds and model cards.

The repository's small bootstrap corpus is a software fixture, not a large licensed training collection or a trained conversational assistant.
