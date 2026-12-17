# Kix Chat roadmap

Status labels describe repository implementation, not model capability.

## Phase 0 — repository foundation
- [x] Android application shell with no Internet permission.
- [x] C++ library and JNI version bridge.
- [x] UTF-8 byte tokenizer in C++.
- [x] Matching Python tokenizer.
- [x] Decoder-only Transformer initialized from random weights.
- [x] Next-token training loop and checkpoint export.
- [x] C++ and Python smoke tests.
- [x] GitHub Actions build and test workflow.

## Phase 1 — reliable model pipeline
- [ ] Add a reproducible dataset manifest with source, license, language, and checksums.
- [ ] Implement validation perplexity and training-resume checkpoints.
- [ ] Add tokenizer parity tests that compare C++ and Python on a shared fixture.
- [ ] Define a versioned, bounded, checksummed model file format.
- [ ] Add a native C++ model loader and tensor kernels.
- [ ] Verify logits from the C++ runtime against the Python reference implementation.

## Phase 2 — on-device text generation
- [ ] Implement efficient CPU inference and memory-aware generation.
- [ ] Load model files from app-private storage.
- [ ] Add streaming token output, cancellation, and context management.
- [ ] Benchmark latency, memory use, and thermal behavior on ARMv7 and ARM64.
- [ ] Keep the app offline and add tests that verify no network permission is requested.

## Phase 3 — useful assistant behavior
- [ ] Curate large, legally usable Arabic and English corpora.
- [ ] Scale pretraining only after measuring hardware and data requirements.
- [ ] Create supervised instruction datasets with provenance and safety review.
- [ ] Train instruction-following and conversation behavior from Kix weights.
- [ ] Evaluate factuality, reasoning, Arabic quality, and refusal behavior.

## Phase 4 — release quality
- [ ] Model download/import from user-selected local files only.
- [ ] Quantization and device-specific performance profiles.
- [ ] Chat history management and export/delete controls.
- [ ] Reproducible release builds, model cards, and security documentation.

A tiny bootstrap corpus can validate the code path; it cannot create a strong general-purpose assistant.
