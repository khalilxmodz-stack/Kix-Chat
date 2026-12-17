# Kix Chat

**Kix Chat** is an open-source, offline-first Android language-model project. Kix model weights are initialized from random values and trained by the project; no pretrained model is silently downloaded or bundled.

> **Current status:** experimental language-model training and inference toolkit. The repository now includes licensed-data preparation gates, corpus cleaning/deduplication, resumable CUDA pretraining, assistant-only supervised instruction tuning, and a C++ generation runtime with per-request KV cache. Large datasets and GPU-produced checkpoints are not included.

## Project principles

- Train Kix from random initialization; only use training sources whose rights have been reviewed for the intended use.
- Keep inference on-device. The Android app has no Internet permission.
- Keep provenance, attribution, license and dataset checksums with source material.
- Make limitations visible: scripts do not make an unreviewed dataset licensed or guarantee semantic safety.

## Repository layout

- `android/` — Android application and JNI.
- `engine/` — C++ KIXM reader, CPU Transformer and KV-cached generation.
- `training/` — corpus importer/cleaner, PyTorch model, pretraining and instruction-tuning.
- `tests/` — data, model, training and native tests.
- `.github/workflows/` — CI and an opt-in self-hosted GPU training workflow.

## Prepare the Arabic/English data

The project does not silently download corpora. Start from sources that clearly permit the planned training use. Wikimedia Arabic/English dumps are a public starting point, but pages may contain third-party material and CC BY-SA attribution/share-alike requirements. The importer preserves page/revision attribution and does not mark rights as confirmed.

1. Review the source terms and any exceptions.
2. Place reviewed files in `training/data/sources/` and record path, source URL, license, language, SHA-256 and `rights_confirmed: true` in `training/data/dataset_manifest.json`.
3. Build the provenance-checked corpus, then clean it:

```sh
python training/prepare_corpus.py
python training/clean_corpus.py --input training/data/curated_corpus.txt
```

The cleaner normalizes Unicode and markup, screens common PII/secrets, applies conservative unsafe-topic heuristics, and removes exact/near duplicates. Read its JSON report and manually inspect samples: heuristic filters are not a safety classifier and cannot replace source-rights review.

More details: [GPU and data preparation guide](training/GPU_TRAINING.md), [source notes](docs/AR_EN_DATA_SOURCES.md), and [dataset policy](training/DATASET_POLICY.md).

## Pretrain from scratch on CUDA

Install a CUDA-enabled PyTorch build that matches the GPU/driver. Then:

```sh
python -m pip install -r training/requirements.txt
python training/train.py --data training/data/clean_corpus.txt \
  --device cuda --require-cuda --precision bf16 \
  --steps 100000 --batch-size 16 --block-size 256 \
  --gradient-accumulation 4 --checkpoint-interval 500 \
  --output artifacts/kix-pretrain.pt
```

The checkpoint stores model weights, optimizer state, update count, RNG state and best validation loss. Resume with:

```sh
python training/train.py --data training/data/clean_corpus.txt \
  --resume artifacts/kix-pretrain.pt --device cuda --require-cuda \
  --steps 200000 --output artifacts/kix-pretrain.pt
```

`--steps` is the total target optimizer step. A manual GitHub Actions workflow is also provided for a registered self-hosted runner labelled `gpu`. Normal GitHub-hosted runners are not used to claim GPU training.

## Instruction tuning

Prepare reviewed JSONL conversations (one record per line):

```json
{"messages":[{"role":"user","content":"ما عاصمة الجزائر؟"},{"role":"assistant","content":"الجزائر العاصمة."}]}
{"messages":[{"role":"user","content":"What is KIX?"},{"role":"assistant","content":"KIX is an experimental language-model project."}]}
```

Only assistant response tokens are supervised:

```sh
python training/instruction_tune.py --data training/data/instructions.jsonl \
  --base-checkpoint artifacts/kix-pretrain.pt --device cuda --require-cuda \
  --steps 5000 --output artifacts/kix-instruct.pt
python training/export_model.py --checkpoint artifacts/kix-instruct.pt \
  --output artifacts/kix-instruct.kix
```

Never train on private conversations or personal data without an appropriate legal basis and consent. Review training conversations for quality and safety.

## Export and run on Android

```sh
python training/export_model.py --checkpoint artifacts/kix-instruct.pt \
  --output artifacts/kix-instruct.kix
```

Build the Android app from `android/` with JDK 17, Android SDK 35, NDK 27.2.12479018 and Gradle 8.9:

```sh
gradle --no-daemon :app:assembleDebug
```

In Kix Chat, tap **Import KIX model** and select the exported `.kix` file. KIXM v1 FP32 and KIXQ v1 mixed FP32/INT8/INT4 files are supported. Rank-2 matrices are quantized; norm and bias vectors stay FP32. Quantized weights remain packed in native memory, while the current scalar reference matmul dequantizes during dot products. See [model formats](docs/MODEL_FORMAT.md).

## Native inference and KV cache

KIXM v1 contains little-endian FP32 tensors with per-tensor FNV-1a checksums. The reader validates tensor names/shapes, sizes, checksums, finite values, quantization scales/ranges and trailing data. The exporter supports KIXQ INT8/INT4 files through `--quantization int8` or `--quantization int4`. Generation now keeps per-layer key/value states for the active request and appends one row for each generated byte. When the absolute-position context window slides, the cache is rebuilt to preserve the model's existing position semantics.

The runtime remains a portable scalar C++ CPU reference implementation. It does not yet contain optimized ARM SIMD/NEON kernels, thread-pool scheduling or quantized-weight kernels. The tokenizer is UTF-8 byte-level, so it uses many tokens for Arabic and other non-ASCII text. Model quality depends on scale, data quality, tokenizer efficiency and evaluation; the bootstrap corpus is only a software smoke test.

## CI

Pushes to `main` run C++ tests, Python data/model tests, PyTorch/C++ generation parity and an Android debug APK build. See [Actions](https://github.com/khalilxmodz-stack/Kix-Chat/actions).

## License

MIT. See [LICENSE](LICENSE). Dataset rights are separate from the repository software license.
