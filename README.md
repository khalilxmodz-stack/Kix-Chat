# Kix Chat

**Kix Chat** is an open-source, offline-first Android language-model project. The goal is to train Kix weights from random initialization and run them locally on Android, with no cloud inference and no Internet permission in the app.

> **Current status:** experimental inference foundation. The Android app can import a KIXM v1 model file and invoke the C++ CPU Transformer runtime. The included bootstrap corpus is tiny and is only useful for testing code; it does not produce a capable assistant. Large licensed Arabic/English datasets have not yet been downloaded or trained.

## Project principles

- Train Kix model weights from random initialization; do not bundle or silently download a pretrained model.
- Keep inference on-device. The Android app does not request the Internet permission.
- Keep the model, tokenizer, training code, and Android client openly inspectable.
- Make limitations visible: model capability depends on the quality, scale, and rights of the training data.

## Repository layout

- `android/` — Android application (Kotlin) and JNI integration.
- `engine/` — C++ tokenizer, KIXM model reader, FP32 Transformer CPU inference.
- `training/` — PyTorch reference model, training loop, exporter, and licensed-data preparation.
- `tests/` — model-format, data-pipeline, and training tests.
- `.github/workflows/ci.yml` — native, Python, parity, and Android build checks.

## Build the Android app

Open the `android/` directory in Android Studio with JDK 17 and Android SDK 35 installed. The project uses Android Gradle Plugin 8.7.3, Kotlin 2.0.21, CMake 3.22.1, and NDK 27.2.12479018.

From inside the `android/` directory, with Gradle 8.9 installed:

```sh
gradle --no-daemon :app:assembleDebug
```

The APK is created at `android/app/build/outputs/apk/debug/app-debug.apk`. The app supports ARMv7 and ARM64.

## Train and export a Kix model

Use Python 3.10+ with PyTorch and NumPy:

```sh
python -m pip install -r training/requirements.txt
python training/train.py --data training/data/bootstrap_corpus.txt --steps 200 --output artifacts/kix-0.1.pt
python training/export_model.py --checkpoint artifacts/kix-0.1.pt --output artifacts/kix-0.1.kix
```

The trainer starts from random weights and performs next-byte prediction. The bootstrap corpus is deliberately tiny and is **not** enough to create a useful language assistant.

## Prepare a provenance-tracked Arabic/English corpus

For a large public starting point, see [Arabic/English data sources](docs/AR_EN_DATA_SOURCES.md), which documents Wikimedia's Arabic and English Wikipedia dumps and a streaming XML importer. The importer preserves page/revision attribution metadata and deliberately does not mark rights as confirmed.

For additional local sources, place text files that you have rights to use under `training/data/sources/`, then add records to `training/data/dataset_manifest.json`. Each source requires provenance, language, an accepted license identifier, SHA-256, and explicit rights confirmation.

Currently reviewed allowlist: CC0-1.0, CC-BY-4.0, CC-BY-SA-4.0, and Public-Domain. Review the terms for each actual source, including attribution/share-alike and privacy obligations. No dataset is preloaded by this project.

```sh
python training/prepare_corpus.py
python training/train.py --data training/data/curated_corpus.txt --steps 10000 --output artifacts/kix-large.pt
python training/export_model.py --checkpoint artifacts/kix-large.pt --output artifacts/kix-large.kix
```

Use substantial clean datasets, suitable compute, validation splits, and a documented data report before treating a checkpoint as anything other than an experiment. The trainer currently uses a small byte-level Transformer; production training needs scaling, instruction tuning, evaluation, and mobile optimization.

## Install a model in Android

1. Build and install the APK.
2. Export a `.kix` file using `training/export_model.py`.
3. In Kix Chat, tap **Import KIX model** and select the file.
4. After the native loader validates the model, send a prompt to run local greedy generation.

The app copies the selected file into its private storage. It does not fetch models from a server.

## Native inference implementation

KIXM v1 stores little-endian FP32 tensors, dimensions, and per-tensor FNV-1a checksums. The native loader checks architecture names/shapes, finite values, payload lengths, file bounds, and trailing data. See [KIXM v1 format](docs/MODEL_FORMAT.md).

The current CPU runtime prioritizes reference correctness. It recomputes the context for each next token and is not yet optimized for production speed or memory. Generation is greedy and byte-level; an un-instruction-tuned model may produce weak or malformed text.

## Privacy and safety

The Android manifest intentionally declares no Internet permission. Model selection uses Android's system document picker; model data is copied to app-private storage. Training scripts read local files only.

## License

MIT. See [LICENSE](LICENSE).
