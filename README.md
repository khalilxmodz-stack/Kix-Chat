# Kix Chat

**Kix Chat** is an open-source, offline-first Android language-model project. The long-term goal is to train a small language model from random initialization and run it locally on Android, with no cloud inference and no network permission in the app.

> **Current status:** foundation release. The Android shell and native C++ UTF-8 byte tokenizer are being established, and a from-scratch decoder-only Transformer training prototype is included. This is not yet a capable conversational assistant: no trained model weights or Android text-generation runtime are shipped.

## Project principles

- Train Kix model weights from random initialization; do not bundle or silently download a pretrained model.
- Keep inference on the device. The Android app does not request the Internet permission.
- Keep the model, tokenizer, training code, and Android client openly inspectable.
- Make limitations visible: the app must not pretend to generate AI answers before a compatible trained model is installed.

## Repository layout

- `android/` — Android application and its Gradle build.
- `engine/` — native C++ engine foundation and byte tokenizer.
- `training/` — PyTorch Transformer and training pipeline written for Kix.
- `tests/` — Python tests.
- `.github/workflows/ci.yml` — native, Python, and Android build checks.

## Build the Android app

Open the `android/` directory in Android Studio with JDK 17 and Android SDK 35 installed. The project uses Android Gradle Plugin 8.7.3, Kotlin 2.0.21, CMake 3.22.1, and NDK 27.2.12479018.

From inside the `android/` directory, with Gradle 8.9 installed:

```sh
gradle --no-daemon :app:assembleDebug
```

The APK is created at `android/app/build/outputs/apk/debug/app-debug.apk`.

The current app is a UI and native-engine smoke test. It displays a clear message until a trained, compatible Kix model runtime is implemented.

## Train the first experimental model

Use Python 3.10+ and install the training dependency:

```sh
python -m pip install -r training/requirements.txt
python training/train.py --data training/data/bootstrap_corpus.txt --steps 200 --output artifacts/kix-0.1.pt
```

The trainer initializes a decoder-only Transformer with random weights and learns next-byte prediction from the supplied text. The included corpus is only a tiny smoke-test corpus; it is not enough to create a useful assistant. Use properly licensed, high-quality Arabic and English training data for serious experiments.

A CUDA GPU is used automatically when available; otherwise training runs on CPU and may be slow. No pretrained weights are loaded.

## Current tokenizer contract

The initial shared tokenizer maps UTF-8 bytes directly to token IDs 0–255. This makes the Python training tokenizer and C++ tokenizer agree exactly, including for Arabic text. It is intentionally simple and inefficient compared with BPE or Unigram tokenization; a compact subword tokenizer is a later milestone and will require a matching Android runtime implementation.

## Privacy

The Android manifest intentionally declares no Internet permission. Model files and chat history are intended to remain on-device. Training scripts read local files only.

## License

MIT. See [LICENSE](LICENSE).
