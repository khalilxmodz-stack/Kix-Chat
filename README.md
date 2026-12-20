# Kix Video

**Kix Video** creates original, intentionally absurd short videos from English ideas. It does not choose a prerecorded clip or paste a ready-made video into the result.

## Learned generation pipeline

Kix Video now includes a compact neural motion model trained from random initialization with PyTorch.

1. The training script creates 12,000 synthetic prompt-conditioned scene-motion examples.
2. A small neural network learns frame parameters such as actor position, movement, rotation, scale, colors and body-shape scores.
3. The trained weights are exported to a JSON model and bundled into the Android APK by GitHub Actions.
4. On the phone, the model predicts four actors frame by frame. Android Canvas draws new characters and objects from those predictions.
5. Android MediaCodec encodes those newly rendered frames into an H.264 MP4.

There are no prerecorded output videos. Every export is newly rendered, and a fresh random generation seed changes the scene.

## Android app

- English-only video idea input.
- Chaos slider from 0% to 100%.
- Video duration from 4 to 12 seconds.
- Animated preview.
- Four model-driven cartoon actors with changing positions, shapes, colors and motion.
- Vertical 360 × 640 output at 24 FPS.
- Local MP4 export to the app's Movies/KixVideo folder.
- Offline inference; no account, cloud API or Internet permission is required.
- ARMv7 and ARM64 Android builds.

Example idea:

```text
A chicken becomes a bus, eats the moon and tries to teach a potato how to swim.
```

## Train the model yourself

Requirements: Python 3.10+, PyTorch 2.2+ and NumPy 1.26+.

```sh
python -m pip install -r training/requirements.txt
python training/train_video_model.py \
  --output android/app/src/main/assets/kix_video_model.json \
  --steps 1200 --samples 12000 --batch-size 128
```

Then build:

```sh
cd android
gradle --no-daemon :app:assembleDebug
```

The generated model JSON records its training sample count and validation loss. The CI workflow performs the training automatically and packages the trained model into the APK. It also publishes a separate `kix-video-trained-model` artifact.

## Important limitations

This is an actual trained neural **2D motion and scene-parameter model**, not a photorealistic text-to-video diffusion model. It learns how to arrange and move simple cartoon primitives; it does not yet synthesize detailed image pixels, realistic 3D objects, natural speech or arbitrary complex actions. Training examples are generated scene metadata, not a large real-video dataset. The model is a compact first stage designed to run offline on Android ARM32/ARM64.

See [docs/VIDEO_MODEL.md](docs/VIDEO_MODEL.md) for the architecture and training details.

## Project layout

- `android/` — Android app, learned inference, Canvas renderer and MP4 encoder.
- `training/train_video_model.py` — synthetic dataset generation, training and JSON export.
- `engine/` — retained native C++ text-model experiments from the previous Kix Chat project.
- `tests/` — native and Python tests.
- `.github/workflows/` — CI, model training and Android build automation.

## License

MIT. See [LICENSE](LICENSE). Any future external model or dataset must be reviewed separately.
