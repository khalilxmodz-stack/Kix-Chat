# Kix Video learned scene model

## What is learned

Kix Video now has a small neural motion network, trained from random initialization with PyTorch. The training pipeline creates thousands of synthetic prompt-conditioned actor/time samples. Each sample contains hashed prompt-word features, four time harmonics, a latent random vector, a chaos value and an actor slot. The model learns to predict actor position, scale, rotation, color, body-shape scores and secondary motion for a frame.

The network is exported as kix_video_model.json and loaded by the Android application. During preview and export, the app evaluates the network for four actors at each frame. Android Canvas draws new shapes and movements from those predictions, and MediaCodec encodes the newly rendered frames into MP4.

No prerecorded video is used as an output template. The video is assembled from freshly rendered frames. A new generation seed changes the latent inputs so repeated requests can produce different motion and layouts.

## Reproduce training

The model is trained from scratch; it does not load a third-party checkpoint.

```sh
python -m pip install -r training/requirements.txt
python training/train_video_model.py \
  --output android/app/src/main/assets/kix_video_model.json \
  --steps 1200 --samples 12000 --batch-size 128
```

The JSON includes the training sample count, step count, seed and held-out validation MSE. The CI workflow trains the model on a GitHub-hosted CPU runner, uploads the model as an artifact, and downloads it before assembling the Android APK. This guarantees that the CI APK contains the trained weights.

## Current limits

This is a learned 2D scene-motion prototype, not a diffusion or video-transformer system that synthesizes photorealistic pixels. It learns motion and composition parameters for a small set of cartoon primitives. Prompt words condition the generated scene, but it does not yet understand arbitrary natural-language relationships, render detailed real-world objects, generate realistic 3D geometry, or synthesize speech.

Training data is synthetic scene metadata, not a human-curated real-video corpus. A future high-fidelity text-to-video model would need a much larger licensed video dataset, a substantially larger architecture, GPU training at scale, and a dedicated inference runtime. The current on-device model is intentionally compact and runs offline on ARM32/ARM64 Android devices.
