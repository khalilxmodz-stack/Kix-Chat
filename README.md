# Kix Video

**Kix Video** is an experimental Android app that turns short English ideas into strange, intentionally rough animated videos.

The goal is not polished cinema. Kix Video is designed for absurd short clips: impossible movement, awkward timing, visual glitches, silly characters and deliberately broken-looking cartoon physics.

## Current build

The first video-generation prototype is a **procedural 2D video maker**. It renders each frame locally with Android Canvas and encodes the frames as an H.264 MP4 using Android MediaCodec.

- Enter a short video idea in English.
- Adjust the chaos level from 0% to 100%.
- Choose a duration from 4 to 12 seconds.
- Preview the scene while editing.
- Create a vertical 360 × 640 MP4 at 24 FPS.
- On Android 10 and newer, the result is saved to the device's Movies/KixVideo gallery folder.
- No account, chat assistant, imported language model or Internet connection is required.

Example idea:

```text
A chicken driving a car on the moon while eating a giant pizza.
```

## Important: what it can and cannot do yet

This version does **not** contain a neural text-to-video model. It uses simple shapes, keyword-based subject selection, animation and controlled visual glitches to create a real MP4 from an idea. The prompt influences the subject and the scene, but the current renderer does not understand every sentence or invent detailed 3D scenes.

A future AI video backend can replace or extend the procedural renderer. That will require integrating a compatible video-generation model or an external inference service; no provider, API key or cloud service is silently assumed in this version.

## Build the Android app

Requirements:

- JDK 17
- Android SDK Platform 35
- Android NDK 27.2.12479018
- CMake 3.22.1
- Gradle 8.9

Build a debug APK:

```bash
cd android
gradle --no-daemon :app:assembleDebug
```

APK output:

```text
android/app/build/outputs/apk/debug/app-debug.apk
```

## Project layout

- `android/` — Android application, procedural scene renderer and MP4 encoder.
- `engine/` — retained native C++ inference experiments from the previous Kix Chat prototype; not used by the video generator.
- `training/` — retained model-training experiments from the previous prototype; not used by the video generator.
- `tests/` — tests for the retained native and training experiments.
- `.github/workflows/` — native, Python and Android CI builds.

## Roadmap

1. Improve prompt parsing so one idea can describe multiple objects, actions and scene changes.
2. Add scene timelines, reusable characters, camera movement and more visual glitch types.
3. Add sound effects and simple generated music.
4. Add a pluggable text-to-video inference backend when a suitable model or service is selected.
5. Keep the Android interface and all prompts in English.

## License

MIT. See [LICENSE](LICENSE). The licenses and terms of any future AI model or media provider will need to be reviewed separately.
