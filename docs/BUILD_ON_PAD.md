# Build & test on the Pad 8 Pro

Chao's established workflow (used with Claude for his games): git to
build APKs in the cloud. That works here too. The on-Pad route below
is the alternative he asked for — build and test directly on the Pad.

## Option A — Cloud build (recommended first)

1. Push this folder to a git repo (Chao's usual Claude/git flow).
2. Build with Android Gradle Plugin 8.6.1 / Gradle 8.7 (see
   `gradle/wrapper/gradle-wrapper.properties`). JDK 17.
3. Install the debug APK on the Pad: `adb install app-debug.apk`
   (or transfer the APK and tap it — enable "Install unknown apps").
4. First launch will show the editor + "AI models not installed"
   banner. That is expected until the model bundles are sideloaded
   (docs/MODELS.md) — the QNN engine is implemented, just waiting
   for models.

## Option B — Build on the Pad with CodeAssist

CodeAssist is a free open-source Android app that builds real APKs
with Gradle on the device itself (lighter than Android Studio, no
emulator, no visual layout editor). Steps:

1. Copy this folder to the Pad (USB / Drive / git clone in Termux).
2. Open it in CodeAssist. It will download Gradle 8.7 on first build
   (needs internet once, ~130 MB).
3. Build debug APK, install, test the editor gestures first.
4. Known CodeAssist limits: no proper visual layout editor (fine —
   this UI is Compose code, not XML layouts), slower first build,
   and the NPU model files must already be sideloaded (docs/MODELS.md).

Android Studio on the MacBook M4 remains the fallback for anything
CodeAssist cannot do (profiling, NDK work, QNN debugging).

## What to test, in order

1. **Editor only (no models):** app launches, Dream Temple scene
   renders as boxes, 1-finger move / orbit, 2-finger pan / twist,
   pinch zoom, island grouping (move an island — pavilion rides along,
   including pitch/roll), zoom levels Far/Mid/Close.
2. **Model check:** sideload models, relaunch — banner changes to
   "Models found". If it does not, `ModelManager` lists the missing files.
3. **NPU smoke test (engine implemented, models sideloaded):**
   tap Generate — one 512×512 run with the ControlNet hint, 12 steps
   (refining) or Full detail for 20 steps. Time it. Expect roughly:
   UNet ~59 ms + ControlNet ~42 ms per run, run twice per step (CFG
   uncond + cond) → 12 steps ≈ 2.4 s, 20 steps ≈ 4.0 s of NPU time +
   VAE/text overhead. If it is 10×
   slower, the QNN EP is not engaged (check logcat for CPU fallback).
4. **ControlNet test:** same, with the Canny hint from the scene.
   Check the composition actually follows the boxes.
5. **Rough→detail:** 4-step rough, then refine; move a box mid-refine
   and confirm it cancels and restarts at rough.

## Do NOT test yet

- Any claim about generation speed/quality on this tablet. The per-step
  numbers in docs/MODELS.md are Qualcomm's lab numbers, not measurements
  on Chao's Pad.
- Battery/heat: diffusion on the NPU will warm the Pad. Short runs first.
