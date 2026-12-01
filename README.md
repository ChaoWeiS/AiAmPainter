# Scene Box — native Android (NPU) app

**Status: first debug APK built 2026-12-01 (GitHub Actions run #4,
commit 6cf2c76) and installed on the Pad — it launches and shows the
editor. 3D box editor wired and navigation confirmed working on the
Pad (2026-12-01 02:55 SGT, commit d0c72d1). QNN generation engine
implemented in code (this step) — NOT tested on device, no model
files on the Pad yet. Do not claim generation works until a smoke
test has run on the Pad.**

## MAIN SCREEN (2026-12-01): sketch pad + spoken labels

Chao confirmed the 3D box editor drifted from his idea. The main screen
is now `ui/SketchScreen.kt`:

- **Right — drawing pad.** Draw a shape, tap **🎤 Name it**, say what it
  is ("white pillars"). Every stroke since the last name gets that
  label. Draw lines below, say "stairs". Typing a label also works.
- **Left — the AI painting**, on the Pad's NPU, offline. Until models
  are installed it shows the exact line hint + prompt the AI will get.
- Strokes → 512px white-on-black line hint fed straight to the Canny
  ControlNet (`sketch/SketchConditioning.kt`). Labels + where they sit
  (thirds: "at the bottom", "on the left") → the prompt.
- Voice: Android's on-device `SpeechRecognizer` when available (needs
  the offline English speech pack), else `PREFER_OFFLINE`
  (`sketch/VoiceLabeler.kt`).
- Any edit → rough repaint after a 900 ms pause; Full detail on demand.
- Honest limit: SD 1.5 has one prompt for the whole image — it does
  not truly bind "pillars" to those exact strokes; edges + position
  words steer it. Fine for clear layouts, can mix up many small labels.

The 3D box editor below (`ui/EditorScreen.kt`) is kept in the code but
not shown. The rest of this README describes it and the shared AI stack.

Native Android port of the **Scene Box Editor** web prototype
(artifact slug `scene-box-editor`, Three.js) for Chao's **Xiaomi Pad 8
Pro — Snapdragon 8 Elite, 12 GB RAM**. The web app proved the
interaction; this app is where the real on-device AI generation lives,
on the Pad's Hexagon NPU, offline, no cloud, no new accounts.

## What Chao asked for (the idea, in his words, paraphrased)

Draw simple shapes, label them ("these are stone pillars", "these are
steps"), and the AI generates the scene from the drawing + words +
angle + sun direction, with physically-plausible light and water
reflection. Everything fits in a box (art-class perspective rule):
large objects are boxes first, details only when you zoom in. Move a
box, the painting updates — rough first (fast), detail only when the
layout is settled, so time/effort isn't wasted.

## Architecture

```
app/
  MainActivity.kt            entry, landscape, Dream Temple default scene
  scene/
    SceneModel.kt            Vec3 / Euler (yaw-pitch-roll) / SceneObject /
                             CameraState — ONE shared camera for both panes
    DreamTempleScene.kt      default scene rebuilt from Chao's annotated image:
                             4 islands, 5 monoliths, pavilions, waterfalls,
                             cloud sea, pines/lanterns/shrine (details)
    Grouping.kt              island parenting; full rigid transform so
                             pitch/roll carry riders (the web app's bug, fixed here)
  ui/
    EditorScreen.kt          split screen: left preview / right 3D editor
    GestureHandler.kt        gesture state machine (see below)
  ai/
    DiffusionEngine.kt       generation contract + rough→refining→detailed stages
    QnnDiffusionEngine.kt    QNN implementation (ORT core 1.30.0 + QNN
                             plugin EP 2.7.0 + QNN runtime 2.51.0,
                             sessions, CLIP BPE, w8a16, DPM-Solver++ 2M) — NOT
                             tested on device yet
    ClipTokenizer.kt         CLIP BPE tokenizer (vocab.json + merges.txt, fallback)
    DiffusionScheduler.kt    DPM-Solver++ 2M Multistep + Euler Discrete
    CannyEdgeDetector.kt     pure-Kotlin Canny (no OpenCV) + ControlNet tensor
    ControlNetConditioning.kt CPU software projection of the 3D boxes from the
                             synced camera → Canny hint + prompt builder
    GenerationPipeline.kt    StateFlow UI state; cancels refining on any scene
                             edit, restarts rough; camera moves restart rough too
    ModelManager.kt          checks sideloaded model bundles (candidate .onnx
                             filenames), reports missing files
```

### 3D choice: SceneView (Filament) — why

- **SceneView 4.18.0** (`io.github.sceneview:sceneview`), Compose-native,
  Google Filament PBR underneath. CubeNode primitives = the app's boxes,
  scene graph, lighting, ~5 MB footprint.
- Rejected: raw Filament (~1000 lines to render a cube), Unity
  (50 MB+ runtime, no Compose), Sceneform (deprecated 2021).
- Pinned to 4.18.0 deliberately: newest release building on AGP 8.6 /
  compileSdk 35 / Kotlin 2.2. Newer 4.7x needs AGP 9.4+, SDK 37,
  Kotlin 2.3 — upgrade only on a machine with that toolchain.
- CubeNode API verified against the 4.18.0 sources jar (not guessed):
  declarative `SceneScope.CubeNode(size, position, rotation,
  materialInstance, apply)`; `Node.name` carries the object id for
  hit-testing; `SceneView(cameraNode, cameraManipulator = null,
  autoCenterContent = false, onTouchEvent, onFrame)` — the built-in
  manipulator would overwrite the shared camera every frame, and
  auto-centering would break scene placements, so both are off and
  the camera is driven from CameraState in `onFrame`.

### Camera & gestures (settled with Chao in the web app)

One shared camera (44° FOV) — preview and editor always show the same view.

| Gesture | Result |
|---|---|
| 1 finger on a box | Move that box |
| 1 finger on empty space | Orbit camera |
| 2 fingers drag together | Pan camera |
| 2 fingers twist | Rotate **camera** angle (never the box — that was a real misunderstanding, fixed) |
| Pinch | Zoom |

Box rotation is yaw/pitch/roll via inspector sliders only. Island
grouping: children ride the island on move/lift/yaw/**pitch/roll**.

### Zoom hierarchy

- **Far** — big masses only (islands, monoliths)
- **Mid** — + buildings (pavilions, temple, tower)
- **Close** — + details (pines, lanterns, shrines)
- A detail *inside* a box (a temple's pillars/steps) is never boxed.

### AI: how NPU inference works (implemented, NOT tested on device)

Stack: **ONNX Runtime Android core 1.30.0 + QNN plugin EP 2.7.0 +
Qualcomm QNN runtime 2.51.0**, running Qualcomm AI Hub `precompiled_qnn_onnx` (w8a16)
bundles at 512×512 — **Stable Diffusion 1.5 + ControlNet Canny**,
v0.67.0, `qualcomm-snapdragon-8-elite-for-galaxy` build (see
`docs/MODELS.md` — the plain "8 Elite" name was renamed in
ai-hub-models v0.63.0). The 3D boxes are rendered from the synced
camera into a Canny edge map (`image_cond`) by a pure-CPU software
projection (no Filament offscreen render needed); the prompt is built
from the objects' paint hints + style + sun direction. Full details,
links and sizes: `docs/MODELS.md`.

Pipeline: rough (VAE decode of the x0 estimate after step 4 of one run) → refining
(labelled stages: Composition → Stone → Roofs → Waterfalls →
Lanterns → Mist) → detailed (Full detail button — auto-detail after
stillness is NOT implemented yet). Any
box edit cancels refining and restarts at rough. Camera-only moves
restart rough too (new viewpoint → new hint image), flagged in the
UI as "View changed".

**Honest limits (do not promise past these):**
- Diffusion *approximates* light/reflection; it does not do true
  physics. True reflections come from the 3D renderer, not the model.
- The per-step timings quoted in `docs/MODELS.md` (~59 ms UNet step)
  are Qualcomm's lab numbers, not measurements on Chao's Pad.
- Rough pass: this build decodes the model's x0 (denoised) estimate
  after step 4 of the SD 1.5 run — soft and blurry, but not noise.
  Only two refining labels are emitted so far (Composition, Stone
  texture), not the six listed above.
- Speed: CFG runs UNet + ControlNet twice per step, so lab numbers
  give ~200 ms/step: 12 steps ≈ 2.4 s, 20 steps ≈ 4.0 s NPU time. A true 1–4 step rough needs an SD-Turbo/LCM
  checkpoint converted the same way — still open, see
  `docs/MODELS.md` §5.
- The web app's "Generate" was simulated (resolution/blur over time),
  not a model. This native app is the first place real generation happens.

## Web → native mapping

| Web (Three.js) | Native (this repo) |
|---|---|
| Left preview / right editor, synced camera | `EditorScreen.kt` split, one `CameraState` |
| Boxes as Three.js meshes | SceneView `CubeNode` per `SceneObject` |
| Zoom Far/Mid/Close + dimmed object list | `Scene.visibleAt()` + zoom state |
| Grouping via `applyGroupDelta` (yaw only, then fixed) | `Grouping.kt` full rigid transform |
| Gesture handlers in JS | `GestureHandler.kt` state machine |
| Simulated rough→detail | `GenerationPipeline.kt` + `QnnDiffusionEngine` (implemented, untested on device) |
| Dream Temple default scene | `DreamTempleScene.kt` (rebuilt from the annotated image) |

Note: the web artifact is client-only with no server actions, so its
scene data could not be read programmatically — `DreamTempleScene.kt`
is a faithful rebuild from the handoff description and Chao's annotated
image, not a copy. Verify placements against the preview on first run.

## What is still missing

1. **3D editor device test** — navigation confirmed working on the
   Pad (2026-12-01 02:55 SGT). Still to verify live: tap-to-select
   via hit-test, box drag direction/speed, two-finger pan/twist
   direction, pinch, pitch/roll grouping, and whether
   `Rotation(x=pitch, y=yaw, z=roll)` matches Grouping's
   yaw(Y)·pitch(X)·roll(Z) order. (A two-finger gesture fix is being
   worked on in parallel — pinch/pan were reported dead on device.)
2. **Model download + patch + sideload** — ~3 GB, sideload via adb
   (`docs/MODELS.md`). Download into
   `~/workspace/native-scene-box/models-download/` is in progress
   (separate step); patch script + exact file list come from it.
3. **On-device smoke test** — the first real generation run:
   install the new APK, sideload models, tap Generate, watch the
   stage badge go ROUGH → REFINING → DETAILED. Run #13 failed
   session creation with an EPContext mismatch on the old monolithic
   ORT 1.29 QNN build; the fix is the QNN plugin EP 2.7.0 (see
   `docs/MODELS.md` §0) — this build is the first test of it.
4. **On-device timing run** — the first real measurement; decides
   the rough-pass checkpoint question (Turbo/LCM vs SD 1.5 step-4
   decode) and whether 512×512 is fast enough.

## Exact next steps

1. Push this step's code → build debug APK → install on the Pad,
   confirm the editor still works (no models yet: banner says so,
   Generate disabled).
2. Download + patch + sideload models (docs/MODELS.md).
3. Smoke test (text-to-image with ControlNet hint) → time it →
   then tune the rough→detail flow.

## What Chao needs to provide (if anything)

- **Nothing right now** except the build-route choice in step 1 above.
  No new account, no API key, no payment. Model downloads are public
  Hugging Face links; the Pad needs ~3 GB free for models + working room.
- Later, if he wants the style to be *his* dream-temple video rather
  than generic: frames from that TikTok as a style reference / LoRA
  training set — a separate step, not needed for the first APK.
