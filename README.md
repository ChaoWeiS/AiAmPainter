# Scene Box — native Android (NPU) app

**Status: first debug APK built 2026-12-01 (GitHub Actions run #4,
commit 6cf2c76) and installed on the Pad — it launches and shows the
editor. 3D box editor wired (see below). No NPU generation yet, no
model files downloaded. Do not claim otherwise.**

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
    QnnDiffusionEngine.kt    STUB — QNN wiring plan, not implemented
    ControlNetConditioning.kt Canny hint from the 3D boxes + prompt builder
    GenerationPipeline.kt    cancels refining on any scene edit, restarts rough
    ModelManager.kt          checks sideloaded model bundles, reports missing files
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

### AI: how NPU inference will work

Stack: **ONNX Runtime Android QNN EP 1.29.0 + Qualcomm QNN runtime
2.51.0**, running Qualcomm AI Hub `precompiled_qnn_onnx` (w8a16)
bundles at 512×512 — **Stable Diffusion 1.5 + ControlNet Canny**.
The 3D boxes are rendered from the synced camera into a Canny edge
map (`image_cond`); the prompt is built from the objects' paint hints
+ style + sun direction. Full details, links and sizes: `docs/MODELS.md`.

Pipeline: rough (1–4 steps, ~1–2 s) → refining (labelled stages:
Composition → Stone → Roofs → Waterfalls → Lanterns → Mist) →
detailed (button, or auto after stillness). Any box edit cancels
refining and restarts at rough. Camera-only moves do not cancel it.

**Honest limits (do not promise past these):**
- Diffusion *approximates* light/reflection; it does not do true
  physics. True reflections come from the 3D renderer, not the model.
- The per-step timings quoted in `docs/MODELS.md` (~59 ms UNet step)
  are Qualcomm's lab numbers, not measurements on Chao's Pad.
- Rough pass: stock SD 1.5 needs ~20 steps; a true 1–4 step rough
  needs an SD-Turbo/LCM checkpoint converted the same way. Open
  question — see `docs/MODELS.md` §5.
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
| Simulated rough→detail | `GenerationPipeline.kt` + `QnnDiffusionEngine` (stub) |
| Dream Temple default scene | `DreamTempleScene.kt` (rebuilt from the annotated image) |

Note: the web artifact is client-only with no server actions, so its
scene data could not be read programmatically — `DreamTempleScene.kt`
is a faithful rebuild from the handoff description and Chao's annotated
image, not a copy. Verify placements against the preview on first run.

## What is still missing

1. **3D editor device test** — EditorScreen TODOs 1–4 are wired
   (CubeNodes, gestures, inspector, zoom) but NOT yet tested live on
   the Pad: tap-to-select via hit-test, box drag direction/speed,
   two-finger pan/twist direction, pinch, pitch/roll grouping, and
   whether `Rotation(x=pitch, y=yaw, z=roll)` matches Grouping's
   yaw(Y)·pitch(X)·roll(Z) order. Verify all of these on-device.
2. **Model download + patch** — ~3 GB, sideload via adb
   (`docs/MODELS.md`). Deliberately NOT done in this step.
3. **QNN engine implementation** — `QnnDiffusionEngine.load()/generate()`
   per the plan in that file (sessions, CLIP BPE tokenizer, w8a16
   quantize/dequantize, scheduler, sequential session lifecycle).
4. **Hint rendering** — offscreen Filament render → Canny
   (`ControlNetConditioning.renderHint()`).
5. **Generation UI** — EditorScreen TODOs 5–6 (stage badge, Stop /
   Full detail buttons, AI preview bitmap in the left pane).
6. **On-device timing run** — the first real measurement; decides the
   rough-pass checkpoint question and whether 512×512 is fast enough.

## Exact next steps

1. Build debug APK (no models) → test editor gestures + grouping on the Pad.
2. Download + patch + sideload models (docs/MODELS.md).
3. Implement `QnnDiffusionEngine` → smoke test (text-to-image, no
   ControlNet) → time it → then ControlNet → then rough→detail.

## What Chao needs to provide (if anything)

- **Nothing right now** except the build-route choice in step 1 above.
  No new account, no API key, no payment. Model downloads are public
  Hugging Face links; the Pad needs ~4 GB free for models + working room.
- Later, if he wants the style to be *his* dream-temple video rather
  than generic: frames from that TikTok as a style reference / LoRA
  training set — a separate step, not needed for the first APK.
