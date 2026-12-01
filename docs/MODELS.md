# NPU Models — download & install

Target device: **Xiaomi Pad 8 Pro — Snapdragon 8 Elite (SM8750, Hexagon v79), 12 GB RAM.**

## 0. Verified facts (read 2026-12-01, Hugging Face + Qualcomm AI Hub)

- **Version pinned: v0.67.0**, `precompiled_qnn_onnx`, `w8a16`, QAIRT **2.51.0**.
  Both HF repos (`qualcomm/Stable-Diffusion-v1.5`,
  `qualcomm/ControlNet-Canny`) contain only `.gitattributes`, `LICENSE`,
  `README.md` and `release_assets.json` — the actual bundles are S3 zips
  listed in `release_assets.json`.
- **Chipset to use: `qualcomm-snapdragon-8-elite-for-galaxy`.**
  v0.67.0 has NO plain `qualcomm-snapdragon-8-elite` build — that name
  was renamed in ai-hub-models v0.63.0 ("Using `--chipset
  qualcomm-snapdragon-8-elite` should be replaced with
  `qualcomm-snapdragon-8-elite-for-galaxy`"). The Pad 8 Pro is SM8750 /
  Hexagon v79. Do NOT use gen5/gen6 builds (SM8850, Hexagon v81) —
  a context binary compiled for another Hexagon version will not run.
- **Exact download URLs (v0.67.0, For Galaxy):**
  - SD 1.5:
    `https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/stable_diffusion_v1_5/releases/v0.67.0/stable_diffusion_v1_5-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_8_elite_for_galaxy.zip`
  - ControlNet Canny:
    `https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/controlnet_canny/releases/v0.67.0/controlnet_canny-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_8_elite_for_galaxy.zip`
- **Downloaded + verified 2026-12-01** (in
  `~/workspace/native-scene-box/models-download/`, unzipped, patched —
  see below; Qualcomm publishes no reference hash, so verification is
  clean unzip + metadata/chipset fields matching SM8750/v79):
  | Zip | Bytes | SHA-256 (computed locally) |
  |---|---|---|
  | SD 1.5 | 710,886,189 | `3e3634fc3313b4a08ba6275dfa6e8201f5e565d1a8479ff973a1778cc32ad5e8` |
  | ControlNet Canny | 950,931,928 | `9e433091eb707daf278e4a99f2a87382cdbe00a57f407629954075b06bd29098` |
- **Sizes:** SD bundle unzipped **1,103,635,976 bytes**; ControlNet
  bundle unzipped **1,472,800,884 bytes**; total on-device **~2.4 GiB**
  — free **~3 GB** on the Pad first (not ~4 GB as earlier estimated).
  ControlNet-Canny is 361M params.
- **Real bundle layout** (each zip held one inner bundle-named dir,
  flattened on unpack — `metadata.json` + `*_onnx/` subdirs at the
  model-dir root; there are NO flat `.onnx` files):
  - `stable_diffusion_v1_5/`: `metadata.json` (4,013 bytes),
    `text_encoder_onnx/text_encoder.onnx` + `.bin` (163,061,760),
    `unet_onnx/unet.onnx` + `.bin` (880,128,000),
    `vae_onnx/vae.onnx` + `.bin` (60,440,576). **The VAE graph is
    `vae.onnx`, not `vae_decoder.onnx`.**
  - `controlnet_canny/`: `metadata.json` (15,049 bytes),
    `controlnet_onnx/controlnet.onnx` + `.bin` (369,135,616),
    plus its own `text_encoder_onnx/`, `unet_onnx/`, `vae_onnx/`
    (same names, but the `.bin` files differ in hash from the SD
    ones — do NOT dedup without testing on-device). **Its UNet is a
    different graph from the SD UNet**: it takes 13 extra
    `controlnet_downblock0..11` + `controlnet_midblock` inputs. The
    app uses the CN bundle's UNet, not the SD one.
  - Every `.onnx` wrapper has a sibling `.bin` (the QAIRT context)
    that must be sideloaded next to it.
  - `metadata.json` schema: `model_files` is a LIST of
    `{filename, inputs[], outputs[]}`; tensor entries have `name`,
    `shape`, `dtype` (`DTYPE_UINT16` / `DTYPE_INT32`) and
    `quantization_parameters: {scale, zero_point?}`. Shapes are NHWC:
    latent [1,64,64,4], VAE image [1,512,512,3], text_emb [1,77,768].
  - **CLIP tokenizer files are NOT in either bundle.** `vocab.json`
    (961,143 bytes, 49,408 tokens) + `merges.txt` (524,619 bytes)
    were fetched from `openai/clip-vit-large-patch14` on Hugging Face
    and placed in `models-download/stable_diffusion_v1_5/` so they
    sideload with the SD bundle. (The app has a built-in fallback
    tokenizer if they are absent, but prompts tokenize properly only
    with the real files.)
- **"For Galaxy" timings** (Qualcomm's own tables, PRECOMPILED_QNN_ONNX
  w8a16 — NOT the Gen 5 figures the old scaffold quoted):
  SD 1.5 text encoder **1.712 ms**, UNet **59.169 ms/step**, VAE
  **126.393 ms**; ControlNet **41.714 ms/step**. So 20 steps ≈
  20 × (59 + 42) ms ≈ **2.0 s** NPU time + VAE/text overhead. These are
  lab numbers, not measurements on Chao's Pad.
- **ORT version risk:** the bundles' `release_assets.json` lists ONNX
  Runtime **1.30.0** in `tool_versions`, while this app pins **1.29.0**
  (the version the reference app uses, and the one that has compiled
  in CI runs #4/#6). If session creation fails on device with an
  EPContext version mismatch, the fix is to bump the ORT/QNN
  dependency to 1.30.0 if/when it exists on Maven Central — do not
  bump blindly before the smoke test.

## 1. What to download

| Model | Source | Format | Notes |
|---|---|---|---|
| Stable Diffusion v1.5 | Hugging Face `qualcomm/Stable-Diffusion-v1.5` — https://huggingface.co/qualcomm/Stable-Diffusion-v1.5 | `PRECOMPILED_QNN_ONNX`, w8a16, 512×512 | Text encoder CLIP ViT-L/14 (768-dim), UNet, VAE decoder. CLIP `vocab.json` + `merges.txt` are NOT in the bundle — fetched separately from `openai/clip-vit-large-patch14` (see §0). |
| ControlNet Canny | Hugging Face `qualcomm/ControlNet-Canny` — https://huggingface.co/qualcomm/ControlNet-Canny | `PRECOMPILED_QNN_ONNX`, w8a16, 512×512 | ControlNet v1.1, 361M params. Inputs: latent, timestep, text_emb, image_cond (Canny hint 0..1, [1,512,512,3]). Outputs: 13 residuals (down_block_0..11 + mid_block). Its UNet is the ControlNet-wired graph (see §0). |

Reference implementation the wiring is copied from (do not re-derive it):
- https://github.com/carrycooldude/On-Device-Image-Generation — minimal
  Android app, same stack (ONNX Runtime Android QNN 1.29.0 + QNN Runtime
  2.50.0), SD 1.5 / SD 2.1 / ControlNet Canny. Includes the ONNX wrapper
  patch script for INT16↔UINT16 compatibility.
- https://github.com/AlexMelanFromRingo/npu-lab — `OrtNpuRunner.kt`,
  QNN EP session options (`addQnn(backend_path=…/libQnnHtp.so,
  htp_performance_mode=burst)`, `ep.context_enable=1`).

## 2. Patch the ONNX wrappers (required)

Qualcomm's precompiled `.onnx` wrappers need patching for ONNX Runtime
Java INT16↔UINT16 compatibility. From the reference repo
(`scripts/patch_qnn_onnx_wrappers.py` — a copy is kept at
`~/workspace/native-scene-box/scripts/patch_qnn_onnx_wrappers.py`):

```bash
python scripts/patch_qnn_onnx_wrappers.py /path/to/bundle_subdir
```

**Usage nuance:** the script only patches `.onnx` files directly in
the directory passed (`os.listdir`, non-recursive). Running it on the
bundle root does nothing — run it once per `*_onnx/` subdir (7 runs
total for both bundles). It needs the `onnx` Python package
(`pip install onnx`). Done 2026-12-01: all 7 wrappers changed
(e.g. SD `unet.onnx` 1,700→770 bytes, CN `controlnet.onnx`
7,470→3,017 bytes); verified structurally — patched SD UNet now has
inputs `latent_i16 / timestep_i16 / text_emb_i16` (INT16) and nodes
`Cast(in) ×3 → EPContext (QNNContext) → Cast(out)`.

Do this on a PC/Mac before sideloading. If this step is skipped,
session creation fails with a type error — that is the most common
first-run failure, not a model problem.

## 3. Install on the Pad (sideload, no account needed for the files)

```bash
adb push <sd_bundle_dir>/. \
  /sdcard/Android/data/com.chao.scenbox/files/models/stable_diffusion_v1_5/
adb push <controlnet_bundle_dir>/. \
  /sdcard/Android/data/com.chao.scenbox/files/models/controlnet_canny/
```

Push the whole unzipped dirs (`.onnx` + `.bin` + `metadata.json` +
`vocab.json`/`merges.txt` in the SD dir) — about **2.4 GiB** on the
Pad, so free ~3 GB first. Do NOT push the `.zip` files.

**In-app import (no adb, no Files navigation into Android/data):**
the app has an "Import models" button (next to Generate, shown
while models are missing). Tap it, pick the unzipped
`stable_diffusion_v1_5` folder in Downloads in the system folder
picker, then tap it again and pick `controlnet_canny` — or pick a
parent folder containing both. The app copies the folder(s) into
`files/models/<bundle>/` itself, re-checks with ModelManager, and
enables Generate when both bundles are complete. Leave the app open
during the copy (the .bin files are ~840 MB each).

The app's `ModelManager` checks that directory at launch and reports
exactly which files are missing (it resolves the real subdir layout,
e.g. `text_encoder_onnx/text_encoder.onnx`, and requires each `.bin`
sibling too).
No new account is needed to download from Hugging Face (public repos);
Qualcomm AI Hub Workbench sign-up is only needed if you want to
compile/export a custom model on Qualcomm's hosted devices — not for
these pre-exported bundles.

## 4. If the plain "Snapdragon 8 Elite" build is missing

It is missing — see §0. Use the **For Galaxy** build above. If a future
release drops even that, use the Qualcomm AI Hub Models library to
export one for that chipset:
https://github.com/qualcomm/ai-hub-models (models: `stable_diffusion_v1_5`,
`controlnet_canny`). Export is x86 Linux only (QAIRT SDK) — do it on a
PC / Linux VM, not on the Mac directly, not on the Pad.

## 5. Rough-pass checkpoint (decided for the first build)

Stock SD 1.5 needs ~20 steps for a good image; 4 steps of it is noise,
not a "rough sketch". A true 1–4 step rough pass needs an SD-Turbo /
LCM checkpoint converted the same QNN way. For the first build this
app uses option (b): one SD 1.5 run, with the VAE decoded at step 4
for the rough preview, at ~50% / ~75% for refining previews, and at
the end for the detailed image. It is a "noisy sketch" rough, not a
Turbo rough — decide after the first timing run whether (a)
Turbo/LCM for rough + SD 1.5 img2img for detail is worth it. Do not
buy/build around (a) until that checkpoint is in hand.
