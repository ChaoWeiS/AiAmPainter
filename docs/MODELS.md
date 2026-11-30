# NPU Models — download & install

Target device: **Xiaomi Pad 8 Pro — Snapdragon 8 Elite (SM8750, Hexagon v79), 12 GB RAM.**
Download the build for that chip. A context binary compiled for another
Hexagon version (v73/v75/v81, "For Galaxy", Gen 5/Gen 6) will not run.

## 1. What to download

| Model | Source | Format | Notes |
|---|---|---|---|
| Stable Diffusion v1.5 | Hugging Face `qualcomm/Stable-Diffusion-v1.5` — https://huggingface.co/qualcomm/Stable-Diffusion-v1.5 | `PRECOMPILED_QNN_ONNX`, w8a16, 512×512 | Text encoder CLIP ViT-L/14 (768-dim), UNet, VAE decoder. Qualcomm's table: text encoder ~1.7 ms, UNet ~59 ms/step on 8 Elite. |
| ControlNet Canny | Hugging Face `qualcomm/ControlNet-Canny` — https://huggingface.co/qualcomm/ControlNet-Canny | `PRECOMPILED_QNN_ONNX`, w8a16, 512×512 | ControlNet v1.1, 361M params, **1.4 GB** (stated on the HF page). ControlNet ~22 ms/step on 8 Elite. Inputs: latent, timestep, text_emb, image_cond (Canny hint 0..1). Outputs: 13 residuals. |

Also in the SD 1.5 bundle: CLIP `vocab.json` + `merges.txt` (tokenizer).

**Do NOT download yet in the scaffold step.** Total is roughly 3 GB
(SD 1.5 bundle ~1–2 GB — verify the exact size on the download page —
plus ControlNet 1.4 GB). Free ~4 GB on the Pad first.

Reference implementation to copy the wiring from (do not re-derive it):
- https://github.com/carrycooldude/On-Device-Image-Generation — minimal
  Android app, same stack (ONNX Runtime Android QNN 1.29.0 + QNN Runtime
  2.50.0), SD 1.5 / SD 2.1 / ControlNet Canny. Includes the ONNX wrapper
  patch script for INT16↔UINT16 compatibility.
- https://github.com/AlexMelanFromRingo/npu-lab — `OrtNpuRunner.kt`,
  QNN EP session options (`addQnn(backend_path=…/libQnnHtp.so,
  htp_performance_mode=burst)`, `ep.context_enable=1`).

## 2. Patch the ONNX wrappers (required)

Qualcomm's precompiled `.onnx` wrappers need patching for ONNX Runtime
Java INT16↔UINT16 compatibility. From the reference repo:

```bash
python scripts/patch_qnn_onnx_wrappers.py /path/to/bundle_dir
```

Do this on a PC/Mac before sideloading. If this step is skipped,
session creation fails with a type error — that is the most common
first-run failure, not a model problem.

## 3. Install on the Pad (sideload, no account needed for the files)

```bash
adb push <bundle_dir>/. \
  /sdcard/Android/data/com.chao.scenbox/files/models/<model_id>/
# <model_id> is stable_diffusion_v1_5 or controlnet_canny
```

The app's `ModelManager` checks that directory at launch and reports
exactly which files are missing. No new account is needed to download
from Hugging Face (public repos); Qualcomm AI Hub Workbench sign-up is
only needed if you want to compile/export a custom model on Qualcomm's
hosted devices — not for these pre-exported bundles.

## 4. If the plain "Snapdragon 8 Elite" build is missing

Use the Qualcomm AI Hub Models library to export one for that chipset:
https://github.com/qualcomm/ai-hub-models (models: `stable_diffusion_v1_5`,
`controlnet_canny`). Export is x86 Linux only (QAIRT SDK) — do it on a
PC / Linux VM, not on the Mac directly, not on the Pad.

## 5. Rough-pass checkpoint (open question)

Stock SD 1.5 needs ~20 steps for a good image; 4 steps of it is noise,
not a "rough sketch". A true 1–4 step rough pass needs an SD-Turbo / LCM
checkpoint converted the same QNN way. Decide after the first timing run:
(a) Turbo/LCM for rough + SD 1.5 img2img for detail, or
(b) show the SD 1.5 latent after 4 steps (extra VAE decode per preview).
Do not buy/build around (a) until that checkpoint is in hand.
