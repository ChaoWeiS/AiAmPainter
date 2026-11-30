# Models — DO NOT commit model files here

This folder is intentionally empty in git. Model bundles are ~1–2 GB
each and device-specific. Place downloaded, patched bundles here on
the BUILD machine only, or sideload them to the Pad (see docs/MODELS.md):

```
app/src/main/assets/models/        <- build-time copy (optional)
# or, preferred at runtime:
/sdcard/Android/data/com.chao.scenbox/files/models/
  stable_diffusion_v1_5/
  controlnet_canny/
```

The app checks the runtime location first (ModelManager.modelsDir).
Do NOT download multi-GB files in this scaffold step.
