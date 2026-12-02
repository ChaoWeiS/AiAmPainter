#!/usr/bin/env bash
# =====================================================================
# Compile the trained style for the Pad's NPU (Snapdragon 8 Elite).
# Run INSIDE Ubuntu (WSL) on the Legend:
#
#   bash /mnt/d/Projects/AiAmPainter_training_kit/compile_for_pad.sh
#
# What it does (Qualcomm's documented custom-weights flow):
#   1. Sets up Python + Qualcomm AI Hub Models (+ AIMET, Linux-only).
#   2. Copies your merged model (output/celestial_sd15) and adds the
#      ControlNet-Canny weights the Pad's pipeline uses.
#   3. Builds calibration data from YOUR training frames + captions
#      (prompts + canny line images), so quantization is tuned to the
#      Celestial look.
#   4. Quantizes text_encoder, unet, vae, controlnet with AIMET (w8a16).
#      CPU-heavy: several hours. Resumable — re-run to continue.
#   5. Compiles on Qualcomm's servers for "Samsung Galaxy S25 (Family)"
#      (sm8750-ac — the same target as the Pad's current models), as
#      precompiled_qnn_onnx, and copies the result to
#      <kit>/output/pad_models/ on Windows.
#
# Needs: ~40 GB free on C:, ~26 GB RAM for WSL (.wslconfig), internet,
# your AI Hub token (picked up from Windows if you already ran
# `qai-hub configure` there).
# =====================================================================
set -euo pipefail

KIT="${1:-/mnt/d/Projects/AiAmPainter_training_kit}"
MODEL_WIN="$KIT/output/celestial_sd15"
WORK="$HOME/aiampainter_compile"
DEVICE="Samsung Galaxy S25 (Family)"
NUM_SAMPLES="${NUM_SAMPLES:-100}"

say() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\nScreenshot this and send it to Claude.\n' "$*"; exit 1; }

[ -d "$KIT" ] || die "Training folder not found: $KIT (pass the right path as the first argument)"

# Everything printed also goes to <kit>/compile_log.txt, so Claude can read
# it directly from the shared training folder (no screenshots needed).
LOG="$KIT/compile_log.txt"
echo "===== run started $(date) =====" >> "$LOG"
exec > >(tee -a "$LOG") 2>&1
[ -f "$MODEL_WIN/model_index.json" ] || die "Merged model not found: $MODEL_WIN — run train.bat first"
mkdir -p "$WORK"
cd "$WORK"

# ---------------------------------------------------------------- 1. setup
if [ ! -f "$WORK/.setup_done" ]; then
  say "1/5 Installing system packages (asks for your Ubuntu password)"
  sudo apt-get update -y
  sudo apt-get install -y python3 python3-venv python3-pip git libgl1 libglib2.0-0 rsync
  python3 -m venv "$WORK/venv"
  # shellcheck disable=SC1091
  source "$WORK/venv/bin/activate"
  pip install -U pip wheel
  say "Installing Qualcomm AI Hub Models + AIMET (a few GB, takes a while)"
  pip install "qai-hub-models[controlnet-canny]" opencv-python-headless
  pip install qai_hub_models_cli 2>/dev/null || true
  touch "$WORK/.setup_done"
fi
# shellcheck disable=SC1091
source "$WORK/venv/bin/activate"
# AIMET + the pinned diffusers/transformers versions come from the model's
# own requirements files (shipped inside the installed package), so they
# always match the installed qai-hub-models version.
if ! python -c "import aimet_onnx" 2>/dev/null; then
  say "Installing AIMET + Stable Diffusion requirements (matching qai-hub-models)"
  QAIHM_DIR="$(python -c 'import os, qai_hub_models; print(os.path.dirname(qai_hub_models.__file__))')"
  for req in "$QAIHM_DIR/models/templates/diffusion/requirements.txt" \
             "$QAIHM_DIR/models/controlnet_canny/requirements.txt"; do
    if [ -f "$req" ]; then
      echo "  pip install -r $req"
      pip install -r "$req" || die "Installing $req failed"
    else
      echo "  (not found: $req)"
    fi
  done
  python -c "import aimet_onnx" 2>/dev/null || pip install "aimet-onnx" || true
fi
python -c "import aimet_onnx" 2>/dev/null || die "AIMET still missing — send Claude the lines above"
python -c "import aimet_onnx, diffusers, transformers; print('AIMET', getattr(aimet_onnx, '__version__', '?'), '| diffusers', diffusers.__version__, '| transformers', transformers.__version__)"

# Work around a qai-hub-models bug in the local-checkpoint path
# ("'TextEncoderWrapper' object has no attribute 'get_input_spec'").
python - <<'PYPATCH'
"""
Patch a bug in qai-hub-models' checkpoint.onnx_from_pretrained: for local /
unquantized checkpoints it calls get_input_spec()/get_output_spec() on the
RAW torch wrapper (e.g. TextEncoderWrapper), which doesn't have them.
Those methods live on the (abstract) *Base classes and only read
self.seq_len / self.text_emb_dim (77 / 768 for SD 1.5). So call them on a
tiny stand-in object carrying those values. Idempotent; replaces v1.
"""
import os
import re
import sys

import qai_hub_models

path = os.path.join(os.path.dirname(qai_hub_models.__file__), "utils", "checkpoint.py")
src = open(path, encoding="utf-8").read()
V2 = "# [aiampainter patch v2] spec owner"
if V2 in src:
    print("checkpoint.py already patched (v2)")
    sys.exit(0)

# Remove the v1 block if present.
src = re.sub(
    r"        # \[aiampainter patch\] spec owner\n(?:.*\n)*?\s+break\n",
    "",
    src,
    count=1,
)

anchor = "        fp_model_typed = cast(\"WorkbenchModel\", fp_model)\n"
if anchor not in src:
    print("WARNING: patch anchor not found - qai-hub-models changed; not patching")
    sys.exit(0)

block = anchor + "        " + V2 + "\n" + '''        if not hasattr(fp_model, "get_input_spec"):
            import types as _aip_types

            def _aip_bind(_base, _name, _owner):
                for _k in _base.__mro__:
                    if _name in _k.__dict__:
                        _raw = _k.__dict__[_name]
                        if isinstance(_raw, staticmethod):
                            return _raw.__func__
                        if isinstance(_raw, classmethod):
                            return _raw.__func__.__get__(_base)
                        return _raw.__get__(_owner)
                raise AttributeError(_name)

            for _base in cls.__mro__[1:]:
                _n = _base.__name__
                if (_n.endswith("Base") and "Quantizable" not in _n
                        and "get_input_spec" in _base.__dict__):
                    _owner = _aip_types.SimpleNamespace(
                        seq_len=getattr(cls, "seq_len", 77) if isinstance(getattr(cls, "seq_len", 77), int) else 77,
                        text_emb_dim=768,
                        model=fp_model,
                    )
                    _owner.get_input_spec = _aip_bind(_base, "get_input_spec", _owner)
                    _owner.get_output_spec = _aip_bind(_base, "get_output_spec", _owner)
                    fp_model_typed = _owner
                    break
'''
src = src.replace(anchor, block, 1)
open(path, "w", encoding="utf-8").write(src)
print("patched (v2)", path)
PYPATCH

# Second qai-hub-models gap: the calibration builder asserts the UNet is the
# plain-SD UnetBase, but for ControlNet it is ControlUnetBase (which the rest
# of that code supports). Relax the assert. Idempotent.
python - <<'PYPATCH2'
import os, qai_hub_models
p = os.path.join(os.path.dirname(qai_hub_models.__file__), "models", "templates", "diffusion", "dataset.py")
s = open(p, encoding="utf-8").read()
old = "        assert issubclass(unet_cls, UnetBase)\n"
new = "        assert issubclass(unet_cls, UnetBase) or unet_cls.__name__.startswith(\"ControlUnet\")  # [aiampainter patch]\n"
if "[aiampainter patch]" in s:
    print("dataset.py already patched")
elif old in s:
    open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))
    print("patched", p)
else:
    print("WARNING: dataset.py anchor not found; not patching")
PYPATCH2

# ---------------------------------------------------------------- token
if ! qai-hub list-devices >/dev/null 2>&1; then
  WINHOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')" 2>/dev/null || true)"
  if [ -n "$WINHOME" ] && [ -f "$WINHOME/.qai_hub/client.ini" ]; then
    mkdir -p "$HOME/.qai_hub"
    cp "$WINHOME/.qai_hub/client.ini" "$HOME/.qai_hub/client.ini"
  fi
fi
qai-hub list-devices 2>/dev/null | grep -q "Galaxy S25" \
  || die "AI Hub token not set in Ubuntu. Run:  source $WORK/venv/bin/activate && qai-hub configure --api_token <your token>  then re-run this script."

# ---------------------------------------------------------------- 2. checkpoint
CKPT="$WORK/ckpt"
if [ ! -f "$WORK/.ckpt_done" ]; then
  say "2/5 Copying your trained model into Ubuntu"
  rsync -a --delete "$MODEL_WIN/" "$CKPT/"
  say "Adding ControlNet-Canny weights (lllyasviel/sd-controlnet-canny)"
  python - "$CKPT" <<'PY'
import sys
from diffusers import ControlNetModel
ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny").save_pretrained(sys.argv[1] + "/controlnet")
print("controlnet added")
PY
  touch "$WORK/.ckpt_done"
fi

# qai-hub-models only treats a local folder as a Hugging Face checkpoint
# ("HF_LOCAL") if it contains files named config.yaml + model.safetensor;
# the real loading then uses the standard from_pretrained (config.json +
# *.safetensors). Diffusers saves neither marker, so add empty ones —
# otherwise: "unsupported checkpoint type CheckpointType.INVALID".
for sub in text_encoder unet vae controlnet; do
  [ -d "$CKPT/$sub" ] || die "Missing $CKPT/$sub"
  [ -f "$CKPT/$sub/config.yaml" ] || : > "$CKPT/$sub/config.yaml"
  [ -f "$CKPT/$sub/model.safetensor" ] || : > "$CKPT/$sub/model.safetensor"
done

# ---------------------------------------------------------------- 3. calibration data
if [ ! -f "$WORK/.calib_done" ]; then
  say "3/5 Building calibration data from your training frames"
  python - "$KIT" "$WORK" "$NUM_SAMPLES" <<'PY'
import glob, os, random, sys
import cv2, numpy as np, torch
kit, work, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
imgs = sorted(glob.glob(os.path.join(kit, "output", "dataset", "**", "*.jpg"), recursive=True))
if not imgs:
    sys.exit(f"No training frames under {kit}/output/dataset — run train.bat first")
random.seed(0)
random.shuffle(imgs)
prompts, conds = [], []
for i in range(n):
    p = imgs[i % len(imgs)]
    txt = os.path.splitext(p)[0] + ".txt"
    prompts.append(open(txt, encoding="utf-8").read().strip() if os.path.exists(txt) else "celestialxianxia style")
    g = cv2.cvtColor(cv2.resize(cv2.imread(p), (512, 512)), cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 100, 200).astype(np.float32) / 255.0
    conds.append(torch.from_numpy(np.stack([e, e, e]))[None])  # NCHW [1,3,512,512], 0..1
with open(os.path.join(work, "prompts.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(prompts) + "\n")
torch.save(conds, os.path.join(work, "image_cond.pt"))
print(f"{n} prompts + canny images from {len(imgs)} frames")
PY
  touch "$WORK/.calib_done"
fi

# ---------------------------------------------------------------- 4. quantize
QUANT="$WORK/quant"
for comp in text_encoder unet vae controlnet; do
  if [ -f "$WORK/.q_$comp" ]; then echo "already quantized: $comp"; continue; fi
  say "4/5 Quantizing $comp with AIMET (CPU — unet/controlnet take hours; safe to leave running)"
  python -m qai_hub_models.models.controlnet_canny.quantize \
    --component "$comp" \
    --checkpoint "$CKPT" \
    -o "$QUANT" \
    --prompt "$WORK/prompts.txt" \
    --image-cond "$WORK/image_cond.pt" \
    --num-samples "$NUM_SAMPLES" \
    --host-device cpu \
    || die "Quantizing $comp failed"
  touch "$WORK/.q_$comp"
done

# ---------------------------------------------------------------- 5. compile
EXPORT="$WORK/export"
say "5/5 Compiling on Qualcomm AI Hub for $DEVICE (precompiled_qnn_onnx)"
if command -v qai-hub-models >/dev/null 2>&1; then
  qai-hub-models export controlnet_canny \
    --checkpoint "$QUANT" --device "$DEVICE" \
    --target-runtime precompiled_qnn_onnx --precision w8a16 \
    --output-dir "$EXPORT" --skip-inferencing \
    || die "Compile/export failed"
else
  python -m qai_hub_models.models.controlnet_canny.export \
    --checkpoint "$QUANT" --device "$DEVICE" \
    --target-runtime precompiled_qnn_onnx --precision w8a16 \
    --output-dir "$EXPORT" --skip-inferencing \
    || die "Compile/export failed"
fi

OUT_WIN="$KIT/output/pad_models"
mkdir -p "$OUT_WIN"
rsync -a "$EXPORT/" "$OUT_WIN/"
say "DONE"
echo "Compiled models copied to Windows: ${OUT_WIN}"
echo "Send Claude this list:"
find "$OUT_WIN" -maxdepth 4 -type f -printf '  %P  (%s bytes)\n' | sort | head -60
