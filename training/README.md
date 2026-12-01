# Training the Celestial style (on "the Legend")

Teaches Stable Diffusion 1.5 the look of Chao's reference video, then
merges it into a model that can be compiled for the Pad's NPU.

**PC:** Windows 11 · AMD RX 9070 XT (16 GB) · AMD's official PyTorch
for Windows (ROCm 7.2.1).

## Steps

1. **Driver:** AMD Software: Adrenalin Edition **26.2.2 or newer**.
2. **Python 3.12** from python.org (tick *Add python.exe to PATH*).
3. Copy this `training` folder to the PC, and put
   `celestial_style_training_set.zip` inside it.
4. Double-click **`setup_windows.bat`** (once, ~10 min). The last line
   must say `GPU found: True AMD Radeon RX 9070 XT`.
5. Double-click **`train.bat`**. First run downloads SD 1.5 (~2 GB).
   Training is 1500 steps; the window shows time left.
6. Watch **`output/samples/`** — `step_00000.jpg` is the plain model,
   each later one should look more like the video.

## Output

- `output/celestial_lora/` — the style itself (small, ~13 MB).
- `output/celestial_sd15/` — full SD 1.5 with the style merged in. This
  is what gets compiled for the Pad's NPU (Qualcomm AI Hub) next.

## Tuning (add to train.bat's command line)

- Style too weak: `--steps 2500` or `--merge-scale 1.0`
- Too "copied" from the video / stiff: `--steps 1000` or `--merge-scale 0.7`
- Out of memory: `--batch 1 --grad-accum 4`

The training frames come from another creator's video — keep the
trained style for personal use.

## Making a new style set from videos

`make_dataset.bat --name mystyle <video link> [<link> ...]` — or put
links in `links.txt` and/or video files in `videos\`, then run it.
It downloads each link (one video per link, max 5 per run), takes one
frame from the middle of every shot, crops square (watermark-safe),
drops blurry frames and repeats, captions each frame with BLIP on the
GPU as `mystyle style, <description>`, and writes
`mystyle_training_set.zip`. Check a few captions, then run `train.bat`
(it uses the newest set and reads the style word from the captions).

Only use videos you have the right to use, and keep results personal.
