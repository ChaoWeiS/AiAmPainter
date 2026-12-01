"""
Train the "Celestial" style (from Chao's reference video) into Stable
Diffusion 1.5 as a LoRA, then merge it into a full model for the Pad.

Runs on "the Legend": Windows 11, AMD RX 9070 XT (16 GB), AMD's PyTorch
for Windows (ROCm 7.2.1 — see setup_windows.bat). Also runs on any
CUDA GPU or Linux ROCm.

What it does
  1. Loads SD 1.5 (stable-diffusion-v1-5/stable-diffusion-v1-5, fp16
     files, ~2 GB download the first time).
  2. Trains a small LoRA on the UNet only (the text encoder and VAE stay
     stock — the Pad's precompiled text encoder / VAE bundles keep
     working; only the painting UNet gets replaced).
  3. Saves preview images every --sample-every steps to output/samples/
     so you can SEE the style arrive (step 0 = the plain model).
  4. Saves the LoRA, then merges it into a full SD 1.5 model in
     output/celestial_sd15/ — that folder is what gets compiled for the
     Pad's NPU next (Qualcomm AI Hub).

Usage
  python train_celestial.py --data celestial_style_training_set.zip
  options: --steps 1500 --rank 16 --lr 1e-4 --batch 2 --merge-scale 0.9
"""
import argparse
import glob
import math
import os
import random
import time
import zipfile

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
TRIGGER = "celestialxianxia style"
SAMPLE_SUBJECTS = [
    "wooden pillars, balcony over a sea of clouds, waterfall",
    "ancient chinese pagoda on a cliff, lanterns at night, moon",
    "woman in flowing white hanfu on a snowy terrace",
    "white crane flying past tiered temples in mist",
]
NEGATIVE = "line art, sketch, monochrome, blurry, lowres, text, watermark, deformed"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="auto",
                   help="training zip or folder (jpg + txt captions); 'auto' = find it next to this script")
    p.add_argument("--out", default="output")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--caption-dropout", type=float, default=0.1,
                   help="share of steps trained with an empty caption (keeps CFG working)")
    p.add_argument("--sample-every", type=int, default=250)
    p.add_argument("--merge-scale", type=float, default=0.9,
                   help="how strongly the style is baked into the merged model")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--trigger", default=None,
                   help="style word; default: read from the captions (text before the first comma)")
    return p.parse_args()


IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def find_images(data, workdir):
    """Accepts the frames however they arrived: a .zip, a folder, a folder
    holding the .zip (browsers/Windows sometimes unpack downloads), nested
    subfolders, any image extension case."""
    if data == "auto":
        # Look next to this script for anything named like the frames.
        here = os.path.dirname(os.path.abspath(__file__))
        names = sorted(os.listdir(here))
        hits = [n for n in names
                if ("celestial" in n.lower() or "training_set" in n.lower())
                and n.lower() not in ("output",)]
        # Prefer a real zip, then a folder, then anything else that matched.
        # (newest first, so a re-downloaded / v2 set wins over an old one)
        hits.sort(key=lambda n: (not zipfile.is_zipfile(os.path.join(here, n)),
                                 not os.path.isdir(os.path.join(here, n)),
                                 -os.path.getmtime(os.path.join(here, n))))
        if not hits:
            print(f"No training frames found in {here}. This folder contains:")
            for n in names:
                fp = os.path.join(here, n)
                kind = "folder" if os.path.isdir(fp) else f"{os.path.getsize(fp):,} bytes"
                print(f"  {n!r}  ({kind})")
            raise SystemExit("Send this list to Claude.")
        data = os.path.join(here, hits[0])
        print(f"Using training frames: {hits[0]!r}")
    data = os.path.abspath(data)
    if not os.path.exists(data):
        raise SystemExit(f"Training frames not found: {data}")
    dest = os.path.join(os.path.abspath(workdir), "dataset")

    def extract(zpath):
        target = os.path.join(dest, os.path.splitext(os.path.basename(zpath))[0])
        if not os.path.isdir(target):
            print(f"Unzipping {zpath} ...")
            with zipfile.ZipFile(zpath) as z:
                z.extractall(target)
        return target

    roots = []
    if os.path.isfile(data):
        if zipfile.is_zipfile(data):
            roots.append(extract(data))
        else:
            raise SystemExit(f"{data!r} is a file but not a complete zip "
                             f"({os.path.getsize(data):,} bytes) — the download may be unfinished. "
                             "Download it again.")
    else:
        roots.append(data)
        # A zip sitting inside the folder (e.g. the download was wrapped).
        for dirpath, _, files in os.walk(data):
            for f in files:
                fp = os.path.join(dirpath, f)
                if f.lower().endswith(".zip") and zipfile.is_zipfile(fp):
                    roots.append(extract(fp))

    imgs = []
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(IMG_EXT):
                    imgs.append(os.path.join(dirpath, f))
    imgs = sorted(set(imgs))
    if not imgs:
        print(f"No images found. What is inside {data}:")
        for dirpath, dirs, files in os.walk(data):
            depth = dirpath[len(data):].count(os.sep)
            if depth > 2:
                continue
            print("  " * depth + (os.path.basename(dirpath) or dirpath) + os.sep)
            for f in files[:10]:
                print("  " * (depth + 1) + f)
        raise SystemExit("Send this list to Claude.")
    items = []
    for img in imgs:
        txt = os.path.splitext(img)[0] + ".txt"
        cap = open(txt, encoding="utf-8").read().strip() if os.path.exists(txt) else TRIGGER
        items.append((img, cap))
    return items


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    samples_dir = os.path.join(args.out, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible to PyTorch. Re-run setup_windows.bat and check the AMD driver.")
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    # bf16 on RDNA4 / recent GPUs, else fp16.
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print("mixed precision:", amp_dtype)

    from diffusers import DDPMScheduler, DPMSolverMultistepScheduler, StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    items = find_images(args.data, args.out)
    print(f"{len(items)} training images")
    trigger = args.trigger
    if not trigger:
        from collections import Counter
        heads = Counter(c.split(",")[0].strip() for _, c in items if c)
        trigger = heads.most_common(1)[0][0] if heads else TRIGGER
    print(f"style word: '{trigger}'")
    sample_prompts = [f"{trigger}, {s}" for s in SAMPLE_SUBJECTS]

    print("Loading Stable Diffusion 1.5 (first run downloads ~2 GB)...")
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE, variant="fp16", torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False,
    )
    vae, text_encoder, tokenizer, unet = pipe.vae, pipe.text_encoder, pipe.tokenizer, pipe.unet
    noise_scheduler = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    vae.to(dev, dtype=amp_dtype)
    text_encoder.to(dev, dtype=amp_dtype)
    unet.to(dev)  # fp32 master weights; LoRA params train in fp32

    unet.add_adapter(LoraConfig(
        r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    print(f"trainable LoRA params: {sum(p.numel() for p in params) / 1e6:.1f} M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)

    tf = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    def batch_iter():
        while True:
            order = items[:]
            random.shuffle(order)
            for i in range(0, len(order) - args.batch + 1, args.batch):
                chunk = order[i:i + args.batch]
                pix = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in chunk])
                caps = ["" if random.random() < args.caption_dropout else c for _, c in chunk]
                yield pix, caps

    def encode_text(caps):
        ids = tokenizer(caps, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            return text_encoder(ids)[0]

    @torch.no_grad()
    def sample(step):
        unet.eval()
        sp = StableDiffusionPipeline(
            vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
            scheduler=DPMSolverMultistepScheduler.from_config(noise_scheduler.config),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        )
        sp.set_progress_bar_config(disable=True)
        imgs = []
        with torch.autocast("cuda", dtype=amp_dtype):
            for i, prompt in enumerate(sample_prompts):
                g = torch.Generator(device=dev).manual_seed(42 + i)
                imgs.append(sp(prompt, negative_prompt=NEGATIVE, num_inference_steps=20,
                               guidance_scale=7.5, generator=g).images[0])
        w, h = imgs[0].size
        grid = Image.new("RGB", (w * len(imgs), h))
        for i, im in enumerate(imgs):
            grid.paste(im, (i * w, 0))
        path = os.path.join(samples_dir, f"step_{step:05d}.jpg")
        grid.save(path, quality=90)
        print(f"  preview saved: {path}")
        unet.train()

    print("Preview of the plain model (before training)...")
    sample(0)

    unet.train()
    data = batch_iter()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            pix, caps = next(data)
            pix = pix.to(dev, dtype=amp_dtype)
            with torch.no_grad():
                latents = vae.encode(pix).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents)
            t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=dev)
            noisy = noise_scheduler.add_noise(latents, noise, t)
            emb = encode_text(caps)
            with torch.autocast("cuda", dtype=amp_dtype):
                pred = unet(noisy, t, emb).sample
            loss = F.mse_loss(pred.float(), noise.float()) / args.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        # cosine LR with a short warm-up
        warm = 50
        lr = args.lr * (step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (args.steps - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 25 == 0:
            el = time.time() - t0
            eta = el / step * (args.steps - step)
            print(f"step {step}/{args.steps}  loss {loss.item() * args.grad_accum:.4f}  "
                  f"lr {lr:.2e}  {el / 60:.1f} min, ~{eta / 60:.0f} min left")
        if step % args.sample_every == 0 or step == args.steps:
            sample(step)

    lora_dir = os.path.join(args.out, "celestial_lora")
    StableDiffusionPipeline.save_lora_weights(
        lora_dir, unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
    )
    print("LoRA saved:", lora_dir)

    # Merge into a full model (what the Pad's NPU compile needs).
    del pipe, unet, vae, text_encoder
    torch.cuda.empty_cache()
    print(f"Merging the style into SD 1.5 (scale {args.merge_scale})...")
    merged = StableDiffusionPipeline.from_pretrained(
        BASE, variant="fp16", torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False,
    )
    merged.load_lora_weights(lora_dir)
    merged.fuse_lora(lora_scale=args.merge_scale)
    merged.unload_lora_weights()
    merged_dir = os.path.join(args.out, "celestial_sd15")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    print("Merged model saved:", merged_dir)
    print("\nDONE. Look at output/samples/ — the last image should look like the video.")
    print("Then send Claude the samples (and keep output/celestial_sd15 for the NPU compile).")


if __name__ == "__main__":
    main()
