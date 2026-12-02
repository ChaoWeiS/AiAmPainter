"""
Make a style-training set from videos — links you choose, or files you
drop in — ready for train.bat.

  make_dataset.bat https://www.tiktok.com/@someone/video/123 ...
  make_dataset.bat            (uses links.txt and the videos folder)

Pipeline (the same steps used by hand for the first Celestial set):
  1. Download each link with yt-dlp (max --max-videos per run).
  2. Find every shot cut (ffmpeg scene detection), take one frame from
     the middle of each shot. The first/last 3 s are skipped (TikTok
     puts its logo / end card there).
  3. Crop to a square: tall videos from the TOP (TikTok's moving
     watermark sits in the lower half after the opening), wide videos
     from the centre. Resize to 512x512.
  4. Drop blurry frames (motion smears) and near-duplicates (held shots).
  5. Caption every frame with a small captioning model on the GPU
     (BLIP), prefixed with the style word: "<trigger> style, <caption>".
  6. Zip as <name>_training_set.zip next to this script — train.bat
     picks the newest set automatically.

Please only use videos you have the right to use (your own, or creators
who allow it), keep the result for personal use, and respect TikTok's
terms — this tool deliberately takes individual links, not whole
channels.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT_DS = (".jpg", ".jpeg", ".png", ".webp")


def ffmpeg_exe():
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found — run: pip install imageio-ffmpeg")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("links", nargs="*", help="video links (also read from links.txt)")
    p.add_argument("--name", default="mystyle", help="style word, e.g. celestialxianxia")
    p.add_argument("--videos-dir", default=os.path.join(HERE, "videos"),
                   help="folder of video files to include (and where downloads go)")
    p.add_argument("--max-videos", type=int, default=10)
    p.add_argument("--scene-threshold", type=float, default=0.3)
    p.add_argument("--min-sharpness", type=float, default=60.0,
                   help="frames blurrier than this are dropped")
    p.add_argument("--dup-threshold", type=float, default=1.5,
                   help="colour+layout similarity (0-2) above which a frame repeats the previous one; "
                        "1.5 caught 8/10 known repeats with no false hits on the Celestial video")
    p.add_argument("--merge-with", default=None,
                   help="an existing training zip (e.g. celestial_training_set_v3_scenery.zip) to "
                        "include as-is, captions kept — grows a style with new videos")
    p.add_argument("--no-captioner", action="store_true",
                   help="skip the AI captioner (caption = style word only)")
    return p.parse_args()


# ---------------------------------------------------------------- download

def download(links, out_dir, limit):
    if not links:
        return
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        raise SystemExit("yt-dlp not installed — run: pip install yt-dlp")
    os.makedirs(out_dir, exist_ok=True)
    links = links[:limit]
    print(f"Downloading {len(links)} video(s)...")
    import yt_dlp
    opts = {
        "outtmpl": os.path.join(out_dir, "%(uploader_id)s_%(id)s.%(ext)s"),
        "format": "bv*+ba/b",
        "noplaylist": True,          # one video per link, never a whole feed
        "playlistend": 1,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        for url in links:
            try:
                ydl.download([url])
                print("  ok:", url)
            except Exception as e:
                print("  FAILED:", url, "-", str(e)[:200])


# ---------------------------------------------------------------- frames

def probe(ff, path):
    r = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True)
    text = r.stderr
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    size = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", text)
    seconds = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else 0.0
    w, h = (int(size.group(1)), int(size.group(2))) if size else (0, 0)
    return seconds, w, h


def scene_times(ff, path, threshold):
    r = subprocess.run(
        [ff, "-hide_banner", "-i", path, "-vf", f"select='gt(scene,{threshold})',showinfo",
         "-vsync", "vfr", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", r.stderr)]


def grab(ff, path, t, w, h, dst):
    side = min(w, h)
    if h > w:   # tall: square from the top (below any status bar)
        y = min(int(h * 0.04), h - side)
        crop = f"crop={side}:{side}:0:{y}"
    else:       # wide or square: centre
        crop = f"crop={side}:{side}:{(w - side) // 2}:{(h - side) // 2}"
    subprocess.run(
        [ff, "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
         "-vf", f"{crop},scale=512:512", "-q:v", "2", dst],
        check=False,
    )
    return os.path.exists(dst)


def sharpness(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def look(img):
    """Colour histogram + 16x16 layout, for spotting a held / slowly
    moving shot that the cut detector split in two. (A plain image hash
    missed these: the camera keeps moving.)"""
    a = np.asarray(img)
    hist = np.concatenate([np.histogram(a[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)])
    hist = hist.astype(float) / hist.sum()
    lay = np.asarray(img.convert("L").resize((16, 16)), dtype=float).flatten()
    lay = (lay - lay.mean()) / (lay.std() + 1e-6)
    return hist, lay


def same_shot(a, b, threshold):
    colour = 1 - 0.5 * np.abs(a[0] - b[0]).sum()
    layout = float((a[1] * b[1]).mean())
    return colour + layout >= threshold


# ---------------------------------------------------------------- captions

def load_captioner():
    try:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError:
        print("transformers not available — captions will be the style word only")
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading captioner (BLIP, first run downloads ~1 GB) on {dev}...")
    name = "Salesforce/blip-image-captioning-large"
    proc = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name).to(dev).eval()

    def caption(img):
        with torch.no_grad():
            inputs = proc(images=img, return_tensors="pt").to(dev)
            out = model.generate(**inputs, max_new_tokens=30, num_beams=3)
        text = proc.decode(out[0], skip_special_tokens=True).strip()
        # BLIP-large sometimes starts with "arafed"/"there is" filler.
        text = re.sub(r"^(arafed|araffe|there is|there are)\s+", "", text)
        return text

    return caption


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    ff = ffmpeg_exe()
    name = re.sub(r"[^a-z0-9]", "", args.name.lower()) or "mystyle"
    trigger = f"{name} style"

    links = list(args.links)
    links_file = os.path.join(HERE, "links.txt")
    if os.path.exists(links_file):
        links += [l.strip() for l in open(links_file, encoding="utf-8")
                  if l.strip() and not l.startswith("#")]
    download(links, args.videos_dir, args.max_videos)

    videos = sorted(
        f for f in glob.glob(os.path.join(args.videos_dir, "*"))
        if f.lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".m4v"))
    )[: max(args.max_videos, 1) * 4]
    if not videos:
        raise SystemExit(f"No videos. Put links in links.txt or video files in {args.videos_dir}")

    work = os.path.join(HERE, "dataset_work", name)
    os.makedirs(work, exist_ok=True)
    kept = []
    dropped_blur = dropped_dup = 0
    for vi, path in enumerate(videos):
        dur, w, h = probe(ff, path)
        if not w or dur < 4:
            print("  skipping (unreadable/too short):", os.path.basename(path))
            continue
        cuts = [0.0] + scene_times(ff, path, args.scene_threshold) + [dur]
        mids = []
        for a, b in zip(cuts, cuts[1:]):
            t = a + min(1.5, (b - a) / 2)
            if 3.0 <= t <= dur - 3.0 and b - a >= 0.6:
                mids.append(t)
        print(f"{os.path.basename(path)}: {dur:.0f}s, {w}x{h}, {len(mids)} shots")
        prev = None
        for si, t in enumerate(mids):
            dst = os.path.join(work, f"v{vi:02d}_s{si:03d}.jpg")
            if not grab(ff, path, t, w, h, dst):
                continue
            img = Image.open(dst).convert("RGB")
            if sharpness(img) < args.min_sharpness:
                dropped_blur += 1
                os.remove(dst)
                continue
            cur = look(img)
            if prev is not None and same_shot(cur, prev, args.dup_threshold):
                dropped_dup += 1
                os.remove(dst)
                continue
            prev = cur
            kept.append(dst)
    print(f"Kept {len(kept)} frames (dropped {dropped_blur} blurry, {dropped_dup} duplicates)")
    if len(kept) < 20:
        print("WARNING: fewer than 20 frames — add more videos for a reliable style.")

    caption = None if args.no_captioner else load_captioner()
    for i, f in enumerate(kept):
        desc = caption(Image.open(f).convert("RGB")) if caption else ""
        with open(os.path.splitext(f)[0] + ".txt", "w", encoding="utf-8") as fh:
            fh.write(f"{trigger}, {desc}" if desc else trigger)
        if caption and (i + 1) % 20 == 0:
            print(f"  captioned {i + 1}/{len(kept)}")

    merged = 0
    base = None
    if args.merge_with:
        base = args.merge_with if os.path.isabs(args.merge_with) else os.path.join(HERE, args.merge_with)
        if not zipfile.is_zipfile(base):
            raise SystemExit(f"--merge-with: not a zip: {base}")
    out = os.path.join(HERE, f"{name}_training_set.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in kept:
            z.write(f, os.path.basename(f))
            z.write(os.path.splitext(f)[0] + ".txt", os.path.basename(os.path.splitext(f)[0] + ".txt"))
        if base:
            # Earlier set as-is (hand-checked frames + captions), prefixed so
            # names can't collide with the new frames.
            with zipfile.ZipFile(base) as zb:
                for info in zb.infolist():
                    if info.is_dir():
                        continue
                    leaf = os.path.basename(info.filename)
                    z.writestr("base_" + leaf, zb.read(info))
                    if leaf.lower().endswith(IMG_EXT_DS):
                        merged += 1
    total = len(kept) + merged
    print(f"\nDONE: {out}  ({len(kept)} new + {merged} from {os.path.basename(base) if base else '-'} "
          f"= {total} images, style word '{trigger}')")
    print(f"Check a few .txt captions in {work}, then run: train.bat --trigger \"{trigger}\"")


if __name__ == "__main__":
    sys.exit(main())
