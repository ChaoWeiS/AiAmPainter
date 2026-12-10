"""
SDXS look test 2: hard vs soft objects.
Hard objects (buildings, roads) keep crisp outlines. Soft objects (cars, trees, cliffs)
are drawn only as a blurred silhouette outline, so the AI reads "something this big
goes here" instead of "a flat-sided box goes here".
Output: looktest/<scene>_soft.png  -  top row: what the app sends, bottom row: the painting.
Columns: all hard | soft (light blur) | soft (heavy blur).
"""
import os, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageChops
from sdxs_looktest import look_at, RES, BASE_REPO, SKETCH_REPO, OUT, label
import math


def project_faces(obj, eye, r, u, f, focal):
    c, s, yaw = obj[:3]
    c = np.array(c, float); h = np.array(s, float) / 2
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    corners = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            for dz in (-1, 1):
                x, y, z = dx * h[0], dy * h[1], dz * h[2]
                corners.append(c + [x * cy + z * sy, y, -x * sy + z * cy])
    out = []
    for q in [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]:
        pts, depth = [], 0
        for i in q:
            v = corners[i] - eye; z = v @ f
            if z <= 0.05: break
            pts.append((RES / 2 + focal * (v @ r) / z, RES / 2 - focal * (v @ u) / z)); depth += z
        else:
            out.append((depth / 4, pts))
    return out


def render(objs, eye, target, blur, fov=50):
    """objs: (center, size, yaw, soft?). blur=0 -> everything hard. Black lines on white."""
    eye = np.array(eye, float); r, u, f = look_at(eye, target)
    focal = (RES / 2) / math.tan(math.radians(fov) / 2)
    faces = []
    for oid, o in enumerate(objs):
        soft = blur > 0 and len(o) > 3 and o[3]
        for d, pts in project_faces(o, eye, r, u, f, focal):
            faces.append((d, pts, oid, soft))
    faces.sort(key=lambda t: -t[0])
    lines = Image.new("L", (RES, RES), 255); dl = ImageDraw.Draw(lines)
    ids = Image.new("L", (RES, RES), 0); di = ImageDraw.Draw(ids)
    for _, pts, oid, soft in faces:          # far to near: nearer things hide farther lines
        dl.polygon(pts, fill=255, outline=255 if soft else 0, width=3)
        di.polygon(pts, fill=oid + 1)
    idarr = np.array(ids)
    for oid, o in enumerate(objs):
        if not (blur > 0 and len(o) > 3 and o[3]): continue
        mask = Image.fromarray(((idarr == oid + 1) * 255).astype(np.uint8))
        edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask.filter(ImageFilter.MinFilter(5)))
        edge = edge.filter(ImageFilter.GaussianBlur(blur))
        gain = 0.6 + blur * 0.25                                # lighter lines for light blur
        edge = edge.point(lambda v: min(255, int(v * gain)))
        lines = ImageChops.darker(lines, ImageChops.invert(edge))
    return lines.convert("RGB")


HARD, SOFT = False, True
car_tree = [
    ((0, .1, 0), (30, .2, 4), 0, HARD),
    ((-1, .75, 0), (4.4, 1.0, 1.8), 15, SOFT), ((-1.3, 1.55, 0), (2.4, .6, 1.6), 15, SOFT),
    ((3.5, 1.5, 3), (.4, 3, .4), 0, SOFT), ((3.5, 3.8, 3), (2.6, 2.2, 2.6), 0, SOFT),
]
waterfall = [
    ((-4, 5, 8), (5, 10, 4), 0, SOFT), ((4, 5, 8), (5, 10, 4), 0, SOFT),
    ((0, 4.5, 8.5), (2.2, 9, .3), 0, SOFT),
    ((0, .3, 2), (16, .6, 8), 0, SOFT),
    ((3, 10.6, 8), (2, 1.2, 2), 30, HARD), ((3, 11.6, 8), (2.6, .5, 2.6), 30, HARD),
]
SCENES = [
    ("car_tree", car_tree, (-4, 2.2, -9), (0.5, 1.2, 0),
     "a silver toyota camry parked on a road next to a green tree, sunny day, photo"),
    ("waterfall", waterfall, (0, 4, -10), (0, 5, 6),
     "a waterfall between two rocky cliffs with a small chinese pavilion on top, mist, lush green, fantasy painting"),
]
VARIANTS = [(0, "all hard"), (4, "soft, light blur"), (10, "soft, heavy blur")]


def main():
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"Loading SDXS on {dev} ...", flush=True)
    cnet = ControlNetModel.from_pretrained(SKETCH_REPO, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_REPO, controlnet=cnet, torch_dtype=dtype, safety_checker=None).to(dev)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    for name, objs, eye, target, prompt in SCENES:
        out = Image.new("RGB", (RES * 3, RES * 2), "white")
        for col, (blur, title) in enumerate(VARIANTS):
            cond = render(objs, eye, target, blur)
            out.paste(label(cond.copy(), f"sent: {title}"), (col * RES, 0))
            for seed in (7,):
                g = torch.Generator(dev).manual_seed(seed)
                img = pipe(prompt, image=cond, num_inference_steps=1, guidance_scale=0.0, generator=g).images[0]
            out.paste(label(img, f"painting: {title}"), (col * RES, RES))
        out.save(f"{OUT}/{name}_soft.png")
        print(f"  {name}_soft.png done", flush=True)
    print("\nDone. Tell Claude 'done'.")


if __name__ == "__main__":
    main()
