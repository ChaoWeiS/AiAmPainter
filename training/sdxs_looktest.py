"""
SDXS look test: what does the one-step live preview actually look like?

Builds a few simple 3D box layouts (like the app's Scene Box editor), renders them
from a camera into outline images, and paints each one with SDXS in ONE step.
Runs on this PC (GPU if available). Output: looktest/<scene>.png, each a strip of
  [box layout] [painting, white lines on black] [painting, black lines on white]
(the two line styles tell us which outline polarity the ControlNet likes).
"""
import math, os, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

BASE_REPO = "IDKiro/sdxs-512-dreamshaper"
SKETCH_REPO = "IDKiro/sdxs-512-dreamshaper-sketch"
RES = 512
OUT = "looktest"


# ---------- tiny 3D box renderer (hidden faces removed) ----------
def look_at(eye, target):
    f = np.array(target, float) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f

def render_boxes(boxes, eye, target, fov=50, invert=False):
    """boxes: list of (center xyz, size xyz, yaw degrees)"""
    eye = np.array(eye, float); r, u, f = look_at(eye, target)
    focal = (RES / 2) / math.tan(math.radians(fov) / 2)
    faces = []
    for c, s, yaw in boxes:
        c = np.array(c, float); h = np.array(s, float) / 2
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        corners = []
        for dx in (-1, 1):
            for dy in (-1, 1):
                for dz in (-1, 1):
                    x, y, z = dx * h[0], dy * h[1], dz * h[2]
                    corners.append(c + [x * cy + z * sy, y, -x * sy + z * cy])
        idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        for q in idx:
            pts, depth, ok = [], 0, True
            for i in q:
                v = corners[i] - eye
                z = v @ f
                if z <= 0.05: ok = False; break
                pts.append((RES / 2 + focal * (v @ r) / z, RES / 2 - focal * (v @ u) / z))
                depth += z
            if ok: faces.append((depth / 4, pts))
    bg, line = (255, 0) if invert else (0, 255)
    img = Image.new("L", (RES, RES), bg); d = ImageDraw.Draw(img)
    for _, pts in sorted(faces, key=lambda t: -t[0]):     # far to near
        d.polygon(pts, fill=bg, outline=line, width=3)
    return img.convert("RGB")


# ---------- scenes ----------
def stairs(x, z_front_of_platform, steps, w, rise, run):
    """steps climbing towards the platform; bottom step is deepest"""
    return [((x, rise * (i + .5), z_front_of_platform - run * (steps - i) / 2),
             (w, rise, run * (steps - i)), 0) for i in range(steps)]

temple = (
    [((0, .4, 0), (8, .8, 6), 0)] +                                         # platform
    [((x, 2.6, z), (.45, 3.6, .45), 0) for x in (-3, -1, 1, 3) for z in (-2,)] +  # front pillars
    [((x, 2.6, 2), (.45, 3.6, .45), 0) for x in (-3, 3)] +
    [((0, 4.7, 0), (9, .6, 7), 0), ((0, 5.4, 0), (6, .8, 4.5), 0)] +       # two-tier roof
    stairs(0, -3, 4, 3.2, .2, .55)
)
car_tree = [
    ((0, .1, 0), (30, .2, 4), 0),                     # road
    ((-1, .75, 0), (4.4, 1.0, 1.8), 15), ((-1.3, 1.55, 0), (2.4, .6, 1.6), 15),  # car body + cabin
    ((3.5, 1.5, 3), (.4, 3, .4), 0), ((3.5, 3.8, 3), (2.6, 2.2, 2.6), 0),       # tree trunk + canopy
]
waterfall = [
    ((-4, 5, 8), (5, 10, 4), 0), ((4, 5, 8), (5, 10, 4), 0),     # two cliffs
    ((0, 4.5, 8.5), (2.2, 9, .3), 0),                           # water sheet
    ((0, .3, 2), (16, .6, 8), 0),                               # pool rim
    ((3, 10.6, 8), (2, 1.2, 2), 30), ((3, 11.6, 8), (2.6, .5, 2.6), 30),  # little pavilion on top
]
SCENES = [
    ("temple", temple, (2.5, 3, -14), (0, 2.5, 0),
     "ancient chinese temple with white pillars and stone stairs, misty mountains, clouds, golden hour, beautiful painting"),
    ("temple_celestial", temple, (2.5, 3, -14), (0, 2.5, 0),
     "celestial xianxia palace, white jade pillars, floating clouds, waterfalls, hanfu, ethereal light, chinese fantasy painting"),
    ("car_tree", car_tree, (-4, 2.2, -9), (0.5, 1.2, 0),
     "a silver toyota camry parked on a road next to a green tree, sunny day, photo"),
    ("waterfall", waterfall, (0, 4, -10), (0, 5, 6),
     "a waterfall between two cliffs with a small chinese pavilion on top, mist, lush green, fantasy painting"),
]


def label(img, text):
    d = ImageDraw.Draw(img); d.rectangle([0, 0, RES, 22], fill=(0, 0, 0))
    d.text((6, 4), text, fill=(255, 255, 255)); return img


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
    # one step from pure noise: make sure the single timestep is t=999
    pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config, timestep_spacing="trailing")

    for name, boxes, eye, target, prompt in SCENES:
        strip = [label(render_boxes(boxes, eye, target), "box layout (what the app sends)")]
        for inv in (False, True):
            cond = render_boxes(boxes, eye, target, invert=inv)
            g = torch.Generator(dev).manual_seed(7)
            t0 = time.time()
            img = pipe(prompt, image=cond, num_inference_steps=1, guidance_scale=0.0,
                       generator=g).images[0]
            ms = (time.time() - t0) * 1000
            strip.append(label(img, f"{'black lines on white' if inv else 'white lines on black'}  ({ms:.0f} ms on PC)"))
        out = Image.new("RGB", (RES * 3, RES))
        for i, s in enumerate(strip): out.paste(s, (i * RES, 0))
        out.save(f"{OUT}/{name}.png")
        print(f"  {name}.png done", flush=True)
    print(f"\nDone. Send the PNGs in the '{OUT}' folder to Claude.")


if __name__ == "__main__":
    main()
