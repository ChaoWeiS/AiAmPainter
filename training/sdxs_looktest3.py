"""
SDXS look test 3: real primitive shapes (box, cylinder, sphere, cone) + hard/soft.
  hard box     -> crisp outlines incl. inner edges
  hard curved  -> crisp silhouette only (no facet lines)
  soft (any)   -> lightly blurred silhouette
Output: looktest/<scene>_shapes.png = [what the app sends] [painting seed A] [painting seed B]
"""
import math, os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageChops
from sdxs_looktest import look_at, RES, BASE_REPO, SKETCH_REPO, OUT, label

SOFT_BLUR = 4


def rot(yaw=0, pitch=0, roll=0):
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def mesh(shape, n=20):
    """unit shapes spanning -0.5..0.5 on each axis; returns list of polygons (lists of xyz)"""
    if shape == "box":
        c = [np.array([x, y, z]) * .5 for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        return [[c[i] for i in q] for q in
                [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]]
    ring = lambda y, rad: [np.array([rad * math.cos(2 * math.pi * i / n), y, rad * math.sin(2 * math.pi * i / n)]) for i in range(n)]
    if shape == "cylinder":
        b, t = ring(-.5, .5), ring(.5, .5)
        return [b, t] + [[b[i], b[(i + 1) % n], t[(i + 1) % n], t[i]] for i in range(n)]
    if shape == "cone":
        b, tip = ring(-.5, .5), np.array([0, .5, 0])
        return [b] + [[b[i], b[(i + 1) % n], tip] for i in range(n)]
    if shape == "sphere":
        polys, rows = [], 10
        for j in range(rows):
            a0, a1 = math.pi * j / rows - math.pi / 2, math.pi * (j + 1) / rows - math.pi / 2
            r0, r1 = ring(.5 * math.sin(a0), .5 * math.cos(a0)), ring(.5 * math.sin(a1), .5 * math.cos(a1))
            polys += [[r0[i], r0[(i + 1) % n], r1[(i + 1) % n], r1[i]] for i in range(n)]
        return polys
    raise ValueError(shape)


def obj(shape, center, size, soft=False, yaw=0, pitch=0, roll=0, sides=20):
    return dict(shape=shape, c=np.array(center, float), s=np.array(size, float),
                R=rot(yaw, pitch, roll), soft=soft, sides=sides)


def render(objs, eye, target, fov=50):
    eye = np.array(eye, float); r, u, f = look_at(eye, target)
    focal = (RES / 2) / math.tan(math.radians(fov) / 2)
    faces = []
    for oid, o in enumerate(objs):
        for poly in mesh(o["shape"], o["sides"]):
            pts, depth = [], 0
            for p in poly:
                w = o["c"] + o["R"] @ (p * o["s"]); v = w - eye; z = v @ f
                if z <= .05: break
                pts.append((RES / 2 + focal * (v @ r) / z, RES / 2 - focal * (v @ u) / z)); depth += z
            else:
                faces.append((depth / len(poly), pts, oid))
    faces.sort(key=lambda t: -t[0])
    lines = Image.new("L", (RES, RES), 255); dl = ImageDraw.Draw(lines)
    ids = Image.new("L", (RES, RES), 0); di = ImageDraw.Draw(ids)
    for _, pts, oid in faces:
        o = objs[oid]
        inner = o["shape"] == "box" and not o["soft"]
        dl.polygon(pts, fill=255, outline=0 if inner else 255, width=3 if inner else 1)
        di.polygon(pts, fill=oid + 1)
    idarr = np.array(ids)
    for oid, o in enumerate(objs):
        if o["shape"] == "box" and not o["soft"]: continue
        mask = Image.fromarray(((idarr == oid + 1) * 255).astype(np.uint8))
        edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(3)), mask.filter(ImageFilter.MinFilter(3)))
        if o["soft"]:
            edge = edge.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(SOFT_BLUR))
            edge = edge.point(lambda v: min(255, int(v * 1.6)))
        lines = ImageChops.darker(lines, ImageChops.invert(edge))
    return lines.convert("RGB")


B, C, S, K = "box", "cylinder", "sphere", "cone"
car_tree = [
    obj(B, (0, .1, 0), (30, .2, 4)),                                        # road (hard)
    obj(B, (-1, .75, 0), (4.4, 1.0, 1.8), soft=True, yaw=15),               # car body
    obj(B, (-1.3, 1.55, 0), (2.4, .6, 1.6), soft=True, yaw=15),             # car cabin
    obj(C, (3.5, 1.5, 3), (.4, 3, .4), soft=True),                          # trunk
    obj(S, (3.5, 4.0, 3), (3.2, 2.6, 3.2), soft=True),                      # round canopy
    obj(C, (0.5, .9, 8), (.3, 1.8, .3), soft=True),                           # pine trunk
    obj(K, (0.5, 3.6, 8), (2.2, 4.5, 2.2), soft=True),                        # pine cone
]
def cliff(x, z, h, flip):
    return [obj(B, (x, h * .3, z), (5, h * .6, 4), soft=True, yaw=10 * flip, roll=4 * flip),
            obj(B, (x + .6 * flip, h * .72, z + .3), (3.8, h * .35, 3.4), soft=True, yaw=-14 * flip, roll=-7 * flip),
            obj(B, (x + .2 * flip, h * .93, z), (2.4, h * .16, 2.6), soft=True, yaw=25 * flip, roll=9 * flip)]
waterfall = (cliff(-4.2, 8, 10, 1) + cliff(4.2, 8, 10, -1) + [
    obj(B, (0, 4.5, 8.8), (2.2, 9, .3), soft=True),                         # water sheet
    obj(C, (0, .2, 2), (14, .4, 8), soft=True, sides=28),                   # round pool
    obj(K, (-7, 9, 30), (14, 18, 10), soft=True),                           # far mountains
    obj(K, (8, 7, 34), (12, 14, 10), soft=True),
    obj(B, (3.4, 10.4, 8), (1.6, 1.0, 1.6), yaw=30),                        # pavilion (hard)
    obj(K, (3.4, 11.3, 8), (2.6, .9, 2.6), yaw=45, sides=4),                # pyramid roof (hard)
])
temple = ([obj(B, (0, .4, 0), (8, .8, 6))] +
          [obj(C, (x, 2.6, -2), (.5, 3.6, .5)) for x in (-3, -1, 1, 3)] +
          [obj(C, (x, 2.6, 2), (.5, 3.6, .5)) for x in (-3, 3)] +
          [obj(B, (0, 4.6, 0), (8.6, .4, 6.6)),
           obj(K, (0, 5.6, 0), (10, 1.8, 7.6), yaw=45, sides=4)] +            # hip roof as pyramid
          [obj(B, (0, .2 * (i + .5), -3 - .55 * (4 - i) / 2), (3.2, .2, .55 * (4 - i))) for i in range(4)] +
          [obj(S, (-5, 2, 4.5), (3, 3.4, 3), soft=True), obj(S, (5.3, 2.4, 5.5), (3.6, 4, 3.6), soft=True)])  # bushes/trees

SCENES = [
    ("car_tree", car_tree, (-4, 2.2, -9), (0.8, 1.8, 0),
     "a silver toyota camry parked on a road next to a round green tree and a pine tree, sunny day, photo"),
    ("waterfall", waterfall, (0, 4, -10), (0, 5.5, 6),
     "a waterfall falling between two rocky cliffs into a pool, small chinese pavilion on the cliff top, mountains, mist, lush green, fantasy painting"),
    ("temple", temple, (2.5, 3, -14), (0, 2.8, 0),
     "celestial xianxia palace, white jade round pillars, curved roof, trees, floating clouds, ethereal light, chinese fantasy painting"),
]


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
        cond = render(objs, eye, target)
        strip = [label(cond.copy(), "sent to the AI")]
        for seed in (7, 21):
            g = torch.Generator(dev).manual_seed(seed)
            img = pipe(prompt, image=cond, num_inference_steps=1, guidance_scale=0.0, generator=g).images[0]
            strip.append(label(img, f"painting (seed {seed})"))
        out = Image.new("RGB", (RES * 3, RES))
        for i, s in enumerate(strip): out.paste(s, (i * RES, 0))
        out.save(f"{OUT}/{name}_shapes.png")
        print(f"  {name}_shapes.png done", flush=True)
    print("\nDone. Tell Claude 'done'.")


if __name__ == "__main__":
    main()
