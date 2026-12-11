"""
Replicate test (2026-12-11): can a box/cone/sphere layout with names make
the current live-preview model (SDXS-512, untrained on the celestial style)
paint something close to a real frame from the training set?

For each sample frame from celestial_training_set_v3_scenery.zip it writes
replicate/<shot>.png:
  [original frame] [layout the app would send] [painting seed A] [painting seed B]
Run:  sdxs_replicate.bat   (on the Legend, ~1-2 min)
"""
import io, math, os, sys, zipfile
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdxs_looktest import BASE_REPO, SKETCH_REPO, RES, label
import sdxs_looktest3
from sdxs_looktest3 import obj, render

# A real pyramid (square base filling the shape's footprint), same as the app's
# Shape.PYRAMID: a 4-sided cone turned 45 degrees inside the unit cube.
_mesh = sdxs_looktest3.mesh
def _mesh_with_pyramid(shape, n=20):
    if shape != "pyramid":
        return _mesh(shape, n)
    import math, numpy as np
    b = [np.array([.5 * math.sqrt(2) * math.cos(math.pi / 4 + i * math.pi / 2), -.5,
                   .5 * math.sqrt(2) * math.sin(math.pi / 4 + i * math.pi / 2)]) for i in range(4)]
    tip = np.array([0, .5, 0])
    return [b] + [[b[i], b[(i + 1) % 4], tip] for i in range(4)]
sdxs_looktest3.mesh = _mesh_with_pyramid

B, C, S, K = "box", "cylinder", "sphere", "cone"
OUT = "replicate"
ZIP = "celestial_training_set_v3_scenery.zip"
STYLE = "celestial xianxia, ethereal chinese fantasy painting, cinematic light"

# Each shape is placed the way you'd block it in over the frame: its left/right
# and top/bottom on screen (pixels of the 512 frame) plus how far away it is.
# scr() turns that into a real 3D shape for a level camera at eye height E
# (fov 50 like the app). x is screen-right, more negative z is farther.
F = 256 / math.tan(math.radians(25))

def scr(shape, x0, x1, top, bot, dist, depth=None, soft=False, E=5.0, **kw):
    X0, X1 = (x0 - 256) * dist / F, (x1 - 256) * dist / F
    Yt, Yb = E + (256 - top) * dist / F, E + (256 - bot) * dist / F
    w, h = X1 - X0, Yt - Yb
    return obj(shape, ((X0 + X1) / 2, (Yt + Yb) / 2, 8 - dist), (w, h, depth or w), soft=soft, **kw)

def floor(x0, x1, y_far, y_near, E=5.0, ground=0.0, soft=False):
    """A flat ground slab seen from above-ish: from screen row y_far (far edge) to y_near."""
    d_far = (E - ground) * F / (y_far - 256)
    d_near = (E - ground) * F / max(y_near - 256, 1)
    xf0, xf1 = (x0 - 256) * d_far / F, (x1 - 256) * d_far / F
    return obj("box", ((xf0 + xf1) / 2, ground - .1, 8 - (d_far + d_near) / 2),
               (xf1 - xf0, .2, d_far - d_near), soft=soft)

def cam(E=5.0):
    return dict(eye=(0, E, 8), target=(0, E, -200))


SCENES = {
    # Snowy stone stairway up to a grand gate between towering cliffs.
    "shot_026": dict(**cam(), labels=[
            "grand chinese gate with dark curved roofs", "snowy stone stairway", "watchtower",
            "towering rocky cliffs in mist", "snowy pine trees"],
        objs=[floor(235, 335, 372, 512)] +                                          # stairway
             [floor(235 - 6 * i, 335 + 6 * i, 380 + 14 * i, 386 + 14 * i) for i in range(9)] +  # steps
             [scr("box", 160, 400, 300, 372, 40, 6),                                # gate body
              scr("pyramid", 150, 410, 262, 300, 40, 8),                            # lower roof
              scr("box", 180, 340, 245, 262, 40, 5),                                # upper storey
              scr("pyramid", 175, 345, 225, 245, 40, 6),                            # upper roof
              scr("box", 345, 385, 255, 380, 36, 2),                                # watchtower
              scr("pyramid", 338, 392, 228, 255, 36, 3)] +
             [scr("box", 20, 185, -20, 245, 80, 18, soft=True, roll=3),             # left cliff
              scr("box", 50, 170, -200, -20, 80, 14, soft=True, roll=-4),
              scr("box", 390, 530, -20, 270, 80, 18, soft=True, roll=-3),           # right cliff
              scr("box", 400, 520, -200, -20, 80, 14, soft=True, roll=5),
              scr("cone", -40, 210, 150, 560, 14, soft=True),                       # near snowy pine, left
              scr("sphere", 385, 540, 20, 235, 18, soft=True)]),                    # tree, upper right
    # Giant twin waterfalls between a tall pagoda tower and a dark palace, white plaza.
    "shot_061": dict(**cam(2.0), labels=[
            "giant twin waterfalls", "tall dark pagoda tower", "massive dark palace with archway",
            "sea of white mist", "white stone plaza with balustrade"],
        objs=[floor(-200, 712, 395, 512, E=2.0),                                    # plaza
              scr("box", -60, 600, 352, 395, 60, 1, E=2.0),                         # balustrade
              scr("box", -60, 82, -300, 362, 40, 12, E=2.0)] +                      # tower body
             [scr("box", -60, 128, y, y + 10, 38, 16, E=2.0) for y in (20, 120, 230)] +  # tower eaves
             [scr("box", 290, 600, -300, 365, 45, 30, E=2.0),                       # palace
              scr("box", 280, 600, 160, 172, 43, 34, E=2.0),                        # palace eaves
              scr("box", 186, 222, 60, 262, 200, 4, soft=True, E=2.0),              # waterfall 1
              scr("box", 228, 262, 90, 262, 200, 4, soft=True, E=2.0),              # waterfall 2
              scr("box", 150, 300, -60, 262, 230, 40, soft=True, E=2.0, roll=-4),   # cliff behind
              scr("sphere", 70, 420, 245, 370, 90, 60, soft=True, E=2.0)]),         # mist
    # Red temple on a white terrace beside waterfalls, snowy mountain behind.
    "shot_087": dict(**cam(2.0), labels=[
            "red chinese temple with golden curved roofs", "white stone terrace", "waterfall",
            "snowy rocky mountain", "icy water"],
        objs=[floor(-100, 612, 330, 512, E=2.0),                                    # icy water
              scr("box", -80, 330, 272, 332, 30, 14, E=2.0),                        # terrace
              scr("box", -60, 280, 150, 272, 32, 10, E=2.0),                        # temple body
              scr("pyramid", -80, 325, 196, 244, 31, 14, E=2.0),                    # lower roof
              scr("pyramid", -60, 275, 58, 150, 33, 12, E=2.0),                     # upper roof
              scr("box", 380, 495, 160, 305, 70, 3, soft=True, E=2.0),              # waterfall
              scr("box", 240, 530, 45, 300, 95, 30, soft=True, E=2.0, roll=-3),     # mountain / cliff
              scr("box", 280, 470, -40, 60, 100, 26, soft=True, E=2.0, roll=6)]),
    # A giant waterfall pouring into a sea of clouds; pagoda roofs and floating rocks.
    "shot_035": dict(**cam(), labels=[
            "giant waterfall pouring into clouds", "pagoda with dark tiered roofs",
            "floating rock island with hanging buildings", "sea of clouds"],
        objs=[scr("sphere", 160, 640, 300, 560, 60, 80, soft=True),                 # cloud sea
              scr("box", 232, 330, -30, 335, 70, 4, soft=True),                     # main waterfall
              scr("box", 335, 395, -20, 185, 110, 3, soft=True),                    # far waterfall
              scr("cone", 320, 425, -30, 135, 110, 30, soft=True, roll=180),        # floating rock, right
              scr("cone", 60, 265, -40, 165, 70, 40, soft=True, roll=180),          # floating island, top left
              scr("box", -40, 80, -60, 300, 30, 8, soft=True),                      # cliff, far left
              scr("box", -20, 190, 300, 560, 18, 10),                               # pagoda body
              scr("pyramid", -30, 215, 248, 300, 18, 12),                           # pagoda roofs
              scr("pyramid", -40, 240, 300, 345, 17, 14),
              scr("box", 150, 290, 405, 440, 16, 5)]),                              # balcony platform
}


def layout_image(name):
    s = SCENES[name]
    return render(s["objs"], s["eye"], s["target"])


def prompt_for(name):
    return ", ".join([STYLE] + SCENES[name]["labels"])


def load_original(name):
    with zipfile.ZipFile(ZIP) as z:
        return Image.open(io.BytesIO(z.read(f"{name}.jpg"))).convert("RGB").resize((RES, RES))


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
    for name in SCENES:
        cond = layout_image(name)
        strip = [label(load_original(name), f"{name} (the target)"), label(cond.copy(), "layout sent to the AI")]
        for seed in (7, 21):
            g = torch.Generator(dev).manual_seed(seed)
            img = pipe(prompt_for(name), image=cond, num_inference_steps=1, guidance_scale=0.0, generator=g).images[0]
            strip.append(label(img, f"SDXS one step (seed {seed})"))
        out = Image.new("RGB", (RES * 4, RES))
        for i, s in enumerate(strip): out.paste(s, (i * RES, 0))
        out.save(f"{OUT}/{name}.png")
        print(f"  {name}.png done   prompt: {prompt_for(name)}", flush=True)
    print(f"\nDone. Tell Claude 'done'.")


if __name__ == "__main__":
    main()
