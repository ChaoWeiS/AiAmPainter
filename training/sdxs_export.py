"""
Export the SDXS live-preview models for the Pad.

Makes TWO NPU models (Qualcomm AI Hub, precompiled_qnn_onnx, fp16, Snapdragon 8 Elite):
  text_encoder : tokens int32 [1,77]                       -> text_emb [1,77,768]
                 (runs only when the prompt changes)
  painter      : noise [1,4,64,64], text_emb [1,77,768],
                 control NHWC [1,512,512,3] (0..1, black lines on white),
                 control_scale [1]                         -> image NHWC [1,512,512,3] (0..1)
                 = ControlNet + UNet (one step, t=999) + tiny VAE fused into ONE graph,
                 so the app makes one NPU call per preview frame.

Step 1 checks on this PC that the fused painter gives the same picture as the
diffusers pipeline used in the look tests (writes sdxs_512/check_*.png).
Output folder: sdxs_512/  -> copy it to the Pad and import it in the app.
"""
import json, math, os, shutil, sys, time, zipfile
import numpy as np
import torch
from PIL import Image

BASE_REPO = "IDKiro/sdxs-512-dreamshaper"
SKETCH_REPO = "IDKiro/sdxs-512-dreamshaper-sketch"
DEVICE_NAME = "Samsung Galaxy S25 (Family)"
OPTIONS = "--target_runtime precompiled_qnn_onnx --quantize_full_type float16"
# The app ships the QNN runtime 2.51.0 (same as the Qualcomm painter bundles):
# a context compiled with a newer QAIRT would not load on the Pad.
QAIRT = "--qairt_version 2.51"
OUT = "sdxs_512"
T = 999


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, "export_log.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


class TextEncoder(torch.nn.Module):
    def __init__(self, te):
        super().__init__(); self.te = te
    def forward(self, tokens):
        return self.te(input_ids=tokens.long(), return_dict=False)[0]


class Painter(torch.nn.Module):
    def __init__(self, unet, cnet, vae, alpha_bar, pred_type, vae_scale):
        super().__init__()
        self.unet, self.cnet, self.vae = unet, cnet, vae
        self.sa, self.s1a = math.sqrt(alpha_bar), math.sqrt(1 - alpha_bar)
        self.pred_type, self.vae_scale = pred_type, vae_scale

    def forward(self, noise, text_emb, control, control_scale):
        t = torch.full((1,), float(T), dtype=noise.dtype)
        cond = control.permute(0, 3, 1, 2)
        down, mid = self.cnet(noise, t, text_emb, controlnet_cond=cond, return_dict=False)
        down = [d * control_scale for d in down]
        mid = mid * control_scale
        out = self.unet(noise, t, text_emb, down_block_additional_residuals=down,
                        mid_block_additional_residual=mid, return_dict=False)[0]
        if self.pred_type == "v_prediction":
            x0 = self.sa * noise - self.s1a * out
        else:  # epsilon
            x0 = (noise - self.s1a * out) / self.sa
        img = self.vae.decode(x0 / self.vae_scale, return_dict=False)[0]
        return ((img + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1)


def load():
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
    cnet = ControlNetModel.from_pretrained(SKETCH_REPO)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(BASE_REPO, controlnet=cnet, safety_checker=None)
    pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.set_progress_bar_config(disable=True)
    # The sketch ControlNet ships fp16 weights; trace and check everything in fp32
    # (the cloud compile converts to fp16 itself).
    pipe = pipe.to(torch.float32)
    for m in (pipe.unet, pipe.controlnet):
        m.set_default_attn_processor()
    return pipe


def check_against_pipeline(pipe, painter, text_enc):
    """Same noise + layout through diffusers and through the fused painter; compare."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sdxs_looktest3 import render, SCENES
    name, objs, eye, target, prompt = SCENES[2]           # the temple
    cond = render(objs, eye, target)
    g = torch.Generator().manual_seed(7)
    noise = torch.randn(1, 4, 64, 64, generator=g)
    with torch.no_grad():
        ref = pipe(prompt, image=cond, num_inference_steps=1, guidance_scale=0.0,
                   latents=noise.clone()).images[0]
        tokens = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True,
                                return_tensors="pt").input_ids.int()
        emb = text_enc(tokens)
        ctrl = torch.from_numpy(np.asarray(cond, dtype=np.float32) / 255.0)[None]
        mine = painter(noise, emb, ctrl, torch.ones(1))[0].numpy()
    mine_img = Image.fromarray((mine * 255).round().astype(np.uint8))
    ref.save(os.path.join(OUT, "check_diffusers.png"))
    mine_img.save(os.path.join(OUT, "check_painter.png"))
    diff = np.abs(np.asarray(ref, np.float32) - np.asarray(mine_img, np.float32)).mean()
    log(f"Check: fused painter vs diffusers, mean pixel difference = {diff:.2f} / 255")
    return diff


def fetch(target, dest):
    """Download a compiled precompiled_qnn_onnx model into folder dest."""
    tmp = dest + "_dl"
    shutil.rmtree(dest, ignore_errors=True); shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    p = str(target.download(os.path.join(tmp, os.path.basename(dest))))
    if os.path.isfile(p) and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z: z.extractall(dest)
    elif os.path.isdir(p):
        shutil.copytree(p, dest)
    else:
        os.makedirs(dest); shutil.copy(p, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    files = [os.path.relpath(os.path.join(r, f), dest) for r, _, fs in os.walk(dest) for f in fs]
    log(f"  downloaded {os.path.basename(dest)}: {', '.join(files)}")
    return files


def _jobs_file():
    return os.path.join(OUT, "jobs.json")

def _load_jobs():
    try:
        return json.load(open(_jobs_file()))
    except Exception:
        return {}

def _save_job(name, job_id):
    j = _load_jobs(); j[name] = job_id
    json.dump(j, open(_jobs_file(), "w"), indent=2)


def _profile(hub, device, name, target):
    pj = hub.submit_profile_job(model=target, device=device, name=f"aiampainter-sdxs-{name}-profile")
    st = pj.wait()
    if not st.success:
        log(f"[{name}] timing job failed ({st.message}) - {pj.url} (the model itself compiled; carrying on)")
        return 0.0
    prof = pj.download_profile()
    summ = prof.get("execution_summary", {})
    ms = summ.get("estimated_inference_time", 0) / 1000
    log(f"[{name}] {ms:.1f} ms per run on {DEVICE_NAME}")
    return ms


def compile_one(hub, device, name, module, inputs, specs):
    old = _load_jobs().get(name)
    if old:
        cj = hub.get_job(old)
        if cj.wait().success:
            log(f"[{name}] reusing the compile that already succeeded ({old})")
            return cj.get_target_model(), _profile(hub, device, name, cj.get_target_model())
    if name == "painter":
        # The fused graph failed AI Hub's TorchScript -> ONNX opset-21 upgrade
        # (job j56xoje05); AI Hub's own advice: upload a torch.export program.
        log(f"[{name}] exporting (torch.export) ...")
        with torch.no_grad():
            ep = torch.export.export(module, tuple(inputs), strict=False)
        traced = os.path.join(OUT, "painter.pt2")
        torch.export.save(ep, traced)
    else:
        log(f"[{name}] tracing ...")
        with torch.no_grad():
            traced = torch.jit.trace(module, tuple(inputs), strict=False, check_trace=False)
    log(f"[{name}] cloud compile (fp16, NPU) - can take 10-30 min ...")
    try:
        cj = hub.submit_compile_job(model=traced, device=device, name=f"aiampainter-sdxs-{name}",
                                    input_specs=specs, options=f"{OPTIONS} {QAIRT}")
    except hub.client.UserError as e:
        log(f"[{name}] WARNING: could not pin QAIRT 2.51 ({str(e)[:150]}) - compiling with the default;"
            " the app may need a runtime update. Tell Claude.")
        cj = hub.submit_compile_job(model=traced, device=device, name=f"aiampainter-sdxs-{name}",
                                    input_specs=specs, options=OPTIONS)
    st = cj.wait()
    if not st.success:
        log(f"[{name}] COMPILE FAILED: {st.message}")
        log(f"  details: {cj.url}")
        sys.exit(1)
    _save_job(name, cj.job_id)
    target = cj.get_target_model()
    return target, _profile(hub, device, name, target)


def main():
    import qai_hub as hub
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "export_log.txt"), "w").close()
    log(f"SDXS export - {time.strftime('%Y-%m-%d %H:%M')}")
    pipe = load()
    sched = pipe.scheduler
    alpha_bar = float(sched.alphas_cumprod[T])
    pred = sched.config.prediction_type
    vae_scale = float(getattr(pipe.vae.config, "scaling_factor", 1.0) or 1.0)
    log(f"prediction={pred}, alpha_bar[{T}]={alpha_bar:.6f}, vae={pipe.vae.__class__.__name__} scale={vae_scale}")

    text_enc = TextEncoder(pipe.text_encoder).eval()
    painter = Painter(pipe.unet, pipe.controlnet, pipe.vae, alpha_bar, pred, vae_scale).eval()

    diff = check_against_pipeline(pipe, painter, text_enc)
    if diff > 12:
        log("WARNING: the fused painter differs from diffusers - send export_log.txt and the check PNGs to Claude.")

    device = hub.Device(DEVICE_NAME)
    te_target, te_ms = compile_one(hub, device, "text_encoder", text_enc,
        [torch.zeros(1, 77, dtype=torch.int32)], {"tokens": ((1, 77), "int32")})
    p_target, p_ms = compile_one(hub, device, "painter", painter,
        [torch.randn(1, 4, 64, 64), torch.randn(1, 77, 768), torch.rand(1, 512, 512, 3), torch.ones(1)],
        {"noise": ((1, 4, 64, 64), "float32"), "text_emb": ((1, 77, 768), "float32"),
         "control": ((1, 512, 512, 3), "float32"), "control_scale": ((1,), "float32")})

    log("Downloading compiled models ...")
    fetch(te_target, os.path.join(OUT, "text_encoder"))
    fetch(p_target, os.path.join(OUT, "painter"))
    pipe.tokenizer.save_pretrained(os.path.join(OUT, "tokenizer_tmp"))
    tmp = os.path.join(OUT, "tokenizer_tmp")
    if os.path.exists(os.path.join(tmp, "vocab.json")):
        for f in ("vocab.json", "merges.txt"):
            shutil.copy(os.path.join(tmp, f), os.path.join(OUT, f))
    else:  # fast tokenizer saves only tokenizer.json: pull vocab + merges out of it
        m = json.load(open(os.path.join(tmp, "tokenizer.json"), encoding="utf-8"))["model"]
        json.dump(m["vocab"], open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
        with open(os.path.join(OUT, "merges.txt"), "w", encoding="utf-8") as fh:
            fh.write("#version: 0.2\n")
            for x in m["merges"]:
                fh.write((x if isinstance(x, str) else " ".join(x)) + "\n")
    shutil.rmtree(os.path.join(OUT, "tokenizer_tmp"), ignore_errors=True)
    json.dump({
        "format": "aiampainter-sdxs-1",
        "resolution": 512,
        "text_encoder": {"inputs": ["tokens"], "ms": te_ms},
        "painter": {"inputs": ["noise", "text_emb", "control", "control_scale"],
                    "control": "NHWC 0..1, black lines on white", "output": "NHWC 0..1", "ms": p_ms},
    }, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs) / 1e6
    log(f"\nDONE. Folder '{OUT}' ({size:.0f} MB). Painter {p_ms:.0f} ms/frame ~ {1000 / p_ms:.1f} fps.")
    log("Next: copy the sdxs_512 folder to the Pad's Downloads, then import it in the app.")


if __name__ == "__main__":
    main()
