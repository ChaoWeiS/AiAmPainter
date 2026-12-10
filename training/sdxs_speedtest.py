"""
SDXS speed test for AiAmPainter's live preview.

Downloads the one-step SDXS-512 model (by Xiaomi), has Qualcomm AI Hub compile it
for a Snapdragon 8 Elite NPU (same chip family as the Xiaomi Pad 8 Pro) in fp16,
then times it on a real cloud device. Nothing heavy runs on this PC: tracing only.

Parts timed per preview frame (one step, so each runs once):
  UNet        - the painter
  ControlNet  - follows the box/sketch layout
  Tiny VAE    - turns the result into pixels
(The text encoder only runs when the prompt changes, so it is not per-frame.)

Usage:  python sdxs_speedtest.py            (tests 512 and 384)
        python sdxs_speedtest.py --res 384
"""
import argparse, sys, time, traceback
import torch

DEVICE_NAME = "Samsung Galaxy S25 (Family)"   # Snapdragon 8 Elite, same family as the Pad 8 Pro
BASE_REPO = "IDKiro/sdxs-512-dreamshaper"
SKETCH_REPO = "IDKiro/sdxs-512-dreamshaper-sketch"
OPTIONS = "--target_runtime precompiled_qnn_onnx --quantize_full_type float16"
FALLBACK_OPTIONS = "--target_runtime precompiled_qnn_onnx"


def log(msg):
    print(msg, flush=True)
    with open("sdxs_results.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


class UNetWrap(torch.nn.Module):
    def __init__(self, unet):
        super().__init__(); self.unet = unet
    def forward(self, sample, timestep, encoder_hidden_states):
        return self.unet(sample, timestep, encoder_hidden_states, return_dict=False)[0]


class CNetWrap(torch.nn.Module):
    def __init__(self, cn):
        super().__init__(); self.cn = cn
    def forward(self, sample, timestep, encoder_hidden_states, controlnet_cond):
        down, mid = self.cn(sample, timestep, encoder_hidden_states,
                            controlnet_cond=controlnet_cond, return_dict=False)
        return tuple(down) + (mid,)


class VaeWrap(torch.nn.Module):
    def __init__(self, vae):
        super().__init__(); self.vae = vae
    def forward(self, latents):
        return self.vae.decode(latents, return_dict=False)[0]


def load_models():
    from diffusers import UNet2DConditionModel, ControlNetModel, AutoencoderTiny, AutoencoderKL
    log(f"Downloading {BASE_REPO} ...")
    unet = UNet2DConditionModel.from_pretrained(BASE_REPO, subfolder="unet").eval()
    try:
        vae = AutoencoderTiny.from_pretrained(BASE_REPO, subfolder="vae").eval()
    except Exception:
        vae = AutoencoderKL.from_pretrained(BASE_REPO, subfolder="vae").eval()
    cnet = None
    try:
        log(f"Downloading ControlNet from {SKETCH_REPO} ...")
        cnet = ControlNetModel.from_pretrained(SKETCH_REPO).eval()   # ControlNet sits at the repo root
    except Exception as e:
        log(f"  (ControlNet not found, skipping it: {e.__class__.__name__})")
    for m in (unet, cnet):
        if m is not None and hasattr(m, "set_default_attn_processor"):
            m.set_default_attn_processor()   # plainer attention = friendlier to the NPU compiler
    return unet, cnet, vae


def compile_and_profile(hub, device, name, module, inputs):
    """inputs: dict name -> example tensor"""
    log(f"  [{name}] tracing ...")
    with torch.no_grad():
        traced = torch.jit.trace(module, tuple(inputs.values()), strict=False, check_trace=False)
    specs = {k: (tuple(v.shape), "float32") for k, v in inputs.items()}
    log(f"  [{name}] cloud compile (fp16, NPU) ... this can take 5-20 min")
    try:
        cj = hub.submit_compile_job(model=traced, device=device, name=f"sdxs-{name}",
                                    input_specs=specs, options=OPTIONS)
    except hub.client.UserError as e:
        log(f"  [{name}] option rejected ({str(e)[:120]}) - retrying with defaults")
        cj = hub.submit_compile_job(model=traced, device=device, name=f"sdxs-{name}",
                                    input_specs=specs, options=FALLBACK_OPTIONS)
    target = cj.get_target_model()
    if target is None:
        log(f"  [{name}] COMPILE FAILED - see {cj.url}")
        return None
    log(f"  [{name}] timing on a real {DEVICE_NAME} ...")
    pj = hub.submit_profile_job(model=target, device=device, name=f"sdxs-{name}-profile")
    prof = pj.download_profile()
    us = prof["execution_summary"]["estimated_inference_time"]
    mem = prof["execution_summary"].get("estimated_inference_peak_memory", 0) / 1e6
    log(f"  [{name}] {us/1000:.1f} ms per run  (peak memory ~{mem:.0f} MB)")
    return us / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="*", default=[512, 384])
    args = ap.parse_args()

    try:
        import qai_hub as hub
    except ImportError:
        log("qai-hub is not installed. Run sdxs_speedtest.bat instead."); sys.exit(1)

    open("sdxs_results.txt", "w").close()
    log(f"SDXS speed test - {time.strftime('%Y-%m-%d %H:%M')}")
    device = hub.Device(DEVICE_NAME)
    unet, cnet, vae = load_models()
    text_dim = unet.config.cross_attention_dim
    summary = []

    for res in args.res:
        lat = res // 8
        log(f"\n=== {res}x{res} ===")
        sample = torch.randn(1, 4, lat, lat)
        t = torch.tensor([999.0])
        txt = torch.randn(1, 77, text_dim)
        parts = {}
        try:
            parts["unet"] = compile_and_profile(hub, device, f"unet-{res}", UNetWrap(unet),
                dict(sample=sample, timestep=t, encoder_hidden_states=txt))
            if cnet is not None:
                parts["controlnet"] = compile_and_profile(hub, device, f"controlnet-{res}", CNetWrap(cnet),
                    dict(sample=sample, timestep=t, encoder_hidden_states=txt,
                         controlnet_cond=torch.rand(1, 3, res, res)))
            parts["vae"] = compile_and_profile(hub, device, f"vae-{res}", VaeWrap(vae),
                dict(latents=sample))
        except Exception:
            log(traceback.format_exc())
        ok = {k: v for k, v in parts.items() if v}
        if ok:
            total = sum(ok.values())
            summary.append((res, ok, total))

    log("\n================ RESULT ================")
    for res, ok, total in summary:
        detail = ", ".join(f"{k} {v:.0f} ms" for k, v in ok.items())
        log(f"{res}px: {detail}  ->  {total:.0f} ms/frame  ~ {1000/total:.1f} fps")
    log("(fp16 numbers; int8 quantization later would roughly halve them.)")
    log("Send this window or sdxs_results.txt to Claude.")


if __name__ == "__main__":
    main()
