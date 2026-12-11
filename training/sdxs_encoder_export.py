"""
Export the colour ENCODER for the Pad: your colour painting -> the AI's starting point (img2img).

  encoder : image NHWC [1,512,512,3] (0..1, RGB)  ->  latent [1,4,64,64]

It is the tiny VAE's encoder from SDXS-512 (TAESD). Its latents are already in
SD 1.5's scaled latent space, so the same encoder feeds the 12-step "Detailed"
painter (Qualcomm SD 1.5) and the SDXS live preview.

Step 1 checks on this PC: a test picture -> encoder -> SDXS tiny decoder must give
the picture back (writes sdxs_512/check_encoder.png).
Output: sdxs_512/encoder/  -> copy into the Pad's sdxs_512 folder.
"""
import os, sys, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

import sdxs_export as X


class Encoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, image):                       # NHWC 0..1
        x = image.permute(0, 3, 1, 2) * 2 - 1       # NCHW -1..1, what AutoencoderTiny expects
        return self.vae.encode(x, return_dict=False)[0]


def test_picture():
    """Colour blocks like a painting on the Pad: sky, hill, water, a house."""
    im = Image.new("RGB", (512, 512), (128, 128, 128))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 512, 200], fill=(140, 190, 235))
    d.polygon([(0, 330), (200, 180), (420, 300), (512, 260), (512, 512), (0, 512)], fill=(80, 150, 70))
    d.rectangle([300, 200, 360, 512], fill=(110, 170, 230))
    d.rectangle([110, 300, 250, 420], fill=(120, 80, 50))
    d.polygon([(90, 300), (180, 230), (270, 300)], fill=(50, 50, 55))
    return im.filter(ImageFilter.GaussianBlur(3))


def main():
    import qai_hub as hub
    from diffusers import AutoencoderTiny
    os.makedirs(X.OUT, exist_ok=True)
    X.log(f"\nEncoder export - {time.strftime('%Y-%m-%d %H:%M')}")
    vae = AutoencoderTiny.from_pretrained(X.BASE_REPO, subfolder="vae").to(torch.float32).eval()
    enc = Encoder(vae).eval()

    pic = test_picture()
    x = torch.from_numpy(np.asarray(pic, np.float32) / 255.0)[None]
    with torch.no_grad():
        lat = enc(x)
        back = vae.decode(lat, return_dict=False)[0]
    back = ((back + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    back_img = Image.fromarray((back * 255).round().astype(np.uint8))
    strip = Image.new("RGB", (1024, 512)); strip.paste(pic, (0, 0)); strip.paste(back_img, (512, 0))
    strip.save(os.path.join(X.OUT, "check_encoder.png"))
    diff = np.abs(np.asarray(pic, np.float32) - np.asarray(back_img, np.float32)).mean()
    X.log(f"Check: picture -> encoder -> decoder, mean pixel difference = {diff:.2f} / 255 "
          f"(latent mean {lat.mean():.3f}, std {lat.std():.3f}, shape {tuple(lat.shape)})")
    if diff > 15:
        X.log("WARNING: the round trip is off - send export_log.txt and check_encoder.png to Claude.")

    device = hub.Device(X.DEVICE_NAME)
    target, ms = X.compile_one(hub, device, "encoder", enc,
        [torch.rand(1, 512, 512, 3)], {"image": ((1, 512, 512, 3), "float32")})
    X.log("Downloading the compiled encoder ...")
    X.fetch(target, os.path.join(X.OUT, "encoder"))
    X.log(f"\nDONE. Encoder {ms:.0f} ms per picture. Copy the folder sdxs_512\\encoder into the Pad's "
          "sdxs_512 folder (next to painter and text_encoder).")


if __name__ == "__main__":
    main()
