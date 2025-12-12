import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from PIL import Image
from transformers import CLIPTokenizer, CLIPTextModel

from ldm.models.autoencoder_kl import AutoEncoderKL
from ldm.models.unet_ldm import UNetModel
from ldm.models.diffusion import Diffusion

import os


@torch.no_grad()
def decode_latent(vae, z):
    """
    latent → image using VAE decoder
    """
    img = vae.decode(z)
    img = (img.clamp(-1, 1) + 1) / 2
    return img


@torch.no_grad()
def generate(
    prompt="a cute cat",
    checkpoint="unet_ema_epoch_0.pt",
    steps=50,
    guidance_scale=7.5,
    out_path="sample.png",
    device="cuda",
):
    # ----------------------------
    # Load models
    # ----------------------------
    print("Loading VAE...")
    vae = AutoEncoderKL().to(device).eval()

    print("Loading UNet...")
    unet = UNetModel(
        in_channels=4,
        base_channels=320,
        channel_mults=(1, 2, 4, 4),
        num_heads=8,
        context_dim=768,
        time_emb_dim=1280,
    ).to(device)

    # load EMA weights (recommended)
    state = torch.load(checkpoint, map_location=device)
    unet.load_state_dict(state)
    unet.eval()

    print("Loading CLIP Text Encoder...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    text_encoder.eval()

    # ----------------------------
    # Encode text prompt
    # ----------------------------
    print(f"Prompt: {prompt}")

    tokens = tokenizer(
        [prompt],
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(device)

    text_emb = text_encoder(**tokens).last_hidden_state  # (1, 77, 768)

    # ----------------------------
    # Classifier-free Guidance:
    #   generate unconditional embedding
    # ----------------------------
    tokens_un = tokenizer(
        [""],
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(device)

    uncond_emb = text_encoder(**tokens_un).last_hidden_state

    # Stack: shape (2, 77, 768)
    context = torch.cat([uncond_emb, text_emb], dim=0)

    # ----------------------------
    # DDIM Sampling loop
    # ----------------------------
    diffusion = Diffusion(timesteps=1000, beta_schedule="cosine", device=device)

    z = torch.randn((1, 4, 64, 64), device=device)

    print("Sampling (DDIM)...")
    step_indices = torch.linspace(0, 999, steps, dtype=torch.long)

    for i, t_index in enumerate(reversed(step_indices)):
        t = torch.tensor([t_index], device=device, dtype=torch.long)

        # predict noise for uncond + cond
        z_in = z.repeat(2, 1, 1, 1)  # (2,4,64,64)
        eps = unet(z_in, t.repeat(2), context)

        eps_uncond, eps_cond = eps[0:1], eps[1:2]
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        # compute x0
        x0 = diffusion.predict_x0(z, eps, t)

        # move to next timestep
        if i == steps - 1:
            z = x0
            break

        t_next = torch.tensor([step_indices[-(i + 2)]], device=device)
        at_next = diffusion.alphas_cumprod[t_next].reshape(1, 1, 1, 1)

        # DDIM update
        z = torch.sqrt(at_next) * x0 + torch.sqrt(1 - at_next) * eps

    # ----------------------------
    # Decode latent → Image
    # ----------------------------
    print("Decoding latent...")
    img = decode_latent(vae, z)[0]

    save_image(img, out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    generate(
        prompt="a beautiful landscape with mountains and lake",
        checkpoint="unet_ema_epoch_0.pt",
        steps=50,
        guidance_scale=7.5,
        out_path="sample.png",
    )
