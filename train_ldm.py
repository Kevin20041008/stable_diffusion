import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from tqdm import tqdm

from transformers import CLIPTokenizer, CLIPTextModel

from ldm.models.autoencoder_kl import AutoEncoderKL
from ldm.models.unet_ldm import UNetModel
from ldm.models.diffusion import Diffusion



class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.clone().detach()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] -= (1 - self.decay) * (
                    self.shadow[name] - param.detach()
                )

    def apply_to(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.shadow[name].data


# ---------------------------------------------------------
#  Train function
# ---------------------------------------------------------
def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----------------------------------------------
    # 1. Dataset
    # ----------------------------------------------
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)

    # ----------------------------------------------
    # 2. Components:
    #    VAE (frozen), CLIP text encoder, UNet, diffusion
    # ----------------------------------------------
    print("Loading VAE...")
    vae = AutoEncoderKL().to(device)
    vae.eval()  # freeze VAE for stage-2 training

    print("Loading Text Encoder (CLIP)...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    text_encoder.eval()  # also frozen

    print("Initialize UNet...")
    unet = UNetModel(
        in_channels=4,
        base_channels=320,
        channel_mults=(1, 2, 4, 4),
        num_heads=8,
        context_dim=768,
        time_emb_dim=1280,
    ).to(device)

    diffusion = Diffusion(
        timesteps=1000,
        beta_schedule="cosine",
        device=device,
    )

    # ----------------------------------------------
    # Optimizer + EMA
    # ----------------------------------------------
    optimizer = optim.AdamW(unet.parameters(), lr=1e-4)
    ema = EMA(unet)

    mse = nn.MSELoss()

    # ----------------------------------------------
    # 3. Training loop
    # ----------------------------------------------
    for epoch in range(50):
        print(f"\n=== Epoch {epoch} ===")

        for batch, (imgs, labels) in enumerate(tqdm(dataloader)):
            imgs = imgs.to(device)

            # -----------------------------
            # Encode image into latent z
            # -----------------------------
            with torch.no_grad():
                z, _, _ = vae.encode(imgs)  # (B, 4, 32, 32) for CIFAR10 resized
                z = z * 1.0  # required scaling factor already applied inside VAE

            # -----------------------------
            # Text condition for each image
            # For demo: use class name as text prompt
            # -----------------------------
            texts = [dataset.classes[l] for l in labels]
            tokens = tokenizer(
                texts, truncation=True, padding="max_length", max_length=77, return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                text_emb = text_encoder(**tokens).last_hidden_state  # (B, 77, 768)

            # -----------------------------
            # Diffusion: sample random timestep
            # -----------------------------
            B = imgs.size(0)
            t = torch.randint(0, diffusion.timesteps, (B,), device=device).long()
            noise = torch.randn_like(z)

            # Forward diffusion q(x_t | x_0)
            z_t = diffusion.q_sample(z, t, noise)

            # -----------------------------
            # Predict noise εθ(z_t, t, text_emb)
            # -----------------------------
            noise_pred = unet(z_t, t, context=text_emb)

            loss = mse(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # EMA update
            ema.update(unet)

            if batch % 200 == 0:
                print(f"[Epoch {epoch}] Batch {batch} Loss: {loss.item():.4f}")

        # Save model every epoch
        torch.save(unet.state_dict(), f"unet_epoch_{epoch}.pt")
        torch.save(ema.shadow, f"unet_ema_epoch_{epoch}.pt")

    print("Training completed!")


if __name__ == "__main__":
    train()
