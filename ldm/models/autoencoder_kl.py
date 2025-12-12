import torch
import torch.nn as nn
import torch.nn.functional as F

from ldm.modules.resnet import ResBlock
from ldm.modules.attention import Attention
from ldm.modules.timestep import TimestepMLP


# -------------------------------
#  Sampling from Gaussian
# -------------------------------
def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


# -------------------------------
#  Encoder
# -------------------------------
class Encoder(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=128, latent_channels=4):
        super().__init__()

        # Input conv
        self.conv_in = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)

        # Downsampling stages
        self.down1 = nn.Sequential(
            ResBlock(hidden_channels, hidden_channels),
            ResBlock(hidden_channels, hidden_channels),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 4, 2, 1),
            ResBlock(hidden_channels, hidden_channels * 2),
            ResBlock(hidden_channels * 2, hidden_channels * 2),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels * 2, 4, 2, 1),
            ResBlock(hidden_channels * 2, hidden_channels * 4),
            ResBlock(hidden_channels * 4, hidden_channels * 4),
        )

        # Middle block with attention (like SD)
        self.mid = nn.Sequential(
            ResBlock(hidden_channels * 4, hidden_channels * 4),
            Attention(hidden_channels * 4),
            ResBlock(hidden_channels * 4, hidden_channels * 4),
        )

        # Output projection → μ, logσ²
        self.conv_mu = nn.Conv2d(hidden_channels * 4, latent_channels, 3, padding=1)
        self.conv_logvar = nn.Conv2d(hidden_channels * 4, latent_channels, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        h = self.down1(h)
        h = self.down2(h)
        h = self.down3(h)

        h = self.mid(h)

        mu = self.conv_mu(h)
        logvar = self.conv_logvar(h)
        return mu, logvar


# -------------------------------
#  Decoder
# -------------------------------
class Decoder(nn.Module):
    def __init__(self, out_channels=3, hidden_channels=128, latent_channels=4):
        super().__init__()

        self.conv_in = nn.Conv2d(latent_channels, hidden_channels * 4, 3, padding=1)

        # Middle block
        self.mid = nn.Sequential(
            ResBlock(hidden_channels * 4, hidden_channels * 4),
            Attention(hidden_channels * 4),
            ResBlock(hidden_channels * 4, hidden_channels * 4),
        )

        # Upsampling
        self.up1 = nn.Sequential(
            ResBlock(hidden_channels * 4, hidden_channels * 4),
            nn.ConvTranspose2d(hidden_channels * 4, hidden_channels * 2, 4, 2, 1),
        )
        self.up2 = nn.Sequential(
            ResBlock(hidden_channels * 2, hidden_channels * 2),
            nn.ConvTranspose2d(hidden_channels * 2, hidden_channels, 4, 2, 1),
        )
        self.up3 = nn.Sequential(
            ResBlock(hidden_channels, hidden_channels),
            ResBlock(hidden_channels, hidden_channels),
        )

        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, out_channels, 3, padding=1),
        )

    def forward(self, z):
        h = self.conv_in(z)
        h = self.mid(h)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        return self.conv_out(h)


# -------------------------------
#  AutoEncoder KL (Main Wrapper)
# -------------------------------
class AutoEncoderKL(nn.Module):
    """
    Full SD-style VAE.
    Output latent = posterior scaled by factor (like SD: 0.18215)
    """
    def __init__(
        self,
        in_channels=3,
        hidden_channels=128,
        latent_channels=4,
        latent_scaling_factor=0.18215,
    ):
        super().__init__()

        self.encoder = Encoder(in_channels, hidden_channels, latent_channels)
        self.decoder = Decoder(in_channels, hidden_channels, latent_channels)

        self.latent_scaling_factor = latent_scaling_factor

    def encode(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        z = z * self.latent_scaling_factor
        return z, mu, logvar

    def decode(self, z):
        z = z / self.latent_scaling_factor
        img = self.decoder(z)
        return img

    def forward(self, x):
        z, mu, logvar = self.encode(x)
        img_rec = self.decode(z)
        return img_rec, z, mu, logvar

    @staticmethod
    def kl_loss(mu, logvar):
        """
        KL divergence between N(mu, sigma) and N(0,1)
        """
        return 0.5 * torch.mean(torch.exp(logvar) + mu**2 - 1 - logvar)


# -------------------------------
# Optional Perceptual Loss (LPIPS)
# -------------------------------
try:
    import lpips
    class PerceptualLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = lpips.LPIPS(net="vgg")

        def forward(self, x, y):
            return self.model(x, y)
except ImportError:
    class PerceptualLoss(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, y):
            return torch.tensor(0.0, device=x.device)
