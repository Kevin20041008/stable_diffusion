import torch
import torch.nn as nn
import torch.nn.functional as F

from ldm.modules.resnet import ResBlock
from ldm.modules.attention import Attention, CrossAttention
from ldm.modules.timestep import timestep_embedding, TimestepMLP


# ----------------------------------------------------------
#  Spatial Transformer: combines Self-Attention + Cross-Attn
# ----------------------------------------------------------
class SpatialTransformer(nn.Module):
    """
    Applies attention in spatial domain.
    Input: (B, C, H, W)
    """
    def __init__(self, channels, num_heads, context_dim=None):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.proj_in = nn.Conv2d(channels, channels, 1)

        self.attn1 = Attention(channels, num_heads)      # self-attention
        self.cross_attn = None

        if context_dim is not None:
            self.cross_attn = CrossAttention(
                channels,
                context_dim=context_dim,
                num_heads=num_heads
            )

        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x, context=None):
        B, C, H, W = x.shape
        h = self.norm(x)
        h = self.proj_in(h)

        h_flat = h.reshape(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)

        # Self-attention
        h_attn = self.attn1(h_flat)

        # Cross-attention if text provided
        if self.cross_attn is not None and context is not None:
            h_attn = self.cross_attn(h_attn, context)

        h = h_attn.permute(0, 2, 1).reshape(B, C, H, W)
        h = self.proj_out(h)

        return x + h


# ----------------------------------------------------------
#  UNet Block (ResBlocks + Attention)
# ----------------------------------------------------------
class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, num_heads, context_dim=None):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, time_emb_dim)
        self.attn = SpatialTransformer(out_ch, num_heads, context_dim)

    def forward(self, x, t_emb, context):
        x = self.res(x, t_emb)
        x = self.attn(x, context)
        return x


# ----------------------------------------------------------
#  Full UNet Model (Stable Diffusion structure)
# ----------------------------------------------------------
class UNetModel(nn.Module):
    def __init__(
        self,
        in_channels=4,
        base_channels=320,
        channel_mults=(1, 2, 4, 4),
        num_heads=8,
        context_dim=768,  # CLIP text encoder dimension
        time_emb_dim=1280,
    ):
        super().__init__()

        # -----------------------------------------
        # Time embedding (standard SD structure)
        # -----------------------------------------
        self.time_mlp_dim = time_emb_dim
        self.time_embed = nn.Sequential(
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # -----------------------------------------
        # Input convolution
        # -----------------------------------------
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # -----------------------------------------
        # Downsampling path
        # -----------------------------------------
        self.down_blocks = nn.ModuleList()
        in_ch = base_channels

        for mult in channel_mults:
            out_ch = base_channels * mult
            self.down_blocks.append(
                nn.ModuleList([
                    UNetBlock(in_ch, out_ch, time_emb_dim, num_heads, context_dim),
                    UNetBlock(out_ch, out_ch, time_emb_dim, num_heads, context_dim),
                    nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)  # downsample
                ])
            )
            in_ch = out_ch

        # -----------------------------------------
        # Middle block
        # -----------------------------------------
        self.mid_block1 = UNetBlock(in_ch, in_ch, time_emb_dim, num_heads, context_dim)
        self.mid_attn = SpatialTransformer(in_ch, num_heads, context_dim)
        self.mid_block2 = UNetBlock(in_ch, in_ch, time_emb_dim, num_heads, context_dim)

        # -----------------------------------------
        # Upsampling path
        # -----------------------------------------
        self.up_blocks = nn.ModuleList()
        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            self.up_blocks.append(
                nn.ModuleList([
                    UNetBlock(in_ch + out_ch, out_ch, time_emb_dim, num_heads, context_dim),
                    UNetBlock(out_ch, out_ch, time_emb_dim, num_heads, context_dim),
                    nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)  # upsample
                ])
            )
            in_ch = out_ch

        # -----------------------------------------
        # Output convolution
        # -----------------------------------------
        self.norm_out = nn.GroupNorm(32, in_ch)
        self.conv_out = nn.Conv2d(in_ch, in_channels, 3, padding=1)

    # ------------------------------------------------------
    #  Forward function
    # ------------------------------------------------------
    def forward(self, x, timesteps, context=None):
        """
        x: latent (B, 4, 64, 64)
        timesteps: (B,)
        context: text embedding (B, 77, 768)
        """

        # timestep embedding
        t_emb = timestep_embedding(timesteps, self.time_mlp_dim)
        t_emb = self.time_embed(t_emb)  # (B, time_emb_dim)

        # downsample path
        h = self.conv_in(x)
        skip_connections = []

        for block1, block2, down in self.down_blocks:
            h = block1(h, t_emb, context)
            h = block2(h, t_emb, context)
            skip_connections.append(h)
            h = down(h)

        # middle
        h = self.mid_block1(h, t_emb, context)
        h = self.mid_attn(h, context)
        h = self.mid_block2(h, t_emb, context)

        # upsample path
        for block1, block2, up in self.up_blocks:
            skip = skip_connections.pop()
            h = torch.cat([h, skip], dim=1)
            h = block1(h, t_emb, context)
            h = block2(h, t_emb, context)
            h = up(h)

        # output
        h = self.norm_out(h)
        h = F.silu(h)
        return self.conv_out(h)
