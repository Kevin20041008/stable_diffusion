import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()

        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.shortcut = nn.Identity()

        if time_emb_dim is not None:
            self.time_proj = nn.Linear(time_emb_dim, out_ch)
        else:
            self.time_proj = None

        self.act = nn.SiLU()

    def forward(self, x, t_emb=None):
        h = self.act(self.norm1(x))
        h = self.conv1(h)

        if t_emb is not None:
            t_added = self.time_proj(self.act(t_emb))[:, :, None, None]
            h = h + t_added

        h = self.act(self.norm2(h))
        h = self.conv2(h)

        return h + self.shortcut(x)
