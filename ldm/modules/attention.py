import torch
import torch.nn as nn


class Attention(nn.Module):
    """
    Multi-head self-attention.
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        # x: (b, h*w, dim)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.unbind(dim=2)

        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)

        out = attn @ v  # (B, heads, N, dim/head)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class CrossAttention(nn.Module):
    """
    Cross Attention between latent features and text embeddings.
    Used in Stable Diffusion for text conditioning.
    """
    def __init__(self, dim, context_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(context_dim, dim)
        self.to_v = nn.Linear(context_dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context):
        """
        x: (b, n, dim) latent tokens
        context: (b, m, dim_ctx) text tokens
        """
        B, N, C = x.shape

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q = q.reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)
        k = k.reshape(B, context.size(1), self.num_heads, C // self.num_heads).transpose(1, 2)
        v = v.reshape(B, context.size(1), self.num_heads, C // self.num_heads).transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.transpose(1, 2).reshape(B, N, C)

        return self.proj(out)
