"""Conditional diffusion for one-shot symbolic style transfer.

Design (fixes the two failure modes of the VAE baseline):

1. CONTENT is injected ONLY as a chroma map of X (12 pitch-classes x time,
   broadcast over the pitch axis). The generator therefore cannot copy X's
   octaves / voicing / instrumentation / rhythm -- all of that must come from
   the style pathway. This is exactly what the CP metric rewards (chroma
   cosine) and structurally prevents the "octave-tiling" leakage we observed.

2. The model is trained SELF-SUPERVISED to reconstruct X, conditioned on
   (chroma(X), Z') where Z' is a different style example representing the same
   style as X (style_src). This allows learning a generalizable style-mapping
   transfer function without utilizing the ground-truth target Y during training.

Mechanics: epsilon-prediction Gaussian DDPM on the 6-channel roll rescaled to
[-1, 1], a compact AdaGN U-Net, and classifier-free guidance with independent
scales for content and style (dual CFG). All shapes are (B, 6, 128, 128).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Roll constants (match the competition spec / pianoroll.py) ---
N_CH = 6            # 5 pitched track slots (0..4) + 1 drum (channel 5)
N_PITCH = 128
N_TIME = 128
N_CHROMA = 12
STYLE_DIM = 256


# ---------------------------------------------------------------------------
# Content -> chroma conditioning (the bottleneck).
# ---------------------------------------------------------------------------
def content_to_chroma_map(x: torch.Tensor) -> torch.Tensor:
    """(B,6,128,128) -> (B,12,128,128).

    Fold the pitched channels (0..4) into 12 pitch-classes per timestep, then
    broadcast across the pitch axis. Drum (ch 5) is intentionally excluded: it
    is style, not harmonic content. Output is L2-normalised per (b,t) column so
    the conditioning encodes *which* classes are active, not absolute loudness.
    """
    # Scale from [-1, 1] (model space) back to [0, 1] (probability/activation space)
    # so that inactive cells are 0.0, avoiding background accumulation of -1.0 values.
    x_01 = (x + 1.0) * 0.5
    pitched = x_01[:, :5].sum(dim=1)                    # (B,128,128) pitch,time
    B, P, T = pitched.shape
    idx = torch.arange(P, device=x.device) % N_CHROMA   # (128,) -> class of each pitch
    pc = torch.zeros(B, N_CHROMA, T, device=x.device, dtype=x.dtype)
    pc.index_add_(1, idx, pitched)                      # group rows by p%12 -> (B,12,T)
    pc = pc / (pc.norm(dim=1, keepdim=True) + 1e-6)     # normalise per timestep
    cond = pc.unsqueeze(2).expand(B, N_CHROMA, N_PITCH, T)  # broadcast over pitch
    return cond.contiguous()



# ---------------------------------------------------------------------------
# Style encoder: a single Z example -> global style vector.
# ---------------------------------------------------------------------------
class StyleEncoder(nn.Module):
    def __init__(self, in_ch: int = N_CH, style_dim: int = STYLE_DIM, hidden: int = 64):
        super().__init__()
        def gn(c):
            return nn.GroupNorm(min(8, c), c)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(hidden, hidden * 2, 4, 2, 1), gn(hidden * 2), nn.SiLU(),
            nn.Conv2d(hidden * 2, hidden * 4, 4, 2, 1), gn(hidden * 4), nn.SiLU(),
            nn.Conv2d(hidden * 4, hidden * 4, 4, 2, 1), gn(hidden * 4), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.proj = nn.Sequential(nn.Linear(hidden * 4, style_dim), nn.SiLU(),
                                  nn.Linear(style_dim, style_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(z))


# ---------------------------------------------------------------------------
# Time embedding + AdaGN residual blocks + compact U-Net.
# ---------------------------------------------------------------------------
def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class AdaGN(nn.Module):
    """GroupNorm whose scale/shift are predicted from the conditioning vector."""
    def __init__(self, ch: int, cond_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch, affine=False)
        self.to_ss = nn.Linear(cond_dim, ch * 2)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s, b = self.to_ss(c)[..., None, None].chunk(2, dim=1)
        return self.norm(x) * (1 + s) + b


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = AdaGN(in_ch, cond_dim)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.norm2 = AdaGN(out_ch, cond_dim)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x, c)))
        h = self.conv2(F.silu(self.norm2(h, c)))
        return h + self.skip(x)


class CondUNet(nn.Module):
    """Predict epsilon. Input = noisy roll (6ch) concat chroma-content (12ch)."""
    def __init__(self, base: int = 64, cond_dim: int = STYLE_DIM, mults=(1, 2, 4)):
        super().__init__()
        self.cond_dim = cond_dim
        self.time_mlp = nn.Sequential(nn.Linear(base, cond_dim), nn.SiLU(),
                                      nn.Linear(cond_dim, cond_dim))
        self.base = base
        in_ch = N_CH + N_CHROMA
        chs = [base * m for m in mults]

        self.in_conv = nn.Conv2d(in_ch, base, 3, 1, 1)
        # Down path
        self.downs = nn.ModuleList()
        self.downsamps = nn.ModuleList()
        prev = base
        self.down_chs = []
        for c in chs:
            self.downs.append(ResBlock(prev, c, cond_dim))
            self.down_chs.append(c)
            self.downsamps.append(nn.Conv2d(c, c, 4, 2, 1))
            prev = c
        # Middle
        self.mid1 = ResBlock(prev, prev, cond_dim)
        self.mid2 = ResBlock(prev, prev, cond_dim)
        # Up path (mirror)
        self.ups = nn.ModuleList()
        self.upsamps = nn.ModuleList()
        for c in reversed(chs):
            self.upsamps.append(nn.ConvTranspose2d(prev, c, 4, 2, 1))
            self.ups.append(ResBlock(c + c, c, cond_dim))  # +skip
            prev = c
        self.out_norm = nn.GroupNorm(min(8, prev), prev)
        self.out_conv = nn.Conv2d(prev, N_CH, 3, 1, 1)

    def forward(self, x_noisy, chroma_cond, t, style_vec):
        c = self.time_mlp(timestep_embedding(t, self.base)) + style_vec
        h = self.in_conv(torch.cat([x_noisy, chroma_cond], dim=1))
        skips = []
        for block, ds in zip(self.downs, self.downsamps):
            h = block(h, c)
            skips.append(h)
            h = ds(h)
        h = self.mid1(h, c)
        h = self.mid2(h, c)
        for up, block, skip in zip(self.upsamps, self.ups, reversed(skips)):
            h = up(h)
            h = block(torch.cat([h, skip], dim=1), c)
        return self.out_conv(F.silu(self.out_norm(h)))


# ---------------------------------------------------------------------------
# The full conditional model (content chroma + style encoder + UNet + null emb).
# ---------------------------------------------------------------------------
class StyleTransferDiffusion(nn.Module):
    def __init__(self, base: int = 64, style_dim: int = STYLE_DIM, mults=(1, 2, 4)):
        super().__init__()
        self.style_enc = StyleEncoder(style_dim=style_dim)
        self.unet = CondUNet(base=base, cond_dim=style_dim, mults=mults)
        # learned "null" style for classifier-free guidance
        self.null_style = nn.Parameter(torch.zeros(style_dim))
        self.style_dim = style_dim

    def encode_style(self, z: torch.Tensor) -> torch.Tensor:
        return self.style_enc(z)

    def forward(self, x_noisy, content, t, z=None, style_vec=None,
                drop_content: Optional[torch.Tensor] = None,
                drop_style: Optional[torch.Tensor] = None):
        B = x_noisy.shape[0]
        if style_vec is None:
            style_vec = self.encode_style(z)
        if drop_style is not None:
            null = self.null_style.expand(B, -1)
            style_vec = torch.where(drop_style[:, None].bool(), null, style_vec)
        chroma = content_to_chroma_map(content)
        if drop_content is not None:
            chroma = chroma * (~drop_content[:, None, None, None].bool()).to(chroma.dtype)
        return self.unet(x_noisy, chroma, t, style_vec)


# ---------------------------------------------------------------------------
# Gaussian diffusion (cosine schedule, eps-prediction).
# ---------------------------------------------------------------------------
def cosine_betas(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = 1 - (ac[1:] / ac[:-1])
    return torch.clip(betas, 1e-4, 0.999)


class GaussianDiffusion:
    def __init__(self, timesteps: int = 1000, device: str = "cpu"):
        self.T = timesteps
        b = cosine_betas(timesteps).to(device)
        a = 1.0 - b
        ac = torch.cumprod(a, dim=0)
        self.betas = b
        self.alphas_cumprod = ac
        self.sqrt_ac = torch.sqrt(ac)
        self.sqrt_one_minus_ac = torch.sqrt(1 - ac)
        self.device = device

    def q_sample(self, x0, t, noise):
        return (self.sqrt_ac[t][:, None, None, None] * x0
                + self.sqrt_one_minus_ac[t][:, None, None, None] * noise)

    def p_losses(self, model: StyleTransferDiffusion, y0, content, z,
                 p_drop_content: float = 0.1, p_drop_style: float = 0.1):
        B = y0.shape[0]
        t = torch.randint(0, self.T, (B,), device=y0.device)
        noise = torch.randn_like(y0)
        y_noisy = self.q_sample(y0, t, noise)
        drop_c = (torch.rand(B, device=y0.device) < p_drop_content)
        drop_s = (torch.rand(B, device=y0.device) < p_drop_style)
        eps = model(y_noisy, content, t, z=z, drop_content=drop_c, drop_style=drop_s)
        return F.mse_loss(eps, noise)

    @torch.no_grad()
    def ddim_sample(self, model: StyleTransferDiffusion, content, z,
                    steps: int = 50, w_content: float = 2.0, w_style: float = 3.0,
                    eta: float = 0.0):
        """Dual classifier-free guidance:
        eps = eps(0,0) + w_c*(eps(c,0)-eps(0,0)) + w_s*(eps(c,s)-eps(c,0))."""
        B = content.shape[0]
        dev = content.device
        style_vec = model.encode_style(z)
        null = model.null_style.expand(B, -1)
        shape = (B, N_CH, N_PITCH, N_TIME)
        x = torch.randn(shape, device=dev)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).long()
        for i in range(steps):
            t = ts[i].expand(B)
            zeros_c = torch.ones(B, device=dev)   # drop content -> chroma zeroed
            # three passes
            e_uncond = model(x, content, t, style_vec=null, drop_content=zeros_c)
            e_content = model(x, content, t, style_vec=null)
            e_full = model(x, content, t, style_vec=style_vec)
            eps = (e_uncond
                   + w_content * (e_content - e_uncond)
                   + w_style * (e_full - e_content))
            ac_t = self.alphas_cumprod[t][:, None, None, None]
            x0 = (x - torch.sqrt(1 - ac_t) * eps) / torch.sqrt(ac_t)
            x0 = x0.clamp(-1, 1)
            if i == steps - 1:
                x = x0
            else:
                t_next = ts[i + 1].expand(B)
                ac_n = self.alphas_cumprod[t_next][:, None, None, None]
                sigma = eta * torch.sqrt((1 - ac_n) / (1 - ac_t) * (1 - ac_t / ac_n))
                dir_xt = torch.sqrt(1 - ac_n - sigma ** 2) * eps
                x = torch.sqrt(ac_n) * x0 + dir_xt + sigma * torch.randn_like(x)
        return x  # in [-1,1]


# ---------------------------------------------------------------------------
# Roll <-> [-1,1] helpers.
# ---------------------------------------------------------------------------
def roll_to_model(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def model_to_roll(xm1: torch.Tensor) -> torch.Tensor:
    return ((xm1 + 1.0) * 0.5).clamp(0, 1)
