import os
import sys
import time
import math
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# Add workspace and current dir to path to import utility
WORKSPACE_DIR = Path("c:/Users/andre/Desktop/GenAI_Hackathon")
if WORKSPACE_DIR.exists():
    sys.path.insert(0, str(WORKSPACE_DIR))
    
# Auto-detect Kaggle environment paths vs local environment paths
if Path("/kaggle/input").exists():
    # Kaggle environment
    print("[INFO] Running in Kaggle environment")
    DATA_DIR = Path("/kaggle/input/competitions/sapienza-genai-hackathon/dataset")
    MANIFEST_PATH = DATA_DIR / "manifest.csv"
    OUTPUT_PATH = Path("/kaggle/working/submission.csv")
    
    # Auto-detect Kaggle utility path
    UTILITY_SEARCH = [
        Path("/kaggle/input/sapienza-genai-hackathon"),
        DATA_DIR.parent,
        DATA_DIR,
    ]
    utility_parent = next((p for p in UTILITY_SEARCH if (p / "utility").is_dir()), None)
    if utility_parent is not None and str(utility_parent) not in sys.path:
        sys.path.insert(0, str(utility_parent))
        
    # Auto-detect checkpoint under /kaggle/input
    possible_paths = [
        Path("/kaggle/input/models/andreamasciarelli/transformer/pytorch"),
        Path("/kaggle/input/models/lucazualdi/dit-gen-ai-hackathon/pytorch/default/1"),
        Path("/kaggle/input"),
    ]
    CKPT_PATH = None
    for p in possible_paths:
        if p.exists():
            pt_files = list(p.rglob("*.pt"))
            if pt_files:
                CKPT_PATH = pt_files[0]
                break
    if CKPT_PATH is None:
        raise FileNotFoundError("Could not find any .pt model checkpoint under /kaggle/input")
else:
    # Local environment
    print("[INFO] Running in local environment")
    DATA_DIR = WORKSPACE_DIR / "data"
    MANIFEST_PATH = DATA_DIR / "manifest.csv"
    OUTPUT_PATH = WORKSPACE_DIR / "outputs" / "submission.csv"
    CKPT_PATH = WORKSPACE_DIR / "Diffusion_Transformer" / "diffusion_dit_oneshot_oneshot.pt"

print(f"Paths configurations:")
print(f"  DATA_DIR: {DATA_DIR}")
print(f"  MANIFEST: {MANIFEST_PATH}")
print(f"  CKPT:     {CKPT_PATH}")
print(f"  OUTPUT:   {OUTPUT_PATH}")

from utility import pianoroll as pr
from utility import submission as sub
from utility import data as data_io

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- Model Definitions ---
N_CH = 6
N_PITCH = 128
N_TIME = 128
N_CHROMA = 12
STYLE_DIM = 256

def content_to_chroma_map(x: torch.Tensor) -> torch.Tensor:
    x_01 = (x + 1.0) * 0.5
    pitched = x_01[:, :5].sum(dim=1)
    B, P, T = pitched.shape
    idx = torch.arange(P, device=x.device) % N_CHROMA
    pc = torch.zeros(B, N_CHROMA, T, device=x.device, dtype=x.dtype)
    pc.index_add_(1, idx, pitched)
    pc = pc / (pc.norm(dim=1, keepdim=True) + 1e-6)
    cond = pc.unsqueeze(2).expand(B, N_CHROMA, N_PITCH, T)
    return cond.contiguous()

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb

class StyleEncoder(nn.Module):
    def __init__(self, in_ch: int = N_CH, style_dim: int = STYLE_DIM, hidden: int = 64):
        super().__init__()
        def gn(c): return nn.GroupNorm(min(8, c), c)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(hidden, hidden * 2, 4, 2, 1), gn(hidden * 2), nn.SiLU(),
            nn.Conv2d(hidden * 2, hidden * 4, 4, 2, 1), gn(hidden * 4), nn.SiLU(),
            nn.Conv2d(hidden * 4, hidden * 4, 4, 2, 1), gn(hidden * 4), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden * 4, style_dim), nn.SiLU(),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(z))

class AdaLNZero(nn.Module):
    def __init__(self, d_model: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.proj = nn.Linear(cond_dim, 6 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        params = self.proj(F.silu(c)).chunk(6, dim=-1)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = params
        return (self.norm(x) * (1 + scale_a.unsqueeze(1)) + shift_a.unsqueeze(1),
                gate_a.unsqueeze(1),
                self.norm(x) * (1 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1),
                gate_f.unsqueeze(1))

class DiTBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, cond_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.adaLN = AdaLNZero(d_model, cond_dim)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        dim_ff = int(d_model * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x_a, gate_a, x_f, gate_f = self.adaLN(x, c)
        attn_out, _ = self.attn(x_a, x_a, x_a)
        x = x + gate_a.tanh() * attn_out
        x = x + gate_f.tanh() * self.ff(x_f)
        return x

class CondDiT(nn.Module):
    def __init__(self, in_ch: int = N_CH + N_CHROMA, out_ch: int = N_CH, patch_size: int = 8,
                 d_model: int = 384, depth: int = 8, nhead: int = 6, cond_dim: int = STYLE_DIM,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.patch_size = P = patch_size
        self.out_ch = out_ch
        H, W = N_PITCH // P, N_TIME // P
        self.H, self.W = H, W
        patch_dim = in_ch * P * P

        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.register_buffer("pos_embed", self._build_pos_embed(H, W, d_model))
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim + cond_dim, cond_dim * 2), nn.SiLU(),
            nn.Linear(cond_dim * 2, cond_dim),
        )
        self.time_embed = nn.Sequential(
            nn.Linear(d_model, cond_dim), nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.d_model_for_time = d_model

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, nhead, cond_dim, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        out_patch = out_ch * P * P
        self.head = nn.Linear(d_model, out_patch)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _build_pos_embed(H: int, W: int, d_model: int) -> torch.Tensor:
        assert d_model % 4 == 0
        d_half = d_model // 2
        half = d_half // 2

        def sin_embed(pos: torch.Tensor, dim: int) -> torch.Tensor:
            freqs = torch.exp(-math.log(10000) * torch.arange(dim, dtype=torch.float32) / dim)
            x = pos[:, None] * freqs[None]
            return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

        rows = torch.arange(H, dtype=torch.float32)
        cols = torch.arange(W, dtype=torch.float32)
        pe_r = sin_embed(rows, half)
        pe_c = sin_embed(cols, half)

        pe_r2 = pe_r.unsqueeze(1).expand(H, W, d_half).reshape(H * W, d_half)
        pe_c2 = pe_c.unsqueeze(0).expand(H, W, d_half).reshape(H * W, d_half)
        pe = torch.cat([pe_r2, pe_c2], dim=-1)
        return pe.unsqueeze(0)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        P = self.patch_size
        x = x.reshape(B, C, H // P, P, W // P, P)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.reshape(B, (H // P) * (W // P), C * P * P)
        return x

    def unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        P = self.patch_size
        h, w = self.H, self.W
        tokens = tokens.reshape(B, h, w, self.out_ch, P, P)
        tokens = tokens.permute(0, 3, 1, 4, 2, 5).contiguous()
        return tokens.reshape(B, self.out_ch, h * P, w * P)

    def forward(self, x_noisy: torch.Tensor, chroma_cond: torch.Tensor,
                t: torch.Tensor, style_vec: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x_noisy, chroma_cond], dim=1)
        tokens = self.patch_embed(self.patchify(inp))
        tokens = tokens + self.pos_embed
        t_emb = self.time_embed(timestep_embedding(t, self.d_model_for_time))
        cond = self.cond_mlp(torch.cat([t_emb, style_vec], dim=-1))
        for block in self.blocks:
            tokens = block(tokens, cond)
        tokens = self.norm(tokens)
        tokens = self.head(tokens)
        return self.unpatchify(tokens)

class StyleTransferDiffusion(nn.Module):
    def __init__(self, style_dim: int = STYLE_DIM, patch_size: int = 8,
                 d_model: int = 384, depth: int = 8, nhead: int = 6,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.style_enc = StyleEncoder(style_dim=style_dim)
        self.dit = CondDiT(
            in_ch = N_CH + N_CHROMA,
            out_ch = N_CH,
            patch_size = patch_size,
            d_model = d_model,
            depth = depth,
            nhead = nhead,
            cond_dim = style_dim,
            mlp_ratio = mlp_ratio,
            dropout = dropout,
        )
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
        return self.dit(x_noisy, chroma, t, style_vec)

class GaussianDiffusion:
    def __init__(self, timesteps: int = 1000, device: str = "cpu"):
        self.T = timesteps
        b = self.cosine_betas(timesteps).to(device)
        a = 1.0 - b
        ac = torch.cumprod(a, dim=0)
        self.betas = b
        self.alphas_cumprod = ac
        self.sqrt_ac = torch.sqrt(ac)
        self.sqrt_one_minus_ac = torch.sqrt(1 - ac)
        self.device = device

    @staticmethod
    def cosine_betas(timesteps: int, s: float = 0.008) -> torch.Tensor:
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        return torch.clip(1 - (ac[1:] / ac[:-1]), 1e-4, 0.999)

    @torch.no_grad()
    def ddim_sample(self, model: StyleTransferDiffusion, content, z,
                    steps: int = 50, w_content: float = 2.0,
                    w_style: float = 3.0, eta: float = 0.0):
        B = content.shape[0]
        dev = content.device
        style_vec = model.encode_style(z)
        null = model.null_style.expand(B, -1)
        x = torch.randn((B, N_CH, N_PITCH, N_TIME), device=dev)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).long()

        for i in range(steps):
            t = ts[i].expand(B)
            zeros_c = torch.ones(B, device=dev)
            e_uncond = model(x, content, t, style_vec=null, drop_content=zeros_c)
            e_content = model(x, content, t, style_vec=null)
            e_full = model(x, content, t, style_vec=style_vec)

            content_delta = e_content - e_uncond
            style_delta = e_full - e_content

            eps = e_uncond + w_content * content_delta + w_style * style_delta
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

        return x

def roll_to_model(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0

def model_to_roll(xm1: torch.Tensor) -> torch.Tensor:
    return ((xm1 + 1.0) * 0.5).clamp(0, 1)

def bundle_to_tensor(bundle) -> torch.Tensor:
    pitched = bundle['pitched']
    drum = bundle['drum']
    track_ids = bundle['track_ids']
    out = np.zeros((6, 128, 128), dtype=np.float32)
    for i, tid in enumerate(track_ids):
        tid = int(tid)
        if 0 <= tid <= 4:
            out[tid] = pitched[i]
    out[5] = drum
    return torch.from_numpy(out)

# --- Pure Decoder (No target style profiles, histograms or remapping) ---
def decode_pure(gen_roll: np.ndarray, x_track_ids: np.ndarray, x_drum: np.ndarray | None = None, 
                threshold: float = 0.10, chroma_weight: float = 3.0, chroma_smoothing: float = 0.15,
                x_roll_for_chroma: np.ndarray | None = None) -> dict:
    notes_out = []
    
    # Pre-calculate content chroma map if requested
    if chroma_weight > 0.0 and x_roll_for_chroma is not None:
        x_roll = x_roll_for_chroma.max(axis=0) if x_roll_for_chroma.size > 0 else np.zeros((128, 128))
        chroma_x = np.zeros((12, 128), dtype=np.float32)
        for p in range(128):
            chroma_x[p % 12] += x_roll[p]
        chroma_max = chroma_x.max(axis=0, keepdims=True)
        chroma_x = np.divide(chroma_x, chroma_max, out=np.zeros_like(chroma_x), where=chroma_max > 0)
        chroma_x = chroma_x + chroma_smoothing
        
    # Pitched tracks
    for i, tid in enumerate(x_track_ids):
        tid = int(tid)
        if not (0 <= tid <= 4):
            continue
        
        ch_roll = gen_roll[tid].copy()
        if chroma_weight > 0.0 and x_roll_for_chroma is not None:
            for t in range(128):
                for p in range(128):
                    ch_roll[p, t] *= (chroma_x[p % 12, t] ** chroma_weight)
                    
        notes_track = pr.roll_to_notes(ch_roll, threshold=threshold, is_drum=False, track_id=tid)
        notes_out.extend(notes_track)
        
    # Drum track (always copy drums from content X)
    if x_drum is not None:
        drum_notes = pr.roll_to_notes(x_drum, is_drum=True, track_id=999)
        notes_out.extend(drum_notes)
        
    # Reconstruct the bundle
    out_pitched = np.zeros((len(x_track_ids), 128, 128), dtype=np.float32)
    for note in notes_out:
        if note.is_drum:
            continue
        start = pr.beats_to_steps(note.onset_beats)
        end = start + max(pr.beats_to_steps(note.duration_beats), pr.MIN_NOTE_CELLS)
        start = min(start, 127)
        end = min(end, 128)
        v = float(note.velocity) / 127.0
        for idx_tr, tr_id in enumerate(x_track_ids):
            if int(tr_id) == note.track_id:
                out_pitched[idx_tr, note.pitch, start:end] = np.maximum(out_pitched[idx_tr, note.pitch, start:end], v)
                
    out_drum = np.zeros((128, 128), dtype=np.float32)
    for note in notes_out:
        if not note.is_drum:
            continue
        start = pr.beats_to_steps(note.onset_beats)
        end = start + max(pr.beats_to_steps(note.duration_beats), pr.MIN_NOTE_CELLS)
        start = min(start, 127)
        end = min(end, 128)
        v = float(note.velocity) / 127.0
        out_drum[note.pitch, start:end] = np.maximum(out_drum[note.pitch, start:end], v)
        
    return {"pitched": out_pitched, "drum": out_drum, "track_ids": x_track_ids}

# --- Main Inference Loop ---
def main():
    print(f"Loading checkpoint from: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    cargs = ckpt.get("args", {})
    
    gen_model = StyleTransferDiffusion(
        d_model=cargs.get("d_model", 320),
        depth=cargs.get("depth", 6),
        nhead=cargs.get("nhead", 8)
    ).to(DEVICE)
    gen_model.load_state_dict(ckpt["state_dict"])
    gen_model.eval()
    
    gen_diff = GaussianDiffusion(timesteps=1000, device=DEVICE)
    
    # Load manifest and filter for test splits
    df = pd.read_csv(MANIFEST_PATH)
    test_df = df[df["split"].isin(["test", "test_public", "test_hidden"])].reset_index(drop=True)
    if len(test_df) == 0:
        test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Total test items to predict: {len(test_df)}")
    
    # Batch size for parallel inference
    batch_size = 32
    print(f"Running inference with batch size = {batch_size}...")
    
    all_rows = []
    t_start = time.time()
    
    # Process in batches
    for i in tqdm(range(0, len(test_df), batch_size)):
        batch_df = test_df.iloc[i : i + batch_size]
        B = len(batch_df)
        
        # Load rolls and convert to stacked tensors
        content_list = []
        z_list = []
        xb_list = []
        
        for _, r in batch_df.iterrows():
            xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
            zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
            xb_list.append(xb)
            
            content_list.append(bundle_to_tensor(xb))
            z_list.append(bundle_to_tensor(zb))
            
        content_batch = torch.stack(content_list, dim=0)
        z_batch = torch.stack(z_list, dim=0)
        
        content_scaled = roll_to_model(content_batch).to(DEVICE)
        z_scaled = roll_to_model(z_batch).to(DEVICE)
        
        # batched DDIM sampling (50 steps, w_content=1.5, w_style=15.0)
        with torch.no_grad():
            gen_batch = gen_diff.ddim_sample(
                gen_model, content_scaled, z_scaled, 
                steps=50, w_content=1.5, w_style=15.0
            )
        gen_rolls = model_to_roll(gen_batch).cpu().numpy()
        
        # decode each item in the batch sequentially
        for j, (_, r) in enumerate(batch_df.iterrows()):
            xb = xb_list[j]
            gen_roll = gen_rolls[j]
            
            # decode with optimal pure parameters
            bundle = decode_pure(
                gen_roll, xb['track_ids'], x_drum=xb.get('drum'), 
                threshold=0.30, chroma_weight=1.0, chroma_smoothing=0.15,
                x_roll_for_chroma=xb.get('pitched')
            )
            
            item_rows = list(sub.bundle_to_rows(r['item_id'], bundle))
            all_rows.append({
                'ID': str(r['item_id']), 
                'notes': sub.encode_notes(item_rows)
            })
            
    # Save to submission CSV
    print(f"\nInference complete in {time.time() - t_start:.1f}s.")
    out_df = pd.DataFrame(all_rows, columns=list(sub.SUBMISSION_COLUMNS))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved submission CSV to {OUTPUT_PATH}")
    
    # Validate submission file
    print("Validating submission file...")
    per_note = sub.validate_submission(str(OUTPUT_PATH), required_item_ids=test_df['item_id'].tolist())
    print(f"[SUCCESS] Submission validated successfully! {len(per_note)} notes generated across {len(out_df)} test items.")

if __name__ == "__main__":
    main()
