import os
import sys
import time
import copy
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import auto as tqdm_lib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

if ".." not in sys.path:
    sys.path.insert(0, str(Path("..").resolve()))
sys.path.insert(0, str(Path(".").resolve()))

from utility import pianoroll as pr
from utility import metric as M
from utility import data as data_io

from diffusion import StyleTransferDiffusion, GaussianDiffusion, roll_to_model, model_to_roll
from dataset_diffusion import TripletDataset, bundle_to_tensor
from decode import decode_to_bundle

# --- Setup paths ---
DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"
CKPT_DIR = Path("checkpoints")
CKPT_PATH = CKPT_DIR / "diffusion_local_corrected.pt"

CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = (DEVICE == "cuda") and torch.cuda.is_bf16_supported()
print(f"Device: {DEVICE} | bf16: {USE_BF16}")

# Hyperparameters
EPOCHS         = 15
BATCH_SIZE     = 24
LR             = 2e-4
BASE           = 64
STYLE_DIM      = 256
TIMESTEPS      = 1000
EMA_DECAY      = 0.999
P_DROP_CONTENT = 0.1
P_DROP_STYLE   = 0.1
EVAL_LIMIT     = 20
EVAL_STEPS     = 20
W_CONTENT      = 1.5
W_STYLE        = 5.0

class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        for s,m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(m, alpha=1-self.decay)
        for s,m in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(m)

def load_target_profile(style_tgt):
    p = STYLE_PROFILES_DIR / f"{style_tgt}.npz"
    if p.exists():
        with np.load(p) as z: return {k:z[k] for k in z.files}
    return None

@torch.no_grad()
def evaluate(model, diff, limit):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df['split']=='val'].reset_index(drop=True)
    if len(df)==0: return 0.0,0.0,0.0
    df = df.iloc[:limit]
    model.eval()
    per = []
    for _,r in df.iterrows():
        xb = data_io.load_roll_bundle(str(DATA_DIR/r['X_path']))
        zb = data_io.load_roll_bundle(str(DATA_DIR/r['Z_path']))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t     = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
        gen = diff.ddim_sample(model, content, z_t, steps=EVAL_STEPS, w_content=W_CONTENT, w_style=W_STYLE)
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
        prof = load_target_profile(r['style_tgt'])
        if prof is None:
            prof = M.build_style_profile_from_bundles([data_io.load_roll_bundle(str(DATA_DIR/r['Y_path']))])
        bundle = decode_to_bundle(gen_roll, xb['track_ids'], bundle_to_tensor(zb).numpy(), x_drum=xb.get('drum'), target_profile=prof)
        per.append(M.score_item(data_io.combined_roll_from_bundle(xb), bundle, prof))
    return (float(np.mean([d['CP'] for d in per])),
            float(np.mean([d['SF'] for d in per])),
            float(np.mean([d['score'] for d in per])))

def train():
    torch.manual_seed(0)
    train_ds = TripletDataset(MANIFEST_PATH, DATA_DIR, split='train', require_y=False)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                          pin_memory=(DEVICE=='cuda'), drop_last=True)
    print(f"Train triplets: {len(train_ds)}")
    
    model = StyleTransferDiffusion(base=BASE, style_dim=STYLE_DIM).to(DEVICE)
    diff = GaussianDiffusion(timesteps=TIMESTEPS, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ema = EMA(model, EMA_DECAY)
    
    autocast = (torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16 if USE_BF16 else torch.float32)
                if DEVICE=='cuda' else torch.amp.autocast(device_type='cpu', enabled=False))
                
    best_hm = -1.0
    for ep in range(1, EPOCHS+1):
        model.train()
        running = 0.0
        n = 0
        t0 = time.time()
        for content, style_ex, target in train_dl:
            content = roll_to_model(content).to(DEVICE, non_blocking=True)
            style_ex = roll_to_model(style_ex).to(DEVICE, non_blocking=True)
            target = roll_to_model(target).to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast:
                loss = diff.p_losses(model, target, content, style_ex, P_DROP_CONTENT, P_DROP_STYLE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            running += loss.item() * content.shape[0]
            n += content.shape[0]
        sched.step()
        print(f"[ep {ep:02d}] loss={running/max(n,1):.4f}  ({time.time()-t0:.1f}s)")
        
        if ep % 5 == 0 or ep == EPOCHS:
            cp, sf, hm = evaluate(ema.shadow, diff, EVAL_LIMIT)
            print(f"   -> val CP={cp:.4f} SF={sf:.4f} HM={hm:.4f}")
            if hm > best_hm:
                best_hm = hm
                torch.save({'epoch': ep, 'state_dict': ema.shadow.state_dict(),
                            'args': {'base': BASE, 'style_dim': STYLE_DIM, 'timesteps': TIMESTEPS},
                            'val_hm': hm}, CKPT_PATH)
                print(f"   -> saved best to {CKPT_PATH} (HM={best_hm:.4f})")

if __name__ == "__main__":
    train()
