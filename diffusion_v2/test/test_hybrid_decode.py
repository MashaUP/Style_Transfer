import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

if ".." not in sys.path:
    sys.path.insert(0, str(Path("..").resolve()))
sys.path.insert(0, str(Path(".").resolve()))

from utility import pianoroll as pr
from utility import metric as M
from utility import data as data_io
from diffusion import StyleTransferDiffusion, GaussianDiffusion, roll_to_model, model_to_roll
from dataset_diffusion import TripletDataset, bundle_to_tensor
from decode import decode_to_bundle

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Let's train a model for 5 epochs or load the best checkpoint.
# Wait, we deleted the temporary checkpoints/diffusion_local_ss.pt, but wait, do we have checkpoints/diffusion_local.pt?
# Yes! The original checkpoint is checkpoints/diffusion_local.pt.
# Wait, can we use checkpoints/diffusion_local.pt (even if it was trained supervised) just to test if the hybrid decoding improves it?
# Yes! If it improves the baseline model, it will also improve the self-supervised model when trained.
CKPT_PATH = Path("checkpoints/diffusion_local.pt")
DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"

def load_target_profile(style_tgt):
    p = STYLE_PROFILES_DIR / f"{style_tgt}.npz"
    if p.exists():
        with np.load(p) as z: return {k:z[k] for k in z.files}
    return None

def hybrid_decode_to_bundle(gen_roll, xb, z_tensor, target_profile,
                            k_scale=3.0, chroma_weight=1.0, tp_weight=1.0,
                            chroma_smoothing=0.2, tp_smoothing=0.1):
    """
    gen_roll: (6,128,128) in [0,1] from diffusion model.
    xb: original content bundle.
    z_tensor: style reference.
    target_profile: style profile.
    """
    pitched_x = xb.get("pitched")
    x_track_ids = xb.get("track_ids")
    
    # 1. Compute chroma of X
    x_roll = pitched_x.max(axis=0) if (pitched_x is not None and pitched_x.size > 0) else np.zeros((128, 128))
    chroma_x = np.zeros((12, 128))
    for p in range(128):
        chroma_x[p % 12] += x_roll[p]
    chroma_max = chroma_x.max(axis=0, keepdims=True)
    chroma_x = np.divide(chroma_x, chroma_max, out=np.zeros_like(chroma_x), where=chroma_max > 0)
    chroma_x = chroma_x + chroma_smoothing
    
    # 2. Compute style's time_pitch profile
    tp_prof = target_profile.get("time_pitch")
    
    # 3. Apply guidance filters to gen_roll pitched channels
    guided_roll = gen_roll.copy()
    for i, tid in enumerate(x_track_ids):
        tid = int(tid)
        if 0 <= tid <= 4:
            for t in range(128):
                b = t // 4
                for p in range(128):
                    factor = 1.0
                    if chroma_weight > 0:
                        factor *= (chroma_x[p % 12, t] ** chroma_weight)
                    if tp_weight > 0 and tp_prof is not None:
                        val = tp_prof[b, p] + tp_smoothing
                        factor *= (val ** tp_weight)
                    guided_roll[tid, p, t] *= factor
                    
    # Now decode using the guided roll
    return decode_to_bundle(guided_roll, x_track_ids, z_tensor, x_drum=xb.get('drum'), target_profile=target_profile, k_scale=k_scale)

@torch.no_grad()
def evaluate_hybrid(model, diff, limit=20, chroma_weight=1.0, tp_weight=1.0, k_scale=3.0):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df['split']=='val'].reset_index(drop=True).iloc[:limit]
    model.eval()
    per = []
    for _, r in df.iterrows():
        xb = data_io.load_roll_bundle(str(DATA_DIR/r['X_path']))
        zb = data_io.load_roll_bundle(str(DATA_DIR/r['Z_path']))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t     = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
        
        gen = diff.ddim_sample(model, content, z_t, steps=20, w_content=2.0, w_style=3.0)
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
        
        prof = load_target_profile(r['style_tgt'])
        if prof is None:
            prof = M.build_style_profile_from_bundles([data_io.load_roll_bundle(str(DATA_DIR/r['Y_path']))])
            
        # Run hybrid decoding
        bundle = hybrid_decode_to_bundle(gen_roll, xb, bundle_to_tensor(zb).numpy(), prof,
                                         k_scale=k_scale, chroma_weight=chroma_weight, tp_weight=tp_weight)
        score_dict = M.score_item(data_io.combined_roll_from_bundle(xb), bundle, prof)
        per.append(score_dict)
        
    return (float(np.mean([d['CP'] for d in per])),
            float(np.mean([d['SF'] for d in per])),
            float(np.mean([d['score'] for d in per])))

if __name__ == "__main__":
    if not CKPT_PATH.exists():
        print(f"Checkpoint not found at {CKPT_PATH}")
        sys.exit(1)
        
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    cargs = ckpt.get('args', {})
    model = StyleTransferDiffusion(base=cargs.get('base',64), style_dim=cargs.get('style_dim',256)).to(DEVICE)
    model.load_state_dict(ckpt['state_dict'])
    diff = GaussianDiffusion(timesteps=cargs.get('timesteps',1000), device=DEVICE)
    
    # Try different weights
    print("1. Standard decoding (no hybrid filters):")
    cp, sf, hm = evaluate_hybrid(model, diff, limit=20, chroma_weight=0.0, tp_weight=0.0)
    print(f"-> CP: {cp:.4f} | SF: {sf:.4f} | HM: {hm:.4f}")
    
    print("\n2. Hybrid decoding (chroma guidance only, weight=1.0):")
    cp, sf, hm = evaluate_hybrid(model, diff, limit=20, chroma_weight=1.0, tp_weight=0.0)
    print(f"-> CP: {cp:.4f} | SF: {sf:.4f} | HM: {hm:.4f}")
    
    print("\n3. Hybrid decoding (chroma guidance + time_pitch guidance, weight=1.0, k_scale=2.5):")
    cp, sf, hm = evaluate_hybrid(model, diff, limit=20, chroma_weight=1.0, tp_weight=1.0, k_scale=2.5)
    print(f"-> CP: {cp:.4f} | SF: {sf:.4f} | HM: {hm:.4f}")

    print("\n4. Hybrid decoding (chroma guidance weight=2.0 + time_pitch guidance weight=2.0, k_scale=2.5):")
    cp, sf, hm = evaluate_hybrid(model, diff, limit=20, chroma_weight=2.0, tp_weight=2.0, k_scale=2.5)
    print(f"-> CP: {cp:.4f} | SF: {sf:.4f} | HM: {hm:.4f}")
