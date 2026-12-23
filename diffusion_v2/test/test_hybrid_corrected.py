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
from dataset_diffusion import bundle_to_tensor
from decode import decode_to_bundle

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = Path("checkpoints/diffusion_local_corrected.pt")
DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"

def load_target_profile(style_tgt):
    p = STYLE_PROFILES_DIR / f"{style_tgt}.npz"
    if p.exists():
        with np.load(p) as z: return {k:z[k] for k in z.files}
    return None

def cosine(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12: return 0.0
    return float(np.dot(a, b) / (na * nb))

def hybrid_decode_to_bundle(gen_roll, xb, z_tensor, target_profile,
                             k_scale=3.0, chroma_weight=1.0, tp_weight=1.0,
                             chroma_smoothing=0.2, tp_smoothing=0.1):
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
                    
    # Now decode using the guided roll (we pass pitch_remap=True, pitch_weight_strength=0.0 to decode_to_bundle)
    return decode_to_bundle(guided_roll, x_track_ids, z_tensor, x_drum=xb.get('drum'),
                            target_profile=target_profile, k_scale=k_scale, pitch_remap=True, pitch_weight_strength=0.0)

@torch.no_grad()
def sweep(limit=20):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df['split']=='val'].reset_index(drop=True).iloc[:limit]
    
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    cargs = ckpt.get('args', {})
    model = StyleTransferDiffusion(base=cargs.get('base',64), style_dim=cargs.get('style_dim',256)).to(DEVICE)
    model.load_state_dict(ckpt['state_dict'])
    diff = GaussianDiffusion(timesteps=cargs.get('timesteps',1000), device=DEVICE)
    
    # Generate samples first to save time
    samples = []
    for _, r in df.iterrows():
        xb = data_io.load_roll_bundle(str(DATA_DIR/r['X_path']))
        zb = data_io.load_roll_bundle(str(DATA_DIR/r['Z_path']))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t     = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
        gen = diff.ddim_sample(model, content, z_t, steps=50, w_content=1.5, w_style=5.0)
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
        prof = load_target_profile(r['style_tgt'])
        if prof is None:
            prof = M.build_style_profile_from_bundles([data_io.load_roll_bundle(str(DATA_DIR/r['Y_path']))])
        samples.append((xb, zb, gen_roll, prof))
        
    configs = [
        # (chroma_weight, tp_weight, k_scale)
        (0.0, 0.0, 4.5), # baseline
        (1.0, 0.0, 4.5),
        (1.0, 1.0, 4.5),
        (1.0, 1.0, 3.5),
        (1.0, 1.0, 2.5),
        (1.5, 1.0, 3.0),
        (1.5, 1.5, 3.0),
        (1.5, 1.0, 2.5),
        (0.8, 1.0, 3.0),
        (0.8, 1.2, 3.0),
        (0.5, 1.0, 3.5),
        (0.5, 1.0, 4.0),
    ]
    
    results = []
    for cw, tw, ks in configs:
        per = []
        for xb, zb, gen_roll, prof in samples:
            bundle = hybrid_decode_to_bundle(gen_roll, xb, bundle_to_tensor(zb).numpy(), prof,
                                             k_scale=ks, chroma_weight=cw, tp_weight=tw)
            out_hists = M.compute_histograms(bundle)
            x_combined = data_io.combined_roll_from_bundle(xb)
            cp = M.content_preservation(x_combined, data_io.combined_roll_from_bundle(bundle))
            rec = {"CP": cp}
            for k in M.HIST_NAMES:
                rec[k] = cosine(out_hists[k], prof[k])
            rec["SF"] = np.mean([rec[k] for k in M.HIST_NAMES])
            rec["HM"] = M.harmonic_mean(rec["CP"], rec["SF"])
            per.append(rec)
            
        cp_avg = float(np.mean([d['CP'] for d in per]))
        sf_avg = float(np.mean([d['SF'] for d in per]))
        hm_avg = float(np.mean([d['HM'] for d in per]))
        print(f"cw={cw:.1f} tw={tw:.1f} ks={ks:.1f} | CP={cp_avg:.4f} SF={sf_avg:.4f} HM={hm_avg:.4f}")
        results.append(((cw, tw, ks), hm_avg, cp_avg, sf_avg))
        
    print("\nSorted by HM:")
    results.sort(key=lambda x: x[1], reverse=True)
    for cfg, hm, cp, sf in results:
        print(f"cw={cfg[0]:.1f} tw={cfg[1]:.1f} ks={cfg[2]:.1f} | HM={hm:.4f} (CP={cp:.4f}, SF={sf:.4f})")

if __name__ == "__main__":
    sweep()
