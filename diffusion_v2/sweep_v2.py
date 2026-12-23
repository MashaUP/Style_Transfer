import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Ensure utility and local dirs are in path
sys.path.insert(0, str(Path("..").resolve()))
sys.path.insert(0, str(Path(".").resolve()))

from utility import pianoroll as pr
from utility import metric as M
from utility import data as data_io
from diffusion import StyleTransferDiffusion, GaussianDiffusion, roll_to_model, model_to_roll
from dataset_diffusion import bundle_to_tensor
from decode import decode_to_bundle

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"
CKPT_PATH = Path("checkpoints/diffusion_local_corrected.pt")

def load_target_profile(style_tgt):
    p = STYLE_PROFILES_DIR / f"{style_tgt}.npz"
    if p.exists():
        with np.load(p) as z: return {k: z[k] for k in z.files}
    return None

def cosine(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12: return 0.0
    return float(np.dot(a, b) / (na * nb))

@torch.no_grad()
def main():
    print(f"Device: {DEVICE}")
    print(f"Loading checkpoint from {CKPT_PATH}...")
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    args = ckpt["args"]
    model = StyleTransferDiffusion(base=args["base"], style_dim=args["style_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    diff = GaussianDiffusion(timesteps=args["timesteps"], device=DEVICE)

    # Load validation data
    df = pd.read_csv(MANIFEST_PATH)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    limit = 60
    val_df = val_df.iloc[:limit]
    print(f"Loaded {len(val_df)} validation items for parameter sweep.")

    # 1. DDIM sampling once to cache generated rolls
    print("Sampling validation set to cache generated rolls...")
    cached_samples = []
    t_start = time.time()
    for idx, (_, r) in enumerate(val_df.iterrows()):
        xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
        zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
        
        # Recommended CFG weights for generation
        gen = diff.ddim_sample(model, content, z_t, steps=50, w_content=1.5, w_style=5.0)
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
        
        prof = load_target_profile(r["style_tgt"])
        if prof is None:
            prof = M.build_style_profile_from_bundles(
                [data_io.load_roll_bundle(str(DATA_DIR / r["Y_path"]))]
            )
        cached_samples.append({
            "xb": xb,
            "zb_tensor": bundle_to_tensor(zb).numpy(),
            "gen_roll": gen_roll,
            "prof": prof
        })
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(val_df)} rolls...")
            
    print(f"Sampling complete in {time.time() - t_start:.1f}s. Now sweeping parameter grid...")

    # 2. Sweep post-processing parameters
    # Let's search a grid
    chroma_weights = [0.4, 0.6, 0.8, 1.0, 1.2]
    tp_weights = [0.6, 0.8, 1.0, 1.2, 1.4]
    k_scales = [2.5, 3.0, 3.5, 4.0]
    pitch_weight_strengths = [0.0, 0.3, 0.6]
    beat_dependent_remap_options = [True, False]

    results = []
    
    total_configs = (len(chroma_weights) * len(tp_weights) * len(k_scales) * 
                     len(pitch_weight_strengths) * len(beat_dependent_remap_options))
    print(f"Total configurations to evaluate: {total_configs}")

    count = 0
    t_sweep_start = time.time()
    
    for cw in chroma_weights:
        for tw in tp_weights:
            for ks in k_scales:
                for pws in pitch_weight_strengths:
                    for bdr in beat_dependent_remap_options:
                        # Evaluate on the cached samples
                        cps, sfs, hms = [], [], []
                        for s in cached_samples:
                            xb = s["xb"]
                            zb_tensor = s["zb_tensor"]
                            gen_roll = s["gen_roll"]
                            prof = s["prof"]
                            
                            x_combined = data_io.combined_roll_from_bundle(xb)
                            
                            bundle = decode_to_bundle(
                                gen_roll, xb["track_ids"], zb_tensor,
                                x_drum=xb.get("drum"), target_profile=prof,
                                k_scale=ks, pitch_remap=True,
                                pitch_weight_strength=pws,
                                chroma_weight=cw, tp_weight=tw,
                                x_roll_for_chroma=xb.get("pitched"),
                                beat_dependent_remap=bdr
                            )
                            
                            out_hists = M.compute_histograms(bundle)
                            cp = M.content_preservation(x_combined, data_io.combined_roll_from_bundle(bundle))
                            
                            sims = []
                            for k in M.HIST_NAMES:
                                sims.append(cosine(out_hists[k], prof[k]))
                            sf = float(np.mean(sims))
                            hm = M.harmonic_mean(cp, sf)
                            
                            cps.append(cp)
                            sfs.append(sf)
                            hms.append(hm)
                            
                        avg_cp = float(np.mean(cps))
                        avg_sf = float(np.mean(sfs))
                        avg_hm = float(np.mean(hms))
                        
                        results.append({
                            "cw": cw, "tw": tw, "ks": ks, "pws": pws, "bdr": bdr,
                            "CP": avg_cp, "SF": avg_sf, "HM": avg_hm
                        })
                        
                        count += 1
                        if count % 100 == 0:
                            elapsed = time.time() - t_sweep_start
                            print(f"  Evaluated {count}/{total_configs} configs... (elapsed: {elapsed:.1f}s)")

    print(f"Sweep complete in {time.time() - t_sweep_start:.1f}s.")
    
    # Sort and print results
    df_res = pd.DataFrame(results)
    df_res.sort_values(by="HM", ascending=False, inplace=True)
    
    # Save sweep results to a CSV
    df_res.to_csv("sweep_v2_results.csv", index=False)
    print("Saved all results to sweep_v2_results.csv")
    
    print("\nTOP 20 CONFIGURATIONS BY HM:")
    for idx, r in df_res.head(20).iterrows():
        print(f"HM={r['HM']:.4f} (CP={r['CP']:.4f}, SF={r['SF']:.4f}) | "
              f"cw={r['cw']:.1f} tw={r['tw']:.1f} ks={r['ks']:.1f} pws={r['pws']:.1f} bdr={r['bdr']}")

if __name__ == "__main__":
    main()
