"""Final fine-grained sweep around the best config (pw=1.0+)."""
import sys, time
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

DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"
CKPT_PATH = Path("checkpoints/diffusion_local_corrected.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
args = ckpt["args"]
model = StyleTransferDiffusion(base=args["base"], style_dim=args["style_dim"]).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()
diff = GaussianDiffusion(timesteps=args["timesteps"], device=DEVICE)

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
def sweep(limit=20):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["split"] == "val"].reset_index(drop=True).iloc[:limit]

    # Also sweep w_content and w_style with the best decode config
    diffusion_configs = [
        (1.0, 4.0, "wc=1 ws=4"),
        (1.5, 5.0, "wc=1.5 ws=5"),
        (2.0, 5.0, "wc=2 ws=5"),
        (1.0, 3.0, "wc=1 ws=3"),
        (2.0, 6.0, "wc=2 ws=6"),
    ]
    
    decode_configs = [
        (4.5, True, 1.0, "ks=4.5 pw=1.0"),
        (4.5, True, 1.5, "ks=4.5 pw=1.5"),
        (4.5, True, 2.0, "ks=4.5 pw=2.0"),
        (5.0, True, 1.0, "ks=5.0 pw=1.0"),
        (5.0, True, 1.5, "ks=5.0 pw=1.5"),
        (5.0, True, 2.0, "ks=5.0 pw=2.0"),
        (3.5, True, 1.0, "ks=3.5 pw=1.0"),
        (3.5, True, 1.5, "ks=3.5 pw=1.5"),
    ]
    
    all_results = []
    
    for wc, ws, diff_label in diffusion_configs:
        # Generate samples for this diffusion config
        samples = []
        for idx, (_, r) in enumerate(df.iterrows()):
            xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
            zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
            content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
            z_t = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
            gen = diff.ddim_sample(model, content, z_t, steps=50, w_content=wc, w_style=ws)
            gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
            prof = load_target_profile(r["style_tgt"])
            if prof is None:
                prof = M.build_style_profile_from_bundles(
                    [data_io.load_roll_bundle(str(DATA_DIR / r["Y_path"]))]
                )
            samples.append((xb, zb, gen_roll, prof))
        
        # Test decode configs
        for ks, premap, pws, dec_label in decode_configs:
            recs = []
            for xb, zb, gen_roll, prof in samples:
                z_np = bundle_to_tensor(zb).numpy()
                x_combined = data_io.combined_roll_from_bundle(xb)
                bundle = decode_to_bundle(
                    gen_roll, xb["track_ids"], z_np,
                    x_drum=xb.get("drum"), target_profile=prof,
                    k_scale=ks, pitch_remap=premap,
                    pitch_weight_strength=pws
                )
                out_hists = M.compute_histograms(bundle)
                cp = M.content_preservation(x_combined, data_io.combined_roll_from_bundle(bundle))
                rec = {"CP": cp}
                for k in M.HIST_NAMES:
                    rec[k] = cosine(out_hists[k], prof[k])
                rec["SF"] = np.mean([rec[k] for k in M.HIST_NAMES])
                rec["HM"] = M.harmonic_mean(rec["CP"], rec["SF"])
                recs.append(rec)
            
            avg = {k: np.mean([r[k] for r in recs]) for k in recs[0]}
            label = f"{diff_label} | {dec_label}"
            all_results.append((label, avg))
            print(f"{label:35s}  CP={avg['CP']:.4f}  TP={avg['time_pitch']:.4f}  "
                  f"SF={avg['SF']:.4f}  HM={avg['HM']:.4f}")
    
    print("\n" + "="*80)
    all_results.sort(key=lambda x: x[1]["HM"], reverse=True)
    print("TOP 10 BY HM:")
    for label, avg in all_results[:10]:
        print(f"  {label:35s}  HM={avg['HM']:.4f}  CP={avg['CP']:.4f}  SF={avg['SF']:.4f}  TP={avg['time_pitch']:.4f}")

sweep()
