"""Diagnose SF bottleneck: break down cosine per histogram, test Z-drums."""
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
def diagnose(limit=20):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["split"] == "val"].reset_index(drop=True).iloc[:limit]

    wc, ws, ks = 1.5, 5.0, 4.5
    
    records_xdrum = []  # using X's drums
    records_zdrum = []  # using Z's drums
    
    for idx, (_, r) in enumerate(df.iterrows()):
        xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
        zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
        z_np = bundle_to_tensor(zb).numpy()

        gen = diff.ddim_sample(model, content, z_t, steps=50, w_content=wc, w_style=ws)
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()

        prof = load_target_profile(r["style_tgt"])
        if prof is None:
            prof = M.build_style_profile_from_bundles(
                [data_io.load_roll_bundle(str(DATA_DIR / r["Y_path"]))]
            )

        x_combined = data_io.combined_roll_from_bundle(xb)

        # --- Test 1: X's drums ---
        bundle_x = decode_to_bundle(gen_roll, xb["track_ids"], z_np,
                                     x_drum=xb.get("drum"), target_profile=prof, k_scale=ks)
        out_hists_x = M.compute_histograms(bundle_x)
        cp_x = M.content_preservation(x_combined, data_io.combined_roll_from_bundle(bundle_x))
        rec_x = {"CP": cp_x}
        for k in M.HIST_NAMES:
            rec_x[k] = cosine(out_hists_x[k], prof[k])
        rec_x["SF"] = np.mean([rec_x[k] for k in M.HIST_NAMES])
        rec_x["HM"] = M.harmonic_mean(rec_x["CP"], rec_x["SF"])
        records_xdrum.append(rec_x)

        # --- Test 2: Z's drums ---
        bundle_z = decode_to_bundle(gen_roll, xb["track_ids"], z_np,
                                     x_drum=zb.get("drum"), target_profile=prof, k_scale=ks)
        out_hists_z = M.compute_histograms(bundle_z)
        cp_z = M.content_preservation(x_combined, data_io.combined_roll_from_bundle(bundle_z))
        rec_z = {"CP": cp_z}
        for k in M.HIST_NAMES:
            rec_z[k] = cosine(out_hists_z[k], prof[k])
        rec_z["SF"] = np.mean([rec_z[k] for k in M.HIST_NAMES])
        rec_z["HM"] = M.harmonic_mean(rec_z["CP"], rec_z["SF"])
        records_zdrum.append(rec_z)
        
        print(f"[{idx+1:02d}] X-drum: CP={rec_x['CP']:.3f} SF={rec_x['SF']:.3f} HM={rec_x['HM']:.3f}  |  "
              f"Z-drum: CP={rec_z['CP']:.3f} SF={rec_z['SF']:.3f} HM={rec_z['HM']:.3f}")

    print("\n" + "="*80)
    print("AVERAGES with X's drums:")
    for k in ["CP"] + list(M.HIST_NAMES) + ["SF", "HM"]:
        print(f"  {k:20s}: {np.mean([r[k] for r in records_xdrum]):.4f}")
    
    print("\nAVERAGES with Z's drums:")
    for k in ["CP"] + list(M.HIST_NAMES) + ["SF", "HM"]:
        print(f"  {k:20s}: {np.mean([r[k] for r in records_zdrum]):.4f}")

diagnose()
