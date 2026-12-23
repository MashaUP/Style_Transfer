"""Quick test of even higher pw values with the best diffusion configs."""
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
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12: return 0.0
    return float(np.dot(a, b) / (na * nb))

@torch.no_grad()
def test(limit=20):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["split"] == "val"].reset_index(drop=True).iloc[:limit]

    # Best 2 diffusion configs
    diff_cfgs = [(2.0, 6.0, "wc=2 ws=6"), (1.5, 5.0, "wc=1.5 ws=5")]
    pw_values = [2.0, 2.5, 3.0, 4.0, 5.0]
    ks_values = [4.5, 5.0]

    for wc, ws, dl in diff_cfgs:
        samples = []
        for _, r in df.iterrows():
            xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
            zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
            content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
            z_t = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
            gen = diff.ddim_sample(model, content, z_t, steps=50, w_content=wc, w_style=ws)
            gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
            prof = load_target_profile(r["style_tgt"])
            if prof is None:
                prof = M.build_style_profile_from_bundles(
                    [data_io.load_roll_bundle(str(DATA_DIR / r["Y_path"]))])
            samples.append((xb, zb, gen_roll, prof))

        for ks in ks_values:
            for pw in pw_values:
                recs = []
                for xb, zb, gen_roll, prof in samples:
                    z_np = bundle_to_tensor(zb).numpy()
                    x_combined = data_io.combined_roll_from_bundle(xb)
                    bundle = decode_to_bundle(gen_roll, xb["track_ids"], z_np,
                                              x_drum=xb.get("drum"), target_profile=prof,
                                              k_scale=ks, pitch_remap=True,
                                              pitch_weight_strength=pw)
                    out_hists = M.compute_histograms(bundle)
                    cp = M.content_preservation(x_combined, data_io.combined_roll_from_bundle(bundle))
                    rec = {"CP": cp}
                    for k in M.HIST_NAMES:
                        rec[k] = cosine(out_hists[k], prof[k])
                    rec["SF"] = np.mean([rec[k] for k in M.HIST_NAMES])
                    rec["HM"] = M.harmonic_mean(rec["CP"], rec["SF"])
                    recs.append(rec)
                avg = {k: np.mean([r[k] for r in recs]) for k in recs[0]}
                print(f"{dl} | ks={ks} pw={pw:.1f}  CP={avg['CP']:.4f} TP={avg['time_pitch']:.4f} "
                      f"SF={avg['SF']:.4f} HM={avg['HM']:.4f}")

test()
