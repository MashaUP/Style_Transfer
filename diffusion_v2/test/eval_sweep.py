"""Evaluate the corrected diffusion checkpoint with a hyperparameter sweep.

Sweeps over (w_content, w_style, k_scale) to find the best HM configuration.
"""
import os, sys, time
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

# --- Setup ---
DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"
CKPT_PATH = Path("checkpoints/diffusion_local_corrected.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Load checkpoint
ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
args = ckpt["args"]
print(f"Checkpoint epoch={ckpt['epoch']}, val_hm={ckpt.get('val_hm', '?')}")
print(f"Model args: {args}")

model = StyleTransferDiffusion(base=args["base"], style_dim=args["style_dim"]).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()
diff = GaussianDiffusion(timesteps=args["timesteps"], device=DEVICE)


def load_target_profile(style_tgt):
    p = STYLE_PROFILES_DIR / f"{style_tgt}.npz"
    if p.exists():
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    return None


@torch.no_grad()
def evaluate(w_content, w_style, k_scale, eval_steps=50, limit=None):
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["split"] == "val"].reset_index(drop=True)
    if len(df) == 0:
        return 0.0, 0.0, 0.0
    if limit is not None:
        df = df.iloc[:limit]

    per = []
    for _, r in df.iterrows():
        xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
        zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)

        gen = diff.ddim_sample(
            model, content, z_t,
            steps=eval_steps,
            w_content=w_content,
            w_style=w_style,
        )
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()

        prof = load_target_profile(r["style_tgt"])
        if prof is None:
            prof = M.build_style_profile_from_bundles(
                [data_io.load_roll_bundle(str(DATA_DIR / r["Y_path"]))]
            )

        bundle = decode_to_bundle(
            gen_roll, xb["track_ids"],
            bundle_to_tensor(zb).numpy(),
            x_drum=xb.get("drum"),
            target_profile=prof,
            k_scale=k_scale,
        )
        per.append(
            M.score_item(data_io.combined_roll_from_bundle(xb), bundle, prof)
        )

    cp = float(np.mean([d["CP"] for d in per]))
    sf = float(np.mean([d["SF"] for d in per]))
    hm = float(np.mean([d["score"] for d in per]))
    return cp, sf, hm


# --- Sweep ---
configs = [
    # (w_content, w_style, k_scale)
    (1.0, 3.0, 3.0),
    (1.0, 4.0, 3.0),
    (1.0, 4.0, 4.0),
    (1.0, 4.0, 4.5),
    (1.0, 4.0, 5.0),
    (1.0, 5.0, 4.0),
    (1.0, 5.0, 4.5),
    (1.0, 5.0, 5.0),
    (1.5, 4.0, 4.0),
    (1.5, 4.0, 4.5),
    (1.5, 5.0, 4.5),
    (2.0, 4.0, 4.0),
    (2.0, 4.0, 4.5),
    (2.0, 5.0, 4.5),
    (0.5, 5.0, 4.5),
    (0.5, 6.0, 5.0),
]

LIMIT = 20  # number of val samples per config
EVAL_STEPS = 50

print(f"\n{'='*70}")
print(f"Sweep: {len(configs)} configs x {LIMIT} samples, {EVAL_STEPS} DDIM steps")
print(f"{'='*70}\n")

results = []
best_hm = -1.0
best_cfg = None

for i, (wc, ws, ks) in enumerate(configs):
    t0 = time.time()
    cp, sf, hm = evaluate(wc, ws, ks, eval_steps=EVAL_STEPS, limit=LIMIT)
    elapsed = time.time() - t0
    tag = " *** BEST ***" if hm > best_hm else ""
    print(f"[{i+1:02d}/{len(configs)}] wc={wc:.1f} ws={ws:.1f} ks={ks:.1f}  "
          f"CP={cp:.4f}  SF={sf:.4f}  HM={hm:.4f}  ({elapsed:.0f}s){tag}")
    results.append({"wc": wc, "ws": ws, "ks": ks, "CP": cp, "SF": sf, "HM": hm})
    if hm > best_hm:
        best_hm = hm
        best_cfg = (wc, ws, ks)

print(f"\n{'='*70}")
print(f"BEST: wc={best_cfg[0]:.1f} ws={best_cfg[1]:.1f} ks={best_cfg[2]:.1f}  HM={best_hm:.4f}")
print(f"{'='*70}")

# Save results
rdf = pd.DataFrame(results).sort_values("HM", ascending=False)
rdf.to_csv("sweep_results.csv", index=False)
print("\nAll results saved to sweep_results.csv")
print(rdf.to_string(index=False))
