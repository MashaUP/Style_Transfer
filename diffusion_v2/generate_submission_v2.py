import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Ensure utility and local dirs are in path
sys.path.insert(0, str(Path("..").resolve()))
sys.path.insert(0, str(Path(".").resolve()))

from utility import pianoroll as pr
from utility import submission as sub
from utility import data as data_io
from diffusion import StyleTransferDiffusion, GaussianDiffusion, roll_to_model, model_to_roll
from dataset_diffusion import bundle_to_tensor
from decode import decode_to_bundle

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = Path("../data")
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STYLE_PROFILES_DIR = DATA_DIR / "style_profiles"
CKPT_PATH = Path("checkpoints/diffusion_local_corrected.pt")
OUTPUT_PATH = Path("../outputs/submission.csv")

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
    print("Model loaded successfully.")

    # Load manifest and filter for test splits
    df = pd.read_csv(MANIFEST_PATH)
    test_df = df[df["split"].isin(["test", "test_public", "test_hidden"])].reset_index(drop=True)
    if len(test_df) == 0:
        test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Total test items to predict: {len(test_df)}")

    # Optimal parameters found in sweep:
    # cw=0.6, tw=0.6, ks=4.0, pws=0.0, bdr=True
    CW = 0.6
    TW = 0.6
    KS = 4.0
    PWS = 0.0
    BDR = True
    SUBMIT_STEPS = 50
    W_CONTENT = 1.5
    W_STYLE = 5.0

    print(f"Using configuration:")
    print(f"  w_content: {W_CONTENT} | w_style: {W_STYLE}")
    print(f"  chroma_weight (cw): {CW}")
    print(f"  tp_weight (tw): {TW}")
    print(f"  k_scale (ks): {KS}")
    print(f"  pitch_weight_strength (pws): {PWS}")
    print(f"  beat_dependent_remap (bdr): {BDR}")
    print(f"  steps: {SUBMIT_STEPS}")

    all_rows = []
    t_start = time.time()
    
    for idx, r in tqdm(test_df.iterrows(), total=len(test_df)):
        xb = data_io.load_roll_bundle(str(DATA_DIR / r["X_path"]))
        zb = data_io.load_roll_bundle(str(DATA_DIR / r["Z_path"]))
        content = roll_to_model(bundle_to_tensor(xb)).unsqueeze(0).to(DEVICE)
        z_t = roll_to_model(bundle_to_tensor(zb)).unsqueeze(0).to(DEVICE)
        
        # DDIM Sampling
        gen = diff.ddim_sample(model, content, z_t, steps=SUBMIT_STEPS, w_content=W_CONTENT, w_style=W_STYLE)
        gen_roll = model_to_roll(gen).squeeze(0).cpu().numpy()
        
        # Load style profile
        prof_path = STYLE_PROFILES_DIR / f"{r['style_tgt']}.npz"
        if prof_path.exists():
            with np.load(prof_path) as z_file:
                prof = {k: z_file[k] for k in z_file.files}
        else:
            prof = None
            
        # Decode using optimal parameters
        bundle = decode_to_bundle(
            gen_roll, xb["track_ids"], bundle_to_tensor(zb).numpy(),
            x_drum=xb.get("drum"), target_profile=prof,
            k_scale=KS, pitch_remap=True,
            pitch_weight_strength=PWS,
            chroma_weight=CW, tp_weight=TW,
            x_roll_for_chroma=xb.get("pitched"),
            beat_dependent_remap=BDR
        )
        
        # Convert to rows and serialize
        item_rows = list(sub.bundle_to_rows(r["item_id"], bundle))
        all_rows.append({
            "ID": str(r["item_id"]),
            "notes": sub.encode_notes(item_rows)
        })

    print(f"\nInference complete in {time.time() - t_start:.1f}s.")
    
    # Save to submission CSV
    out_df = pd.DataFrame(all_rows, columns=list(sub.SUBMISSION_COLUMNS))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved submission CSV to {OUTPUT_PATH}")

    # Validate submission file
    print("Validating submission file...")
    per_note = sub.validate_submission(str(OUTPUT_PATH), required_item_ids=test_df["item_id"].tolist())
    print(f"[SUCCESS] Submission validated successfully! {len(per_note)} notes generated across {len(out_df)} test items.")

if __name__ == "__main__":
    main()
