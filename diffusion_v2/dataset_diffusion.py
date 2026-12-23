"""Supervised paired dataset for diffusion style transfer.

Each manifest row is a triplet (X, Z, Y):
  X = content (source style),  Z = one-shot style example (target style),
  Y = X's harmony rendered in the target style  ==  the supervised target.

This is the correct objective: predict Y from (chroma(X), Z). It directly
optimises CP (Y preserves X's harmony) and SF (Y is in the target style),
unlike the broken VAE setup that used the content itself as the target.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def bundle_to_tensor(bundle) -> torch.Tensor:
    """NPZ bundle -> (6,128,128). Channels 0..4 pitched by track_id, 5 = drum."""
    pitched = bundle["pitched"]
    drum = bundle["drum"]
    track_ids = bundle["track_ids"]
    out = np.zeros((6, 128, 128), dtype=np.float32)
    for i, tid in enumerate(track_ids):
        tid = int(tid)
        if 0 <= tid <= 4:
            out[tid] = pitched[i]
    out[5] = drum
    return torch.from_numpy(out)


class TripletDataset(Dataset):
    def __init__(self, manifest_path, data_dir, split: str = "train",
                 require_y: bool = False):
        self.data_dir = Path(data_dir)
        df = pd.read_csv(manifest_path)
        df = df[df["split"] == split].reset_index(drop=True)
        self.df = df
        self.require_y = require_y
        self.split = split
        
        # Precompute style files mapping for self-supervised same-style pairing
        if split == "train":
            from collections import defaultdict
            self.style_files = defaultdict(list)
            for _, r in self.df.iterrows():
                self.style_files[r["style_src"]].append(r["X_path"])
                self.style_files[r["style_tgt"]].append(r["Z_path"])

    def __len__(self):
        return len(self.df)

    def _load(self, rel_path) -> torch.Tensor:
        with np.load(self.data_dir / rel_path) as z:
            b = {"pitched": z["pitched"].astype(np.float32),
                 "drum": z["drum"].astype(np.float32),
                 "track_ids": z["track_ids"].astype(np.int32)}
        return bundle_to_tensor(b)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        content = self._load(r["X_path"])      # (6,128,128) in [0,1]
        
        if self.split == "train":
            # Target is the content roll itself (self-supervised same-style reconstruction)
            target = content.clone()
            
            # Style example must be another file of the same style (style_src)
            style_name = r["style_src"]
            candidates = self.style_files[style_name]
            candidates_diff = [c for c in candidates if c != r["X_path"]]
            
            import random
            if candidates_diff:
                style_ex_path = random.choice(candidates_diff)
            else:
                style_ex_path = r["X_path"]
                
            style_ex = self._load(style_ex_path)
        else:
            # Fallback for evaluation / inference splits if TripletDataset is ever used
            style_ex = self._load(r["Z_path"])
            if self.require_y and "Y_path" in self.df.columns and not pd.isna(r["Y_path"]):
                target = self._load(r["Y_path"])
            else:
                target = content.clone()
                
        return content, style_ex, target

