import os
import re
import glob

import numpy as np


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def load_samples(samples_dir="samples"):
    """Load all .npy samples shaped (3, L) and stack -> (N, 3, L)."""
    paths = sorted(glob.glob(os.path.join(samples_dir, "sample_*.npy")), key=natural_key)
    if not paths:
        raise FileNotFoundError(f"No .npy samples found in {samples_dir}")
    arrs = []
    for p in paths:
        x = np.load(p)
        if x.ndim != 2 or x.shape[0] != 3:
            raise ValueError(f"Sample {p} has shape {x.shape}, expected (3, L).")
        arrs.append(x)
    vcg = np.stack(arrs, axis=0)  # (N, 3, L)
    return vcg
