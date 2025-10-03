#!/usr/bin/env python3
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from utils.data import load_samples
from models.qrs_t_angle import VCGtoAngleGranular


if __name__ == "__main__":
    # Load samples: expected shape (N, 3, L)
    vcg = load_samples("samples")
    if not isinstance(vcg, np.ndarray) or vcg.ndim != 3 or vcg.shape[1] != 3:
        raise ValueError(f"Expected (N, 3, L), got {getattr(vcg, 'shape', None)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model + weights (leave loading like this)
    model = VCGtoAngleGranular().to(device)
    state_dict = torch.load("models/weights/qrs_t_angle.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # DataLoader
    x = torch.tensor(vcg, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x), batch_size=64, shuffle=False)

    print("\n=== Predictions (per sample) ===")
    idx_base = 0
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            out = model(batch)

            # Handle output shapes:
            # - either: angles only (tensor B x A)
            # - or: (angles, count_logits)
            if isinstance(out, (list, tuple)) and len(out) >= 1:
                angles_t = out[0]
                count_logits = out[1] if len(out) > 1 else None
            else:
                angles_t = out
                count_logits = None

            # Denormalize to degrees (always normalized per your note)
            angles_deg = angles_t.detach().cpu().numpy() * 180.0  # (B, A)

            if count_logits is not None:
                counts = count_logits.argmax(dim=1).detach().cpu().numpy().astype(int)
            else:
                # No count head => print all returned angles per sample
                counts = np.full((angles_deg.shape[0],), angles_deg.shape[1], dtype=int)

            # Print
            for i in range(angles_deg.shape[0]):
                k = int(counts[i])
                # Take the first k angles (if k exceeds width, clamp)
                k = max(0, min(k, angles_deg.shape[1]))
                selected = angles_deg[i, :k]
                pretty = ", ".join(f"{float(v):.2f}°" for v in selected.tolist())
                print(f"sample {idx_base + i:4d}: count={k:2d}  angles=[{pretty}]")

            idx_base += angles_deg.shape[0]

    print("\nDone.")
