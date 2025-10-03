import os
import random
import numpy as np
from tqdm import tqdm
from scipy.stats import mode

import torch
from torch.utils.data import TensorDataset, DataLoader

from models.segmentation import UNet_3Plus
from utils.postprocessing import defragment_prediction

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

from utils.data import load_samples

def plot_vcg_with_predictions(
    vcg,
    voted_preds,
    out_dir="plots/vcg_annotation",
    num_samples=10,
    lead_names=("X", "Y", "Z"),
    class_mapping=None,
    seed=None,
):
    """
    Overlay plots of VCG leads with the predicted class mask (voted across leads).
    vcg: (N, 3, L), voted_preds: (N, L)
    """
    if vcg.ndim != 3 or vcg.shape[1] != 3:
        raise ValueError(f"`vcg` must be shaped (N, 3, L). Got {vcg.shape}.")
    if voted_preds.ndim != 2:
        raise ValueError(f"`voted_preds` must be shaped (N, L). Got {voted_preds.shape}.")

    n = min(vcg.shape[0], voted_preds.shape[0])
    if n == 0:
        raise ValueError("No samples to plot.")
    vcg = vcg[:n]
    voted_preds = voted_preds[:n]

    colors = ["tab:blue", "tab:red", "tab:pink", "tab:cyan"]  # 0/bg, 1/2/3 classes
    cmap = mcolors.ListedColormap(colors)
    bounds = [0, 1, 2, 3, 4]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    if class_mapping is None:
        class_mapping = {1: "Class 1", 2: "Class 2", 3: "Class 3"}

    class_colors = {1: colors[1], 2: colors[2], 3: colors[3]}
    legend_patches = [
        mpatches.Patch(color=class_colors[cid], label=label)
        for cid, label in class_mapping.items()
        if isinstance(cid, int) and cid != 0 and cid in class_colors
    ]

    rng = random.Random(seed)
    avail = vcg.shape[0]
    num_samples = min(num_samples, avail)
    sample_indices = rng.sample(range(avail), num_samples)

    os.makedirs(out_dir, exist_ok=True)
    L = vcg.shape[-1]

    for sample_idx in sample_indices:
        fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 6), sharex=True)

        for i in range(3):
            ax = axes[i]
            signal = vcg[sample_idx, i]
            pred = voted_preds[sample_idx]

            ax.plot(signal, linewidth=1, zorder=2)
            ax.set_ylabel(f"Lead {lead_names[i]}")
            ax.set_title(f"Lead {lead_names[i]} with Prediction Mask")

            ymin, ymax = ax.get_ylim()
            ax.imshow(
                pred[None, :],
                aspect="auto",
                cmap=cmap,
                norm=norm,
                extent=[0, L, ymin, ymax],
                alpha=0.3,
                zorder=1,
            )

        axes[-1].legend(
            handles=legend_patches,
            loc="upper right",
            bbox_to_anchor=(1.12, 1.0),
            title="Predicted Class",
        )
        axes[-1].set_xlabel("Time")
        plt.tight_layout()

        plot_path = os.path.join(out_dir, f"vcg_sample_{sample_idx}.png")
        print(f"plot saved at {plot_path}")
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)


def main():
    # ---- Load samples ----
    vcg = load_samples("samples")
    N, C, L = vcg.shape
    if C != 3:
        raise ValueError(f"Expected 3 leads, got {C}")

    # ---- Build & load model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet_3Plus(in_channels=1, n_classes=4)
    state = torch.load("models/weights/segmentation.pt",map_location=device,)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"Warning - missing keys: {missing}")
        print(f"Warning - unexpected keys: {unexpected}")
    model.to(device)
    model.eval()

    # ---- Prepare batched inputs: (N,3,L) -> (N*3,1,L) ----
    unrolled = vcg.reshape(-1, L)
    input_tensor = torch.tensor(unrolled, dtype=torch.float32).unsqueeze(1)  # (N*3,1,L)
    loader = DataLoader(TensorDataset(input_tensor), batch_size=96)

    # ---- Inference + postprocessing ----
    all_preds_defrag = []
    with torch.no_grad():
        for (x,) in tqdm(loader, total=len(loader), desc="Predicting"):
            x = x.to(device)
            logits = model(x)                   # (B, n_classes, L)
            preds = torch.argmax(logits, 1)     # (B, L)
            defrag = [defragment_prediction(p.cpu().numpy()) for p in preds]
            all_preds_defrag.append(np.stack(defrag, axis=0))

    flat_preds = np.concatenate(all_preds_defrag, axis=0).astype(np.int32)  # (N*3, L)
    per_lead_preds = flat_preds.reshape(N, 3, L)                            # (N,3,L)

    # ---- Vote -> (N, L) ----
    voted = []
    for i in range(N):
        m, _ = mode(per_lead_preds[i], axis=0, keepdims=False)
        voted.append(m)
    voted = np.stack(voted, axis=0)  # (N, L), int

    # ---- Plot ----
    plot_vcg_with_predictions(
        vcg=vcg,
        voted_preds=voted,
        out_dir="plots",
        num_samples=min(10, N),
        lead_names=("X", "Y", "Z"),
        class_mapping=None,
        seed=42,
    )

if __name__ == "__main__":
    main()
