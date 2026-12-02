#!/usr/bin/env python
"""ROI time courses of the two dimension groups with significance bars (Fig 3B).

The polarity of a source-level trace is arbitrary. For display, every trace is aligned to the intercept of
the same region: the intercept trace is oriented so that its largest deflection is positive, and a trace
that correlates negatively with it is multiplied by -1.

Input : DATA_ROOT/source_space_betas_beam/fixation/statspca/stats_lmm_{semantic,visual,(Intercept)}.csv   (test_rois.py)
Output: DATA_ROOT/source_space_betas_beam/fixation/statspca/plots/lmm/<region>.png
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

method = "lmm"
flip = "pca"
version = "fixation"
stats_dir = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/stats{flip}")
f_sem = stats_dir / f"stats_{method}_semantic.csv"
f_vis = stats_dir / f"stats_{method}_visual.csv"
f_int = stats_dir / f"stats_{method}_(Intercept).csv"

out_dir = stats_dir / "plots" / method
out_dir.mkdir(parents=True, exist_ok=True)

# colors
COL_SEM = "#005A9C"
COL_VIS = "#B14A00"

df_sem = pd.read_csv(f_sem)
df_vis = pd.read_csv(f_vis)
df_int = pd.read_csv(f_int)

# ROIs present in both
rois = sorted(set(df_sem["roi"]).intersection(df_vis["roi"]))

for roi in rois:
    sem = df_sem[df_sem["roi"] == roi].sort_values("time")
    vis = df_vis[df_vis["roi"] == roi].sort_values("time")

    t = sem["time"].values
    y_sem = sem["mean"].values
    y_vis = vis["mean"].values

    # NEW: standard errors
    se_sem = sem["se"].values
    se_vis = vis["se"].values

    # sign alignment to the intercept of the region (display only, the tests are two-sided)
    y_int = df_int[df_int["roi"] == roi].sort_values("time")["mean"].values
    if y_int[np.argmax(np.abs(y_int))] < 0:
        y_int = -y_int
    if np.corrcoef(y_sem, y_int)[0, 1] < 0:
        y_sem *= -1
    if np.corrcoef(y_vis, y_int)[0, 1] < 0:
        y_vis *= -1

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_ylim(-0.0015, 0.0040)

    ax.axhline(0, color="k", linewidth=0.5)
    ax.plot(t, y_sem, color=COL_SEM, label="Semantic")
    ax.plot(t, y_vis, color=COL_VIS, label="Visual")

    # NEW: light SE shading
    ax.fill_between(
        t, y_sem - se_sem, y_sem + se_sem,
        color=COL_SEM, alpha=0.2, linewidth=0
    )
    ax.fill_between(
        t, y_vis - se_vis, y_vis + se_vis,
        color=COL_VIS, alpha=0.2, linewidth=0
    )

    # significance (BH-corrected)
    sig_sem = sem["pval_fdr"].values < 0.05
    sig_vis = vis["pval_fdr"].values < 0.05

    # significance bars at top
    y_min, y_max = ax.get_ylim()
    dh = 0.01 * (y_max - y_min)

    # semantic: top stripe
    ax.fill_between(
        t, y_max - dh, y_max,
        where=sig_sem,
        color=COL_SEM,
        alpha=1,
        linewidth=0,
    )

    # visual: stripe just below
    ax.fill_between(
        t, y_max - 2 * dh, y_max - dh,
        where=sig_vis,
        color=COL_VIS,
        alpha=0.5,
        linewidth=0,
    )

    ax.set_ylim(y_min, y_max)  # keep original y-range before manual override
    ax.set_title(roi)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean Unfold Activation")
    ax.axvline(0, color='black', linestyle='--', linewidth=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    fname = roi.replace("/", "_") + ".png"
    fig.savefig(out_dir / fname, dpi=300)
    plt.close(fig)
