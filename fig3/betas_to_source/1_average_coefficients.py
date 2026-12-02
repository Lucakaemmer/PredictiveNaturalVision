#!/usr/bin/env python
"""Sign-align the dimension betas to the intercept and average them within the two dimension groups, per
session (step 4 of the source pipeline).

All sessions of a participant are read. Sign alignment: for every dimension, Pearson's r between the beta
map of the dimension and the beta map of the intercept is computed (all source vertices x all time points
from -0.2 to 0.5 s of the low-pass filtered session averages). If r is negative, the betas of the dimension
are multiplied by -1 in all sessions of the participant. Then the 25 high-level ("semantic") and the 24
low-level ("visual") dimensions are averaged at every source vertex and time point of every session. The
intercept is kept as is.

Usage : python 1_average_coefficients.py [subject ...]      (default: all five participants; the
        participants are independent of each other and can be run in parallel)
Input : UNFOLD_ROOT/betas/betas_source/raw/betas_<sub><sess>.csv          (run_unfold_source.jl)
Output: UNFOLD_ROOT/results/results_source_flip/clusters_all/betas_<sub><sess>_clusters.csv
        UNFOLD_ROOT/results/results_source_flip/sign_table_<sub>.csv      (subject, dimension, r_intercept, sign)
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from mne.filter import filter_data

UNFOLD_ROOT = os.environ.get("PNV_UNFOLD_ROOT", "data/unfold")  # Unfold event_files/, betas/, results/, plots/

subjects  = sys.argv[1:] or ["as01", "as02", "as03", "as04", "as05"]
sessions  = list("abcdefghij")

version = "source"
base_dir  = Path(f"{UNFOLD_ROOT}/betas/betas_{version}/raw")
out_dir   = Path(f"{UNFOLD_ROOT}/results/results_{version}_flip/clusters_all")
out_dir.mkdir(parents=True, exist_ok=True)

# Low-level (perceptual) and high-level (conceptual) dimensions, as in Fig. 2B of the paper (0-based)
cluster_visual = [10, 14, 16, 19, 22, 29, 30, 31, 32, 33, 41, 46, 5, 6, 8,
                  11, 17, 21, 25, 28, 35, 37, 20, 48]
cluster_semantic = [0, 1, 2, 3, 4, 7, 9, 12, 13, 15, 18, 38, 23, 24, 26,
                    27, 34, 36, 39, 40, 42, 43, 44, 45, 47]

coef_names = ["(Intercept)"] + [f"Dim{i+1}" for i in range(49)]


def read_betas(path):
    """Betas of one session as an array (coefficient x vertex x time), coefficients ordered as coef_names."""
    df = pd.read_csv(path, usecols=["channel", "coefname", "estimate", "time"],
                     dtype={"channel": np.int32, "coefname": "category", "estimate": np.float64, "time": np.float64})
    df = df[df["coefname"].isin(coef_names)]
    channels = np.sort(df["channel"].unique())
    times = np.sort(df["time"].unique())

    betas = np.full((len(coef_names), len(channels), len(times)), np.nan)
    i_coef = pd.Categorical(df["coefname"], categories=coef_names).codes
    i_chan = np.searchsorted(channels, df["channel"].to_numpy())
    i_time = np.searchsorted(times, df["time"].to_numpy())
    betas[i_coef, i_chan, i_time] = df["estimate"].to_numpy()
    assert not np.isnan(betas).any(), f"{path}: table is incomplete"
    return betas, channels, times


def to_table(betas, channels, times, name):
    """Array (vertex x time) -> long table in the format of the Unfold output."""
    return pd.DataFrame({
        "channel": np.repeat(channels, len(times)),
        "coefname": name,
        "estimate": betas.ravel(),
        "eventname": 1,
        "time": np.tile(times, len(channels)),
    })


for sub in tqdm(subjects, desc="subjects"):
    session_betas = []
    for sess in sessions:
        betas, channels, times = read_betas(base_dir / f"betas_{sub}{sess}.csv")
        session_betas.append(betas)

    # --- sign alignment to the intercept (same signs for all sessions of the participant) ---
    mean_betas = sum(session_betas) / len(session_betas)
    sfreq = 1.0 / (times[1] - times[0])
    mean_betas = filter_data(mean_betas, sfreq, l_freq=None, h_freq=50., method="iir",
                             iir_params=dict(order=4, ftype="butter"), phase="forward", verbose=False)
    window = (times >= -0.2) & (times <= 0.5)
    int_map = mean_betas[0][:, window].ravel()

    sign = np.ones(49)
    sign_rows = []
    for dim in range(49):
        r = np.corrcoef(mean_betas[dim + 1][:, window].ravel(), int_map)[0, 1]
        if r < 0:
            sign[dim] = -1
        sign_rows.append({"subject": sub, "dimension": dim, "r_intercept": r, "sign": int(sign[dim])})
    pd.DataFrame(sign_rows).to_csv(out_dir.parent / f"sign_table_{sub}.csv", index=False)
    del mean_betas

    # --- clusters per session ---
    for sess, betas in zip(sessions, session_betas):
        dims = betas[1:] * sign[:, None, None]

        out_parts = []

        # keep intercept as is
        out_parts.append(to_table(betas[0], channels, times, "(Intercept)"))

        out_parts.append(to_table(dims[cluster_semantic].mean(axis=0), channels, times, "semantic"))
        out_parts.append(to_table(dims[cluster_visual].mean(axis=0), channels, times, "visual"))

        out_df = pd.concat(out_parts, ignore_index=True)
        out_path = out_dir / f"betas_{sub}{sess}_clusters.csv"
        out_df.to_csv(out_path, index=False)
