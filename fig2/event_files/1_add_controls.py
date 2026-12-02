"""Fixation table of every participant with the SPoSE dimensions and the control predictors (step 1 of the
event files).

SPoSE dimensions of every fixation crop, mean gaze position and position of the fixation in the trial
(fixation metadata), and from the control table: GPN prediction error (c_dist), luminance and edge density
of the crop, pre- and post-saccadic fixation position, saccade amplitude and peak velocity.
dim_corr_prev, the similarity to the preceding fixation, is computed here: Pearson correlation between the
49 SPoSE dimension values of a fixation crop and those of the preceding row of the participant's table.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path

DATA_ROOT   = os.environ.get("PNV_DATA_ROOT", "data/derived")    # derived data written by these scripts
UNFOLD_ROOT = os.environ.get("PNV_UNFOLD_ROOT", "data/unfold")   # Unfold event_files/, betas/, results/, plots/

for sub in range(1, 6):
    dims_path = f"{DATA_ROOT}/dims_fixation_112/as0{sub}_predicted_dimensions.csv"
    meta_path = f"{DATA_ROOT}/fixation_112/meg_preprocessed/as0{sub}_meta.csv"
    ctrl_path = f"{DATA_ROOT}/dims_fixation_112_GPN/as0{sub}_predicted_dimensions.csv"   # control predictors per fixation crop

    out_dir = Path(f"{UNFOLD_ROOT}/event_files/dim_data_all_control")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"as0{sub}_predicted_dimensions.csv"

    # load
    dims = pd.read_csv(dims_path)
    meta = pd.read_csv(meta_path)
    ctrl = pd.read_csv(ctrl_path)

    # similarity between consecutive fixations: correlation of their SPoSE dimensions
    dim_cols = [f"Dim{i}" for i in range(1, 50)]
    X = dims[dim_cols].to_numpy(dtype=float)
    corr_prev = np.full(len(dims), np.nan, dtype=float)
    for i in range(1, len(dims)):
        a, b = X[i - 1], X[i]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 2:
            aa = a[m] - a[m].mean()
            bb = b[m] - b[m].mean()
            denom = np.sqrt((aa @ aa) * (bb @ bb))
            corr_prev[i] = (aa @ bb) / denom if denom > 0 else np.nan
    dims["dim_corr_prev"] = corr_prev

    # merge: inner join will drop any dims rows without a matching filename
    dims = dims.merge(
        meta[['filenames', 'mean_gx', 'mean_gy']],
        on='filenames',
        how='inner'
    )
    dims = dims.merge(
        ctrl[['filenames', 'start_gx', 'start_gy', 'end_gx', 'end_gy', 'amplitude', 'peak_velocity', 'c_dist', 'luminance', 'edge_density']],
        on='filenames',
        how='inner'
    )
    dims = dims.merge(
        meta[['filenames', 'fix_sequence']],
        on='filenames',
        how='inner'
    )

    # save
    dims.to_csv(out_path, index=False)
    print(f"saved eventfile as0{sub}")
