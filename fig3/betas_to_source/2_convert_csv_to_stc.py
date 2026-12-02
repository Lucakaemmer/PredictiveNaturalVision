#!/usr/bin/env python
"""Turn the per-session group-mean betas into source estimates in each participant's own source space
(step 5 of the source pipeline).

Input : UNFOLD_ROOT/results/results_source_flip/clusters_all/betas_<sub><sess>_clusters.csv
        DATA_ROOT/source_space_raw_beam/<sub>a-{lh,rh}.stc   (only read for the vertex numbers)
Output: DATA_ROOT/source_space_betas_beam/fixation/cluster_all/<sub><sess>/<coef>-{lh,rh}.stc
        with <coef> = (Intercept), semantic, visual
"""

import os
import mne
import numpy as np
import pandas as pd
from pathlib import Path

DATA_ROOT   = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts
UNFOLD_ROOT = os.environ.get("PNV_UNFOLD_ROOT", "data/unfold")  # Unfold event_files/, betas/, results/, plots/

# -------- config --------
subjects      = ["as01", "as02", "as03", "as04", "as05"] # 
sessions     = list("abcdefghij")

version      = "fixation"
level        = "cluster_all"

stc_raw_base  = Path(f"{DATA_ROOT}/source_space_raw_beam")

coef_dir      = Path(f"{UNFOLD_ROOT}/results/results_source_flip/clusters_all")

out_root      = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/{level}")

# ------------------------
for sub in subjects:
    # 1) template STC: defines vertex order + subject
    template = mne.read_source_estimate(f"{stc_raw_base}/{sub}a")
    n_vert   = template.data.shape[0]

    for sess in sessions:
        print(f"\n=== {sub}{sess} ===")

        # 2) read coeftable CSV from Unfold
        csv_path = coef_dir / f"betas_{sub}{sess}_clusters.csv"
        df = pd.read_csv(csv_path)

        for coef in df["coefname"].unique():
            df_c = df[df["coefname"] == coef]

            # 3) channel x time matrix of betas
            piv = df_c.pivot(index="channel", columns="time", values="estimate")
            piv = piv.sort_index(axis=0).sort_index(axis=1)     # channels, times

            betas = piv.to_numpy()
            if betas.shape[0] != n_vert:
                raise RuntimeError(
                    f"{sub}{sess} {coef}: n_channels({betas.shape[0]}) != n_vertices({n_vert})"
                )

            times = np.asarray(piv.columns, dtype=float)
            tmin  = float(times[0])
            tstep = float(np.diff(times).mean()) if len(times) > 1 else 1.0

            # 4) build SourceEstimate with correct vertices / subject
            stc_coef = mne.SourceEstimate(
                data=betas,
                vertices=template.vertices,
                tmin=tmin,
                tstep=tstep,
                subject=template.subject,
            )

            # 5) save
            out_dir = Path(f"{out_root}/{sub}{sess}")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_base = f"{out_dir}/{coef}"

            stc_coef.save(str(out_base))
            print(f"  saved {coef} -> {out_base}-lh.stc / -rh.stc")
