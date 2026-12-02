#!/usr/bin/env python
"""Average the morphed source estimates over all participants and sessions (input of the cortical maps, Fig 3A).

Input : DATA_ROOT/source_space_betas_beam/fixation/cluster_all_fs/<sub><sess>/<coef>-{lh,rh}.stc
Output: DATA_ROOT/source_space_betas_beam/fixation/cluster_all_fs/average/<coef>-{lh,rh}.stc
"""

import os
from pathlib import Path
import mne

DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

# -------- CONFIG --------
subjects = ["as01", "as02", "as03", "as04", "as05"]
sessions = list("abcdefghij")

version      = "fixation"
base_dir = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/cluster_all_fs")
out_dir = base_dir / "average"
out_dir.mkdir(exist_ok=True, parents=True)

# -------- LOAD & AVERAGE --------

def average_stcs(coef_name):
    stcs = []
    for sub in subjects:
        for sess in sessions:
            fname = base_dir / f"{sub}{sess}" / coef_name
            stcs.append(mne.read_source_estimate(str(fname)))

    stc_avg = stcs[0].copy()
    for stc in stcs[1:]:
        stc_avg += stc
    stc_avg /= len(stcs)

    # -------- SAVE --------
    stc_avg.save(out_dir / coef_name)

average_stcs("semantic")
average_stcs("visual")
average_stcs("(Intercept)")
