#!/usr/bin/env python
"""Morph the per-session source estimates to fsaverage (step 6 of the source pipeline).

Input : DATA_ROOT/source_space_betas_beam/fixation/cluster_all/<sub><sess>/<coef>-{lh,rh}.stc
        FreeSurfer reconstructions of the participants and fsaverage in AVS_ROOT/rawdir
Output: DATA_ROOT/source_space_betas_beam/fixation/cluster_all_fs/<sub><sess>/<coef>-{lh,rh}.stc
        and the average over all sessions as cluster_all_fs/<coef>-{lh,rh}.stc
"""

import os
import mne
from pathlib import Path

AVS_ROOT  = os.environ.get("PNV_AVS_ROOT", "data/avs")        # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

# -------- config --------
subjects     = ["as01", "as02", "as03", "as04", "as05"]
sessions     = list("abcdefghij")
subjects_dir = f"{AVS_ROOT}/rawdir"   # adjust if different
fsaverage    = "fsaverage"

version      = "fixation"
level        = "cluster_all"
base_dir = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/{level}")
out_dir  = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/{level}_fs")
out_dir.mkdir(parents=True, exist_ok=True)

# infer available coefficients from first subject
example = "as01a"
coef_bases = sorted({f.name[:-7] for f in (base_dir / example).glob("*-lh.stc")})
print("Coefficients:", coef_bases)

for coef in coef_bases:
    stc_sum = None
    n = 0
    morphs = {}  # cache morph per subject (optional but much faster)

    for sub in subjects:
        for sess in sessions:
            in_base = base_dir / f"{sub}{sess}" / coef
            stc = mne.read_source_estimate(str(in_base))

            morph = morphs.get(sub)
            if morph is None:
                morph = mne.compute_source_morph(
                    stc, subject_from=sub, subject_to=fsaverage, subjects_dir=subjects_dir
                )
                morphs[sub] = morph

            stc_fs = morph.apply(stc)

            if stc_sum is None:
                stc_sum = stc_fs.copy()
            else:
                stc_sum.data += stc_fs.data
            n += 1

            out = out_dir / f"{sub}{sess}"
            out.mkdir(parents=True, exist_ok=True)
            stc_fs.save(str(out / coef), overwrite=True)

    # average across sessions in fsaverage space
    stc_avg = stc_sum
    stc_avg.data /= n
    stc_avg.subject = fsaverage
    stc_avg.save(str(out_dir / coef))
    print(f"Saved average for {coef}")

