#!/usr/bin/env python
"""ROI statistics for the source-space betas (step 7 of the source pipeline, Fig 3B).

For one coefficient (argument: visual, semantic or "(Intercept)"), low-pass filters every session's morphed
source estimate (50 Hz, causal), extracts the label time courses (pca_flip) of the regions of interest,
averages the two hemispheres, and tests at every time point whether the mean differs from zero (mixed model
with a random intercept per participant, maximum likelihood; Benjamini-Hochberg correction over time
within each region).

Usage : python test_rois.py [visual|semantic|"(Intercept)"]   (run once per coefficient; the intercept is
        only used by plot_rois.py to orient the plotted traces)
Input : DATA_ROOT/source_space_betas_beam/fixation/cluster_all_fs/<sub><sess>/<coef>-{lh,rh}.stc
        fsaverage in AVS_ROOT/rawdir with the annotations 'custom', 'HCPMMP1' and 'HCPMMP1_combined'
Output: DATA_ROOT/source_space_betas_beam/fixation/statspca/stats_lmm_<coef>.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import mne
from mne.filter import filter_data
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests

AVS_ROOT  = os.environ.get("PNV_AVS_ROOT", "data/avs")        # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

# ---------- CONFIG ----------
subjects      = ["as01", "as02", "as03", "as04", "as05"]
sessions      = list("abcdefghij")
roi_bases = [
    'ventral', "early", "H",
    "Dorsal Stream Visual Cortex",
    "Lateral Temporal Cortex",
    "Medial Temporal Cortex",
    "Primary Visual Cortex (V1)",
    "Superior Parietal Cortex",
    "Ventral Stream Visual Cortex",
]

coef          = sys.argv[1] if len(sys.argv) > 1 else "visual"   # "visual" or "semantic"
method        = "lmm"
version       = "fixation"
tmin, tmax    = -0.2, 0.5
sfreq         = 500.0

base_dir      = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/cluster_all_fs")
subjects_dir  = f"{AVS_ROOT}/rawdir"
fs_subject    = "fsaverage"
parc          = "HCPMMP1_combined"
flip_mode     = "pca"  # -> mode="pca_flip"


# ---------- ROI HELPERS (same logic as your functions) ----------
def _import_labels(parc, roi_bases):
    labels = []
    for base in roi_bases:
        if base in ["early", "ventral", "parietal", "lateral"]:
            all_labels = mne.read_labels_from_annot(fs_subject, parc='custom', subjects_dir=subjects_dir)
        elif base in ["H"]:
            all_labels = mne.read_labels_from_annot(fs_subject, parc='HCPMMP1', subjects_dir=subjects_dir)
        else:
            all_labels = mne.read_labels_from_annot(fs_subject, parc=parc, subjects_dir=subjects_dir)
        labels.extend([lab for lab in all_labels if f'{base}-lh' in lab.name or f'{base}-rh' in lab.name or lab.name.startswith(f'L_{base}') or lab.name.startswith(f'R_{base}')])
    return labels

    


# pre-load labels and src once
labels = _import_labels(parc, roi_bases)
label_names = [lab.name for lab in labels]
src_fname = Path(subjects_dir) / fs_subject / "bem" / f"{fs_subject}-ico-5-src.fif"
src = mne.read_source_spaces(str(src_fname))

# indices for each (roi_base, hemi)
roi_indices = {}
for base in roi_bases:
    for hemi in ("L", "R"):
        if hemi == "L":
            idx = [i for i, lab in enumerate(labels) if f'{base}-lh' in lab.name or lab.name.startswith(f'L_{base}')]
            if idx:
                roi_indices[(base, hemi)] = np.array(idx, int)
        if hemi == "R":
            idx = [i for i, lab in enumerate(labels) if f'{base}-rh' in lab.name or lab.name.startswith(f'R_{base}')]
            if idx:
                roi_indices[(base, hemi)] = np.array(idx, int)

print(roi_bases)
print(roi_indices)


# ---------- 1) LOAD ALL STCs, EXTRACT ROI TIMECOURSES ----------
runs = []  # (subject, session) in order
roi_data = {base: {"L": [], "R": []} for base in roi_bases}
times_ms = None

for sub in subjects:
    for sess in sessions:
        runs.append((sub, sess))

        stc_path = base_dir / f"{sub}{sess}" / coef
        stc = mne.read_source_estimate(str(stc_path))
        # low-pass filter the whole estimated time course (fourth-order Butterworth, applied once in the
        # forward direction, i.e. causal), then keep the analysis window
        stc._data = filter_data(stc.data.astype(np.float64), sfreq,
                                l_freq=None, h_freq=50., method="iir",
                                iir_params=dict(order=4, ftype="butter"), phase="forward", verbose=False)
        stc = stc.copy().crop(tmin=tmin, tmax=tmax)

        if times_ms is None:
            times_ms = np.round(stc.times * 1e3, 3)

        ltc = mne.extract_label_time_course(
            stc, labels, src=src, mode=f"{flip_mode}_flip"
        )  # shape: (n_labels, n_times)
        ltc = np.asarray(ltc)

        for base in roi_bases:
            idxL = roi_indices[(base, "L")]
            idxR = roi_indices[(base, "R")]
            yL = ltc[idxL].mean(axis=0)
            yR = ltc[idxR].mean(axis=0)
            roi_data[base]["L"].append(yL)
            roi_data[base]["R"].append(yR)


# ---------- 2) ALIGN HEMI SIGNS, AVERAGE LH+RH PER RUN ----------
rows = []
n_times = len(times_ms)

for base in roi_bases:
    arrL = np.vstack(roi_data[base]["L"])  # (n_runs, n_times)
    arrR = np.vstack(roi_data[base]["R"])

    # group-level LH/RH sign check
    meanL = np.nanmean(arrL, axis=0)
    meanR = np.nanmean(arrR, axis=0)
    if np.nansum(meanL * meanR) < 0:      # negative “correlation” → flip one side
        arrR = -arrR

    # now average LH+RH per subject/session
    for run_idx, (sub, sess) in enumerate(runs):
        y = 0.5 * (arrL[run_idx] + arrR[run_idx])
        for t_idx in range(n_times):
            rows.append(
                {
                    "subject": sub,
                    "session": sess,
                    "roi": base,
                    "time_idx": t_idx,
                    "time": times_ms[t_idx],
                    "value": y[t_idx],
                }
            )

df = pd.DataFrame(rows)


# ---------- 3) LMM + FDR (within ROI) ----------
results = {}

for roi_name, df_roi in df.groupby("roi"):
    df_roi = df_roi.sort_values("time_idx")
    times = df_roi.drop_duplicates("time_idx")["time"].values
    n_times = len(times)

    betas = np.empty(n_times)
    pvals = np.empty(n_times)
    means = np.empty(n_times)
    stds  = np.empty(n_times)
    ses   = np.empty(n_times)

    for tidx in range(n_times):
        df_rt = df_roi[df_roi["time_idx"] == tidx]

        # LMM
        model = MixedLM.from_formula("value ~ 1", groups="subject", data=df_rt)
        fit = model.fit(reml=False)

        betas[tidx] = fit.params["Intercept"]
        pvals[tidx] = fit.pvalues["Intercept"]

        # --- Descriptive stats: subject-level means ---
        subj_means = df_rt.groupby("subject")["value"].mean()  # 1 value per subject

        means[tidx] = subj_means.mean()
        stds[tidx]  = subj_means.std(ddof=1)
        ses[tidx]   = stds[tidx] / np.sqrt(len(subj_means))


    pvals = np.nan_to_num(pvals, nan=1.0)
    reject, pvals_fdr, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")

    results[roi_name] = pd.DataFrame(
        {
            "time": times,
            "beta": betas,
            "mean": means,
            "std": stds,
            "se": ses,
            "pval": pvals,
            "pval_fdr": pvals_fdr,
            "reject_fdr": reject.astype(bool),
        }
    )



# ---------- 4) SAVE RESULTS ----------
stats_dir = Path(f"{DATA_ROOT}/source_space_betas_beam/{version}/stats{flip_mode}")
stats_dir.mkdir(parents=True, exist_ok=True)

all_rows = []
for roi_name, df_res in results.items():
    tmp = df_res.copy()
    tmp["roi"] = roi_name
    all_rows.append(tmp)

df_all = pd.concat(all_rows, ignore_index=True)
df_all = df_all[["roi", "time", "beta", "mean", "std", "se", "pval", "pval_fdr", "reject_fdr"]]

df_all.to_csv(stats_dir / f"stats_{method}_{coef}.csv", index=False)




