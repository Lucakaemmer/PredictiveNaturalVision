"""Noise covariance per session from the empty-room recordings (step 1 of the source pipeline).

Input : AVS_ROOT/rawdir/<sub><sess>/<sub><sess>{b,d}.fif (empty room before / after the session) and the
        annotated raw file of the session (for bad channels and projectors).
Output: DATA_ROOT/source_space_noise_covariance/<sub><sess>_noise-cov.fif
"""
import os
import mne
from pathlib import Path

AVS_ROOT  = os.environ.get("PNV_AVS_ROOT", "data/avs")        # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

subjects = ["as01", "as02", "as03", "as04", "as05"]
sessions = list("abcdefghij")

for sub in subjects:
    for sess in sessions:
        print(f"Processing subject {sub}, session {sess}")

        raw_path     = f"{AVS_ROOT}/population_codes/{sub}/sensor/erf/filter_0.2_200/ica/{sub}{sess}_raws_annotated.fif"
        empty_path_b = Path(f"{AVS_ROOT}/rawdir/{sub}{sess}/{sub}{sess}b.fif")
        empty_path_d = Path(f"{AVS_ROOT}/rawdir/{sub}{sess}/{sub}{sess}d.fif")
        out_cov      = f'{DATA_ROOT}/source_space_noise_covariance/{sub}{sess}_noise-cov.fif'
        Path(out_cov).parent.mkdir(parents=True, exist_ok=True)

        # --- Load subject & empty-room ---
        raw     = mne.io.read_raw_fif(raw_path, preload=False, verbose=False)
        if empty_path_b.exists() and empty_path_d.exists():
            empty_b = mne.io.read_raw_fif(str(empty_path_b), preload=False, verbose=False)
            empty_d = mne.io.read_raw_fif(str(empty_path_d), preload=False, verbose=False)
            empty   = mne.concatenate_raws([empty_b, empty_d])
        elif empty_path_b.exists():
            empty = mne.io.read_raw_fif(str(empty_path_b), preload=False, verbose=False)
            print("Using BEFORE empty-room only.")
        elif empty_path_d.exists():
            empty = mne.io.read_raw_fif(str(empty_path_d), preload=False, verbose=False)
            print("Using AFTER empty-room only.")
        else:
            print(f"No empty-room files for {sub}{sess}; skipping.")
            continue

        # Match whitening-relevant metadata (MEG bads + projectors)
        meg_bads = [
            ch for ch in raw.info["bads"]
            if raw.get_channel_types([ch], unique=False)[0] in ("mag", "grad")
        ]
        empty.info["bads"] = meg_bads
        empty.add_proj([
            p.copy()
            for p in raw.info["projs"]
            if "eeg" not in ((p.get("desc") or "").lower())
        ])

        # --- Compute noise covariance (MEG only) ---
        picks = mne.pick_types(empty.info, meg=True, eeg=False, eog=False, ecg=False)
        noise_cov = mne.compute_raw_covariance(
            empty, tmin=0, tmax=None, picks=picks,
            method="empirical", rank="auto", verbose=True
        )

        # --- Save ---
        mne.write_cov(str(out_cov), noise_cov)
        print(f"Saved: {out_cov}")

