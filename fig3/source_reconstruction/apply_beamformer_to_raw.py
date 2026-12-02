"""LCMV beamformer applied to the continuous recording of every session (step 2 of the source pipeline).

Fixed, surface-normal source orientation; the data covariance is computed from the whole recording, the
noise covariance comes from calculate_noise_covariance.py. One signed source estimate per session.

Input : AVS_ROOT/population_codes/<sub>/sensor/erf/filter_0.2_200/ica/<sub><sess>_raws_annotated.fif
        AVS_ROOT/rawdir/<sub>/src/<sub>-fwd.fif            (forward model)
        DATA_ROOT/source_space_noise_covariance/<sub><sess>_noise-cov.fif
Output: DATA_ROOT/source_space_raw_beam/<sub><sess>-{lh,rh}.stc
"""
import os
import mne
from pathlib import Path
from tqdm import tqdm

AVS_ROOT  = os.environ.get("PNV_AVS_ROOT", "data/avs")        # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT = os.environ.get("PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts

subjects = ["as01", "as02", "as03", "as04", "as05"]
sessions = list('abcdefghij')

for sub in tqdm(subjects):

    for s, sess in enumerate(sessions, start=1):
        print(f"{sub}{sess} ({s}/{len(sessions)})")

        # ---- IO paths (per session) ----
        raw_fname = f"{AVS_ROOT}/population_codes/{sub}/sensor/erf/filter_0.2_200/ica/{sub}{sess}_raws_annotated.fif"
        noise_cov_fname = Path(f"{DATA_ROOT}/source_space_noise_covariance/{sub}{sess}_noise-cov.fif")
        fwd_fname = Path(f"{AVS_ROOT}/rawdir/{sub}/src/{sub}-fwd.fif")
        out_dir = Path(f"{DATA_ROOT}/source_space_raw_beam/{sub}{sess}")
        out_dir.parent.mkdir(parents=True, exist_ok=True)

        raw       = mne.io.read_raw_fif(raw_fname, preload=False)
        fwd       = mne.read_forward_solution(fwd_fname)
        noise_cov = mne.read_cov(noise_cov_fname)

        # MEG only
        raw.pick(mne.pick_types(raw.info, meg=True, eeg=False, exclude="bads"))
        fwd = mne.pick_types_forward(fwd, meg=True, eeg=False)

        data_cov = mne.compute_raw_covariance(raw, tmin=0.0, tmax=None, method="empirical")

        # Convert to fixed, surface-normal orientation (one orientation per vertex)
        fwd_fixed = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
        filters = mne.beamformer.make_lcmv(
            info=raw.info,
            forward=fwd_fixed,
            data_cov=data_cov,
            reg=0.05,
            noise_cov=noise_cov,
            pick_ori=None,
            weight_norm="unit-noise-gain",
            rank="info",
        )

        stc = mne.beamformer.apply_lcmv_raw(raw, filters)
        stc.save(str(out_dir), overwrite=True)

        del stc, filters, fwd_fixed, fwd, noise_cov, data_cov, raw
