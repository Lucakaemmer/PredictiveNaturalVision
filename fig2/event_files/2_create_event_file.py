import os
import numpy as np
import pandas as pd
import mne
from difflib import SequenceMatcher
from pathlib import Path

AVS_ROOT    = os.environ.get("PNV_AVS_ROOT", "data/avs")         # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT   = os.environ.get("PNV_DATA_ROOT", "data/derived")    # derived data written by these scripts
UNFOLD_ROOT = os.environ.get("PNV_UNFOLD_ROOT", "data/unfold")   # Unfold event_files/, betas/, results/, plots/

# set to the column you want to keep from the dims file, or to None
extra_col = ['start_gx', 'start_gy', 'end_gx', 'end_gy', 'amplitude', 'peak_velocity', "c_dist", "dim_corr_prev", "luminance", "edge_density", 'fix_sequence']

for sub in range(1, 6):
    # Define file
    dims_file = f"{UNFOLD_ROOT}/event_files/dim_data_all_control/as0{sub}_predicted_dimensions.csv"
    metadata_file = f"{DATA_ROOT}/fixation_112/meg_preprocessed/as0{sub}_meta.csv"
    output_dir = Path(f"{UNFOLD_ROOT}/event_files/fixation_112_all_control_raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read the CSV files
    dims_df = pd.read_csv(dims_file)
    meta_fixation = pd.read_csv(metadata_file)

    assert len(meta_fixation['filenames']) == meta_fixation['filenames'].nunique(), f"Meta File has {len(meta_fixation['filenames']) - meta_fixation['filenames'].nunique()} duplicates"
    
    # Merge the dataframes based on matching "filenames"
    merged_df = pd.merge(
        dims_df,
        meta_fixation[['filenames', 'trial', 'session', 'sceneID', 'time_in_trial']],
        left_on='filenames',
        right_on='filenames',
        how='left'
    )

    # keep only rows that matched
    missing_count = merged_df['time_in_trial'].isnull().sum() 
    dims_df = merged_df[merged_df['time_in_trial'].notna()].copy()
    print("Rows deleted:", missing_count)
    
    start = 0
    for idx, sess in enumerate(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']):
        raw = mne.io.read_raw_fif(
            f"{AVS_ROOT}/population_codes/as0{sub}/sensor/erf/filter_0.2_200/ica/as0{sub}{sess}_raws_annotated.fif",
            preload=True,
            verbose=False
        )
                                    
        print(f"session {sess}: first_samp = {raw.first_samp}")
        print("")

        events, event_id = mne.events_from_annotations(raw)
        fix_events  = events[events[:, 2] == event_id['fixation']]
        samples_abs = fix_events[:, 0]
        samples_rel = samples_abs - raw.first_samp

        scene_events  = events[events[:, 2] == event_id['scene']]
        samples_abs_sc = scene_events[:, 0]
        samples_rel_sc = samples_abs_sc - raw.first_samp

        # session-specific rows
        session_dims_df = dims_df[dims_df['session'] == idx+1].copy()

        fixation_samples = []
        matched_scenes   = [] 
        scenes      = session_dims_df['sceneID'].unique()
        n_scenes    = len(scenes)
        n_offsets   = len(samples_rel_sc)
        max_off_try = 10
        max_scn_try = 10
        threshold   = 0.5
        tol         = 5  # tolerance in samples

        def try_match(scene, off_idx):
            times = session_dims_df[
                session_dims_df['sceneID'] == scene
            ]['time_in_trial'].values
            samp = np.round(times * raw.info['sfreq'] + samples_rel_sc[off_idx]).astype(int)
            mask = np.any(np.abs(samp[:, None] - samples_rel[None, :]) <= tol, axis=1)
            frac = mask.sum() / len(samp)
            return frac >= threshold, samp, frac

        scene_idx  = 0
        offset_idx = 0

        while scene_idx < n_scenes and offset_idx < n_offsets:
            scene   = scenes[scene_idx]
            matched = False

            # 1) try several offsets
            for off_try in range(offset_idx, min(offset_idx + max_off_try, n_offsets)):
                ok, samp, frac = try_match(scene, off_try)
                if ok:
                    fixation_samples.append(samp)
                    matched_scenes.append(scene) 
                    offset_idx = off_try + 1
                    scene_idx += 1
                    matched = True
                    break

            if matched:
                continue

            # 2) try several scenes on the same offset
            for scn_try in range(scene_idx, min(scene_idx + max_scn_try, n_scenes)):
                ok, samp, frac = try_match(scenes[scn_try], offset_idx)
                if ok:
                    fixation_samples.append(samp)
                    matched_scenes.append(scenes[scn_try])
                    scene_idx  = scn_try + 1
                    offset_idx += 1
                    matched = True
                    break

            if matched:
                continue

            # 3) give up
            print(f"[Give‐up] scene={scene}, offset={offset_idx} → no match in ±{max_off_try}/{max_scn_try}")
            scene_idx  += 1
            offset_idx += 1

        fixation_samples = np.concatenate(fixation_samples)

        # sanity check
        mask_a = np.any(np.abs(samples_rel[:,None] - fixation_samples[None,:]) <= 5, axis=1)
        common_a = samples_rel[mask_a]
        common_fract = len(common_a) / len(np.asarray(samples_rel))
        if common_fract < 0.5:
            raise RuntimeError(f"Only {common_fract*100:.1f}% of data matches")
        else:
            print(f"✅ {common_fract*100:.1f}% of data matches")

        session_dims_df = session_dims_df.loc[
            session_dims_df['sceneID'].isin(matched_scenes)
        ].reset_index(drop=True)
        session_dims_df['latency'] = fixation_samples

        # drop helper columns (do not touch extra_col, even if name overlaps)
        cols_to_drop = ['trial', 'sceneID', 'session', 'filenames', 'time_in_trial']
        if extra_col is not None:
            # make list if single string
            keep_cols = [extra_col] if isinstance(extra_col, str) else extra_col
            cols_to_drop = [c for c in cols_to_drop if c not in keep_cols]

        # print(session_dims_df.head())
        session_dims_df = session_dims_df.drop(columns=cols_to_drop)

        # add event column
        session_dims_df.insert(
            loc=0,
            column='event',
            value=1,
            allow_duplicates=False
        )

        # +1 like in your original code
        session_dims_df['latency'] = session_dims_df['latency'] + 1

        # save
        session_dims_df.to_csv(f"{output_dir}/as0{sub}{sess}_event_file.csv", index=False)
