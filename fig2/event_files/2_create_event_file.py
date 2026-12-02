import os
import numpy as np
import pandas as pd
import mne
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
        scene_events  = events[events[:, 2] == event_id['scene']]
        samples_abs_sc = scene_events[:, 0]
        samples_rel_sc = samples_abs_sc - raw.first_samp

        # session-specific rows
        session_dims_df = dims_df[dims_df['session'] == idx+1].copy().reset_index(drop=True)

        # the i-th scene annotation of the recording is the i-th trial of the scene metadata
        scene_meta = pd.read_csv(
            f"{AVS_ROOT}/population_codes/as0{sub}/sensor/erf/filter_0.2_200/ica/as0{sub}{sess}_et_epochs_metadata_scene.csv",
            sep=";"
        )
        assert len(scene_meta) == len(samples_rel_sc)
        scene_ids = scene_meta['sceneID'].str.strip('[]').str.split(',').str[0].astype(float)
        scene_onset = pd.Series(samples_rel_sc, index=scene_ids.values)

        # fixation onset = onset of its scene + time of the fixation within the trial
        session_dims_df['latency'] = np.round(
            session_dims_df['time_in_trial'].values * raw.info['sfreq']
            + session_dims_df['sceneID'].map(scene_onset).values
        ).astype(int)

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
