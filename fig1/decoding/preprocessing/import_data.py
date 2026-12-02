import pandas as pd
import numpy as np
import h5py
import os
import sys
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from const import TIME_FROM, TIME_TO, SESSIONS, EVENT_TYPE, MEG_DIR, MEG_DIR_OUT


def import_data(subject):
    """
    Main function to process MEG data for a given subject.
    """
    mag_data = process_meg_data_for_roi(subject, "mag")
    grad_data = process_meg_data_for_roi(subject, "grad")

    meta_df = merge_meta_df(subject)
    meta_df["filenames"] = meta_df.apply(create_filename, axis=1)

    save_processed_data(subject, mag_data, grad_data, meta_df)


def process_meg_data_for_roi(subject, roi):
    """
    Process MEG data for a given ROI across all sessions.
    """
    transformed_sessions_data = [
        z_transform_per_sensor(load_meg_session_data(subject, session, roi))
        for session in SESSIONS
    ]
    concatenated_sessions_data = np.concatenate(transformed_sessions_data, axis=0)
    return concatenated_sessions_data


def load_meg_session_data(subject, session, roi):
    """
    Load MEG data for a specific session and ROI.
    """
    file_path = f"{MEG_DIR}/{subject}/sensor/erf/filter_0.2_200/ica/{subject}{session}_population_codes_{EVENT_TYPE}_500hz_masked_False.h5"
    with h5py.File(file_path, "r") as h5_file:
        return h5_file[roi]["onset"][:, :, get_timepoint_indexes(subject, session)]


def get_timepoint_indexes(subject, session):
    """
    Get timepoint indexes for MEG data.
    """
    file_path = f"{MEG_DIR}/{subject}/sensor/erf/filter_0.2_200/ica/{subject}{session}_population_codes_{EVENT_TYPE}_500hz_masked_False.h5"
    with h5py.File(file_path, "r") as h5_file:
        timepoints = h5_file.attrs["times"]

    idx_withing_range = np.where((timepoints >= TIME_FROM) & (timepoints <= TIME_TO))[0]
    return idx_withing_range


def z_transform_per_sensor(data):
    print(f"Z-transforming data per sensor of shape {data.shape}")
    num_sensors = data.shape[1]
    for sensor in range(num_sensors):
        scaler = StandardScaler()
        data[:, sensor, :] = scaler.fit_transform(data[:, sensor, :])
    return data


def merge_meta_df(subject):
    merged_df = pd.DataFrame()

    if EVENT_TYPE == "scene":
        for session in SESSIONS:
            file_path = f"{MEG_DIR}/{subject}/sensor/erf/filter_0.2_200/ica/{subject}{session}_et_epochs_metadata_fixation.csv"
            df = pd.read_csv(file_path, sep=";")
            df = df[df['fix_sequence'] == 0.0]
            merged_df = pd.concat([merged_df, df])
    else:
        for session in SESSIONS:
            file_path = f"{MEG_DIR}/{subject}/sensor/erf/filter_0.2_200/ica/{subject}{session}_et_epochs_metadata_{EVENT_TYPE}.csv"
            df = pd.read_csv(file_path, sep=";")
            merged_df = pd.concat([merged_df, df])


    merged_df.reset_index(drop=True, inplace=True)
    return merged_df


def create_filename(row):
    """
    Creates a filename from a row of metadata.
    """
    subject_str = f"{int(row['subject']):02d}"
    trial = f"{int(row['trial']):04d}"
    sceneID = f"{int(row['sceneID']):07d}"
    if EVENT_TYPE == "fixation" or EVENT_TYPE == "scene":
        sequence = f"{int(row['fix_sequence']):02d}"
    elif EVENT_TYPE == "saccade":
        sequence = f"{int(row['sac_sequence']):02d}"

    if EVENT_TYPE == "scene":
        return f"{sceneID}.png"
    else:
        return f"{subject_str}_{trial}_{sequence}_{sceneID}.png"


def save_processed_data(subject, mag_data, grad_data, meta_df):
    """
    Save processed MEG data and metadata to files.
    """
    os.makedirs(f"{MEG_DIR_OUT}/meg_preprocessed", exist_ok=True)
    filename_h5 = f"{MEG_DIR_OUT}/meg_preprocessed/{subject}_preproccesed_meg_data.h5"
    filename_csv = f"{MEG_DIR_OUT}/meg_preprocessed/{subject}_meta.csv"

    with h5py.File(filename_h5, "w") as h5_file:
        h5_file.create_dataset("mag", data=mag_data)
        h5_file.create_dataset("grad", data=grad_data)

        print(
            f"""Meg reponses preprocessed and saved into {filename_h5}
            mag: {h5_file['mag'].shape}, 
            grad: {h5_file['grad'].shape}
            meta file: {meta_df.shape}"""
        )

    meta_df.to_csv(filename_csv, index=False)
