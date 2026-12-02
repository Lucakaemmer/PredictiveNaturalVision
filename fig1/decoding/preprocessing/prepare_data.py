import numpy as np
import pandas as pd
import h5py
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import gaussian_filter1d
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from const import MEG_DIR_OUT, MEG_PREP_DIR, FIXATION_DIMS, SHIFT, EVENT_TYPE, FIX_SIZE, SMOOTH


def prepare_data_for_training(subject):
    dimensions, meg_meta, meg_data = read_data(subject)
    dimensions, meg_meta, meg_data = allign_data(dimensions, meg_meta, meg_data)
    dimensions = standardize_data(dimensions)
    if SMOOTH:
        meg_data = smooth_data(meg_data)
    train_meta, val_meta = split_data_by_scene(meg_meta)
    split_and_save_data(subject, train_meta, val_meta, meg_data, dimensions)


def read_data(subject):
    """
    Reads in Dimension Data, MEG meta data, and MEG data
    """
    if EVENT_TYPE == "scene":
        if FIX_SIZE == "all":
            dimensions = pd.read_csv(f"{FIXATION_DIMS}/predicted_dimensions.csv")
        else:
            dimensions = pd.read_csv(f"{FIXATION_DIMS}/{subject}_predicted_dimensions.csv")
    else:
        dimensions = pd.read_csv(f"{FIXATION_DIMS}/{subject}_predicted_dimensions.csv")
    
    # dimensions = dimensions[["filenames", "luminance", "contrast", "edge_density", "gradmag", "colorfulness", "saturation", "sharpness"]]
    # dimensions = dimensions[["filenames", "c_dist"]].dropna(subset=["c_dist"]).reset_index(drop=True)

    
    meg_meta = pd.read_csv(f"{MEG_PREP_DIR}/meg_preprocessed/{subject}_meta.csv")
    with h5py.File(f"{MEG_PREP_DIR}/meg_preprocessed/{subject}_preproccesed_meg_data.h5", "r") as h5_file:
        mag = h5_file["mag"][:]
        grad = h5_file["grad"][:]
    meg_data = np.concatenate((mag, grad), axis=1)
    return dimensions, meg_meta, meg_data


def allign_data(dimensions, meg_meta, meg_data):
    """
    Aligns dimensions, meg_meta, and meg_data even when `dimensions`
    has duplicate filenames.  Any filenames not in meg_meta are dropped;
    then meg_meta and meg_data rows are duplicated/mirrored to match
    each remaining dimensions row.
    
    If shift=True, applies your original “+1” shift to dimensions filenames first.
    """
    dims = dimensions.copy()

    # 1) optional SHIFT logic
    if SHIFT:
        parts = dims['filenames'].str.split('_', expand=True)
        parts[2] = parts[2].astype(int).add(1).astype(str).str.zfill(2)
        dims['filenames'] = parts[0] + '_' + parts[1] + '_' + parts[2] + '_' + parts[3]

    # 2) drop any dims rows whose filename isn't in meg_meta
    before = len(dims)
    dims = dims[dims['filenames'].isin(meg_meta['filenames'])].reset_index(drop=True)
    print(f"{before - len(dims)} dimensions rows dropped (no matching MEG metadata)")

    # 3) build filename -> meg_meta index lookup
    lookup = pd.Series(meg_meta.index.values, index=meg_meta['filenames']).to_dict()

    # 4) map each dims row to its meta-row index
    mapped_indices = dims['filenames'].map(lookup).values

    # 5) duplicate/align meg_meta & meg_data
    aligned_meta = meg_meta.iloc[mapped_indices].reset_index(drop=True)
    aligned_data = meg_data[mapped_indices, :]

    print(f"{len(aligned_meta)} samples after alignment (including duplicates)")

    # drop the now-redundant filenames column from dims
    dims = dims.drop(columns=['filenames'])

    return dims, aligned_meta, aligned_data


def standardize_data(data):
    scaler = StandardScaler()
    data_standardized = scaler.fit_transform(data)
    return data_standardized

def smooth_data(data):
    smoothed_data = gaussian_filter1d(data, sigma=5, axis=2)
    return smoothed_data

def split_data_by_scene(meg_meta, test_size=0.2, random_state=42):
    """
    Splits the dataframe by scene IDs so that entire scenes
    stay in either train or val set.
    """
    unique_scene_ids = meg_meta["sceneID"].unique()
    train_scene_ids, val_scene_ids = train_test_split(
        unique_scene_ids, test_size=test_size, random_state=random_state
    )
    train_meta = meg_meta[meg_meta["sceneID"].isin(train_scene_ids)]
    val_meta = meg_meta[meg_meta["sceneID"].isin(val_scene_ids)]
    return train_meta, val_meta

def split_and_save_data(subject, train_meta, val_meta, meg_data, dimensions):
    """
    Apply the split to the data and save them
    """
    X_train = dimensions[train_meta.index]  # shape: (train_n, 49)
    X_val = dimensions[val_meta.index]
    y_train = meg_data[train_meta.index]  # shape: (train_n, nSensors, nTimePoints)
    y_val = meg_data[val_meta.index]

    print(f"X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
    print(f"X_val shape:   {X_val.shape}   | y_val shape:   {y_val.shape}")
    ratio = X_val.shape[0] / float(X_train.shape[0] + X_val.shape[0])
    print("Train/Val ratio:", round(ratio, 3))

    if SMOOTH:
        prep_path = f"{MEG_DIR_OUT}/meg_split_data_smooth"
    else:
        prep_path = f"{MEG_DIR_OUT}/meg_split_data"

    Path(prep_path).mkdir(parents=True, exist_ok=True)
    np.save(f"{prep_path}/{subject}_X_train.npy", X_train)
    np.save(f"{prep_path}/{subject}_X_val.npy", X_val)
    np.save(f"{prep_path}/{subject}_y_train.npy", y_train)
    np.save(f"{prep_path}/{subject}_y_val.npy", y_val)
