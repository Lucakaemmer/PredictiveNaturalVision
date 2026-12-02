"""Edge density of every fixation crop: share of pixels that a Canny edge detector marks as edges in
the grayscale crop.

Reads a table with the crop file names per participant and adds the column `edge_density` to it.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage import feature


AVS_ROOT    = os.environ.get("PNV_AVS_ROOT", "data/avs")         # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT   = os.environ.get("PNV_DATA_ROOT", "data/derived")    # derived data written by these scripts

csv_dir  = Path(f"{DATA_ROOT}/dims_fixation_112_visual")
img_root = Path(f"{AVS_ROOT}/input/fixation_crops/avs_meg_fixation_crops_scene_112/crops")

def gray_float01(im: Image.Image) -> np.ndarray:
    arr = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

def edge_density_canny(gray01: np.ndarray) -> float:
    # auto thresholds based on distribution; adjust sigma if you want smoother edges
    edges = feature.canny(gray01, sigma=1.0)
    return float(edges.mean())

def compute_edge_density(img_path: Path):
    try:
        with Image.open(img_path) as im:
            gray = gray_float01(im)
        return edge_density_canny(gray)
    except Exception:
        return np.nan

for sub_i in range(1, 6):
    sub = f"as{sub_i:02d}"
    csv_path = csv_dir / f"{sub}_predicted_dimensions.csv"
    img_dir = img_root / sub

    df = pd.read_csv(csv_path)
    if "filenames" not in df.columns:
        raise ValueError(f"{csv_path} has no 'filenames' column. Columns: {list(df.columns)}")

    cache = {}
    for fn in df["filenames"].dropna().unique():
        cache[fn] = compute_edge_density(img_dir / fn)

    df["edge_density"] = df["filenames"].map(lambda x: cache.get(x, np.nan))

    df.to_csv(csv_path, index=False)
    print(
        f"Saved: {csv_path}  "
        f"(missing images: {df['edge_density'].isna().sum()})"
    )
