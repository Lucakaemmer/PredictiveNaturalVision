"""Mean luminance of every fixation crop (grayscale with the RGB weights 0.299, 0.587, 0.114).

Reads a table with the crop file names per participant and adds the column `luminance` to it.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


AVS_ROOT    = os.environ.get("PNV_AVS_ROOT", "data/avs")         # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT   = os.environ.get("PNV_DATA_ROOT", "data/derived")    # derived data written by these scripts

csv_dir = Path(f"{DATA_ROOT}/dims_fixation_112_visual")
img_root = Path(f"{AVS_ROOT}/input/fixation_crops/avs_meg_fixation_crops_scene_112/crops")

def to_gray_float01(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3]  # drop alpha if present
    arr = arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        arr /= np.iinfo(np.asarray(img).dtype).max

    if arr.ndim == 3:  # RGB -> luminance
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        arr = 0.299 * r + 0.587 * g + 0.114 * b
    return arr

def mean_luminance(img_path: Path):
    try:
        with Image.open(img_path) as im:
            gray = to_gray_float01(im.convert("RGB"))
        return float(gray.mean())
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
        cache[fn] = mean_luminance(img_dir / fn)

    df["luminance"] = df["filenames"].map(lambda x: cache.get(x, np.nan))

    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}  (missing images: {np.isnan(df['luminance']).sum()})")
