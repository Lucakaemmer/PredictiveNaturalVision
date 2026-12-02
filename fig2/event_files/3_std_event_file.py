import os
import glob
import pandas as pd
from sklearn.preprocessing import StandardScaler

# === CONFIG ===
UNFOLD_ROOT = os.environ.get("PNV_UNFOLD_ROOT", "data/unfold")   # Unfold event_files/, betas/, results/, plots/
input_folder  = f'{UNFOLD_ROOT}/event_files/fixation_112_all_control_raw'
output_folder = f'{UNFOLD_ROOT}/event_files/fixation_112_all_control'
extra_cols    = ['start_gx', 'start_gy', 'end_gx', 'end_gy', 'amplitude', 'peak_velocity', "c_dist", "dim_corr_prev", "luminance", "edge_density"]

os.makedirs(output_folder, exist_ok=True)

# === PROCESS ALL CSVs ===
csv_files = glob.glob(os.path.join(input_folder, '*.csv'))

for in_path in csv_files:
    df = pd.read_csv(in_path)

    # find Dim columns + any extra ones that exist in this file
    dim_cols = [c for c in df.columns if c.startswith('Dim')]
    valid_extra_cols = [c for c in extra_cols if c in df.columns]
    cols_to_scale = dim_cols + valid_extra_cols

    # scale them
    if cols_to_scale:
        scaler = StandardScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    # save output
    out_path = os.path.join(output_folder, os.path.basename(in_path))
    df.to_csv(out_path, index=False)
    print(f"→ scaled and saved: {out_path} ({len(cols_to_scale)} cols scaled)")
