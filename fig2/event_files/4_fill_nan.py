import os
import glob
import pandas as pd

# ======= CONFIG =======
UNFOLD_ROOT = os.environ.get("PNV_UNFOLD_ROOT", "data/unfold")   # Unfold event_files/, betas/, results/, plots/
FOLDER = f"{UNFOLD_ROOT}/event_files/fixation_112_all_control"
MODE = "fill"   # "fill" or "drop"
# ======================

def process_csv_folder(folder, mode="fill"):
    files = glob.glob(os.path.join(folder, "*.csv"))
    
    for f in files:
        df = pd.read_csv(f)

        if mode == "fill":
            df = df.fillna(0)

        elif mode == "drop":
            df = df[~(df == 0).any(axis=1)]

        else:
            raise ValueError("mode must be 'fill' or 'drop'")

        df.to_csv(f, index=False)

if __name__ == "__main__":
    process_csv_folder(FOLDER, MODE)