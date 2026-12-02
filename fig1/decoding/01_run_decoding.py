"""Fig. 1, step 1: decode the 49 SPoSE dimensions from the MEG signal around fixation onset.

Per participant: read the fixation-locked MEG epochs (import_data), align them with the predicted
SPoSE dimensions of the fixated crops and split them by scene into training and validation data
(prepare_data_for_training), then fit one cross-validated ridge regression per dimension and time
point on the 102 magnetometers and correlate predicted with true dimension values (decoding).

Run from this folder:
    python 01_run_decoding.py            # all five participants
    python 01_run_decoding.py as01       # selected participants
"""
import sys

from preprocessing.import_data import import_data
from preprocessing.prepare_data import prepare_data_for_training
from predicting.decoding import decoding

from const import EVENT_TYPE, SHIFT, FIX_SIZE, SMOOTH, FIX, MAGS


subjects = sys.argv[1:] or ["as01", "as02", "as03", "as04", "as05"]

print(f"Running {EVENT_TYPE} {FIX_SIZE}, shift={SHIFT}, smooth={SMOOTH}")
for subject in subjects:
    print()
    print(f"processing data for {subject}{FIX}")
    import_data(subject)
    prepare_data_for_training(subject)
    decoding(subject, sensor_idx=list(range(len(MAGS))))
