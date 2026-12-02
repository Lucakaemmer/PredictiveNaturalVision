import numpy as np
import pandas as pd
from sklearnex import patch_sklearn
patch_sklearn()
from sklearn.linear_model import RidgeCV
from scipy.stats import pearsonr
from pathlib import Path
import sys
import os

os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"

from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[1]))
from const import MEG_DIR_OUT, SMOOTH


def decoding(subject, sensor_idx=None, n_jobs=-1):
    X_train, X_val, y_train, y_val = load_split_data(subject, sensor_idx)
    nDims, nTime = y_train.shape[1], X_train.shape[2]
    nCh = X_train.shape[1]
    tasks = [(d, t) for d in range(nDims) for t in range(nTime)]

    # this will hold the predictions
    y_pred_all = np.zeros((y_val.shape[0], nDims, nTime), dtype=np.float32)

    # NEW: save decoding weights for topomaps
    # filters = raw ridge weights (what sklearn calls coef_)
    # patterns = Haufe patterns (more interpretable topographies)
    filters_all  = np.zeros((nDims, nTime, nCh), dtype=np.float32)
    patterns_all = np.zeros((nDims, nTime, nCh), dtype=np.float32)
    alpha_all    = np.zeros((nDims, nTime), dtype=np.float32)

    def _fit_one(dim_idx, time_idx):
        Xtr = X_train[:, :, time_idx]
        Xvl = X_val[:,   :, time_idx]
        ytr = y_train[:, dim_idx]
        yvl = y_val[:,   dim_idx]

        model = RidgeCV(alphas=np.logspace(0, 10, 11), cv=5)
        model.fit(Xtr, ytr)

        ypred = model.predict(Xvl).astype(np.float32)
        corr, _ = pearsonr(yvl, ypred)

        w = model.coef_.astype(np.float32)  # filter / decoding weights

        # Haufe pattern: a = Cov(X) w / Var(Xw)
        Xc = Xtr - Xtr.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / Xc.shape[0]
        s_hat = model.predict(Xtr)
        var_s = float(np.var(s_hat))
        a = (cov @ w) / (var_s + 1e-12)
        a = a.astype(np.float32)

        return dim_idx, time_idx, float(corr), ypred, w, a, float(model.alpha_)

    print(f"Training {len(tasks)} models in parallel on {n_jobs if n_jobs>0 else 'all'} cores…")
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_fit_one)(d, t) for d, t in tasks
    )

    # unpack results
    results = []
    for dim_idx, time_idx, corr, ypred, w, a, alpha in out:
        results.append((dim_idx, time_idx, corr))
        y_pred_all[:, dim_idx, time_idx] = ypred
        filters_all[dim_idx, time_idx, :] = w
        patterns_all[dim_idx, time_idx, :] = a
        alpha_all[dim_idx, time_idx] = alpha

    save_data(subject, results, y_pred_all, filters_all, patterns_all, alpha_all, sensor_idx)


def load_split_data(subject, sensor_idx=None):
    if SMOOTH:
        prep_path = f"{MEG_DIR_OUT}/meg_split_data_smooth/{subject}"
    else:
        prep_path = f"{MEG_DIR_OUT}/meg_split_data/{subject}"

    X_train = np.load(f"{prep_path}_y_train.npy")  # shape: (nTrainSamples, nSensors, nTimePoints)
    X_val   = np.load(f"{prep_path}_y_val.npy")    # shape: (nValSamples, nSensors, nTimePoints)
    y_train = np.load(f"{prep_path}_X_train.npy")  # shape: (nTrainSamples, nDims)
    y_val   = np.load(f"{prep_path}_X_val.npy")    # shape: (nValSamples, nDims)

    if sensor_idx:
        X_train = X_train[:, sensor_idx, :]
        X_val   = X_val[:,   sensor_idx, :]

    return X_train, X_val, y_train, y_val


def save_data(subject, results, y_pred_all, filters_all, patterns_all, alpha_all, sensor_idx):
    if SMOOTH:
        results_path = f"{MEG_DIR_OUT}/results_decoding_smooth/all_sensors"
    else:
        results_path = f"{MEG_DIR_OUT}/results_decoding/all_sensors"

    Path(results_path).mkdir(parents=True, exist_ok=True)

    np.save(f"{results_path}/{subject}_y_pred.npy", y_pred_all)
    np.save(f"{results_path}/{subject}_filters.npy", filters_all)      # (nDims, nTime, nCh)
    np.save(f"{results_path}/{subject}_patterns.npy", patterns_all)    # (nDims, nTime, nCh)
    np.save(f"{results_path}/{subject}_alpha.npy", alpha_all)          # (nDims, nTime)
    if sensor_idx is not None:
        np.save(f"{results_path}/{subject}_sensor_idx.npy", np.asarray(sensor_idx))

    df_results = pd.DataFrame(results, columns=["Dimension", "Time Window", "Correlation"])
    df_results.to_csv(f"{results_path}/{subject}_correlations.csv", index=False)
