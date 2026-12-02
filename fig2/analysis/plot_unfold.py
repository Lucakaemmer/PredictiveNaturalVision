import os
import pandas as pd
import matplotlib.pyplot as plt
import mne
import numpy as np
from tqdm import tqdm
from mne.filter import filter_data
from const import AVS_ROOT, all_dim_idx, DIMENSIONS, SUBJECTS, SESSIONS, MAGS


def combine_files(input_folder, output_folder, sign_table, subjects=SUBJECTS):
    """
    Combines the beta files from different sessions and saves, per subject,
        intercept_<sub>.csv   session average of the model intercept
        betas_<sub>.csv       session average of the 49 dimension betas, sign-aligned to the intercept

    Sign alignment: for every subject and dimension, Pearson's r between the beta map of the dimension and
    the beta map of the intercept is computed (102 magnetometers x all time points from -0.2 to 0.5 s of the
    low-pass filtered session averages). If r is negative, the betas of the dimension are multiplied by -1.
    r and the resulting sign are written to `sign_table` (subject, dimension, r_intercept, sign); the
    statistics (test_unfold.lme_test) apply the same signs to the session-level betas.
    """
    os.makedirs(output_folder, exist_ok=True)
    raw_path = f"{AVS_ROOT}/population_codes/as01/sensor/erf/filter_0.2_200/ica/as01a_raws_annotated.fif"
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
    # Names of the magnetometers in the order of the recording (= channel index of the betas):
    mag_picks = mne.pick_types(raw.info, meg='mag')
    ch_names = np.array(raw.ch_names)[mag_picks]

    # 2D positions (some channels may be missing from the layout, that’s OK):
    layout = mne.find_layout(raw.info, ch_type="meg", exclude=[])
    pos2d = dict(zip(layout.names, layout.pos[:, :2]))

    sign_rows = []
    for sub in tqdm(subjects, desc="Combining data"):
        dfs_sub = []
        for sess in SESSIONS:
            path = os.path.join(input_folder, f"betas_{sub}{sess}.csv")
            if not os.path.isfile(path):
                print(f"File {path} does not exist, skipping...")
                continue
            dfs_sub.append(pd.read_csv(path))
        
        df = pd.concat(dfs_sub, ignore_index=True)
        df = df.drop(columns='eventname')

        df_avg = (df.groupby(['channel','coefname','time'], as_index=False)['estimate'].mean())

        df_avg['channel'] -= 1 # convert to zero-based index
        df_avg["ch_name"] = df_avg["channel"].apply(lambda idx: ch_names[int(idx)])
        df_avg["x"] = df_avg["ch_name"].map(lambda nm: pos2d.get(nm, [np.nan, np.nan])[0])
        df_avg["y"] = df_avg["ch_name"].map(lambda nm: pos2d.get(nm, [np.nan, np.nan])[1])
        df_avg = df_avg[df_avg['ch_name'].isin(MAGS)]

        df_int = df_avg[df_avg['coefname'].astype(str) == "(Intercept)"]
        df_int = df_int.drop(columns='coefname')
        df_dim = df_avg[df_avg["coefname"].astype(str).str.startswith("Dim")].copy()
        df_dim['coefname'] = df_dim['coefname'].str.replace('Dim', '', regex=False).astype(int) - 1

        # --- sign alignment to the intercept ---
        times = np.sort(df_int['time'].unique())
        sfreq = 1.0 / (times[1] - times[0])
        window = (times >= -0.2) & (times <= 0.5)

        def beta_map(df_one):
            # magnetometers x time points of the analysis window, low-pass filtered
            m = df_one.pivot(index='ch_name', columns='time', values='estimate').loc[MAGS, times].to_numpy()
            return lowpass_array(m, sfreq)[:, window]

        int_map = beta_map(df_int)
        for dim in sorted(df_dim['coefname'].unique()):
            mask = (df_dim['coefname'] == dim)
            r = np.corrcoef(beta_map(df_dim[mask]).ravel(), int_map.ravel())[0, 1]
            if r < 0:
                df_dim.loc[mask, 'estimate'] = -df_dim.loc[mask, 'estimate']
            sign_rows.append({"subject": sub, "dimension": dim, "r_intercept": r, "sign": -1 if r < 0 else 1})

        df_int.to_csv(f"{output_folder}/intercept_{sub}.csv", index=False)
        df_dim.to_csv(f"{output_folder}/betas_{sub}.csv", index=False)

    os.makedirs(os.path.dirname(sign_table), exist_ok=True)
    pd.DataFrame(sign_rows).to_csv(sign_table, index=False)


def import_data(input_folder, mode="no", lowpass=None, channels=MAGS, dim_idx=all_dim_idx, cutoff=None):
    """
    Imports all CSV files from the input folder, adds them into a dictionary and adds an average.
    Includes option for lowpassing and averaging by 'dimension' or 'channel'.
    """
    print(f"Importing data with '{mode}' averaging and lowpass filter = {lowpass}")
    data_dict = {}      
    for sub in SUBJECTS:
        if mode == 'intercept':
            df = pd.read_csv(f"{input_folder}/intercept_{sub}.csv")
        else:
            df = pd.read_csv(f"{input_folder}/betas_{sub}.csv")
            df = df[df['coefname'].isin(dim_idx)]
        
        df = df[df['ch_name'].isin(channels)]

        if mode == 'dimension':
            df = (df.groupby(['coefname','time'], as_index=False)['estimate'].mean())
        elif mode == 'channel':
            df = (df.groupby(['channel','time','ch_name','x','y', 'coefname'], as_index=False)['estimate'].mean())
        elif mode == 'both':
            df = (df.groupby(['time','ch_name','coefname','x','y'], as_index=False)['estimate'].mean())

        if lowpass is not None:
            df = lowpass_data(df, hz=lowpass)
        df = df[(df['time'] >= -0.2) & (df['time'] <= 0.5)]

        data_dict[sub] = df
    all_df = pd.concat([data_dict[sub] for sub in SUBJECTS], ignore_index=True)

    if mode == 'dimension':
        data_dict['all'] = (all_df.groupby(['coefname','time'], as_index=False)['estimate'].mean())

    elif mode == 'channel':
        data_dict['all'] = (all_df.groupby(['channel','time','ch_name','x','y','coefname'], as_index=False)['estimate'].mean())
        if cutoff is not None:
            max_abs_per_coef = data_dict['all'].groupby("coefname")["estimate"].apply(lambda s: s.abs().max())
            keep = max_abs_per_coef[max_abs_per_coef >= cutoff].index
            data_dict['all'] = data_dict['all'][data_dict['all']["coefname"].isin(keep)]
            keep_int = sorted(pd.Series(keep).astype(int).tolist())
            print(f"Keeping {len(keep_int)} coef(s) with max(|estimate|) >= {cutoff}:")
            for i in keep_int:
                name = DIMENSIONS[i] if 0 <= i < len(DIMENSIONS) else "<out of range>"
                print(f"  {i}: {name}")

        data_dict['all'] = (data_dict['all'].groupby(['channel','time','ch_name','x','y'], as_index=False)['estimate'].mean())
        # data_dict['all']['estimate'] = data_dict['all']['estimate'].abs()
        # data_dict['all'] = (data_dict['all'].groupby(['channel','time','ch_name','x','y'], as_index=False).agg(estimate=('estimate', rms)))
        # data_dict["all"] = (all_df.groupby(["channel", "ch_name", "x", "y"], group_keys=False).apply(pca_coefs).reset_index(drop=True))


    elif mode == 'intercept':
        all_df = (all_df.groupby(['channel','time','ch_name','x','y'], as_index=False)['estimate'].mean())
        data_dict['all'] = (all_df.groupby(['channel','time','ch_name','x','y'], as_index=False)['estimate'].mean())

    elif mode == 'both':
        data_dict['all'] = (all_df.groupby(['time','ch_name','coefname','x', 'y'], as_index=False)['estimate'].mean())
    return data_dict


def lowpass_data(input_df, hz=50, downsample=False, decim=2):
    """
    Low-pass filter (fourth-order Butterworth, applied once in the forward direction, i.e. causal:
    every time point depends on current and past samples only) of every time course in the table.
    """
    times_unique = np.sort(input_df['time'].unique())
    sfreq = 1.0 / (times_unique[1] - times_unique[0])
    iir_params = dict(order=4, ftype='butter')

    def _lp(series_1d: pd.Series) -> np.ndarray:
        arr = series_1d.to_numpy()[None, :]  
        y = filter_data(arr, sfreq, l_freq=None, h_freq=hz, method='iir', iir_params=iir_params, phase='forward', verbose=False)
        return y[0]  

    grouping_cols = [c for c in input_df.columns if c not in ('time', 'estimate')]
    df_sorted = input_df.sort_values(grouping_cols + ['time']).copy()

    if grouping_cols:
        df_sorted['estimate'] = (df_sorted.groupby(grouping_cols, sort=False)['estimate'].transform(_lp))
    else:
        df_sorted['estimate'] = df_sorted['estimate'].transform(_lp)

    return df_sorted


def lowpass_array(data, sfreq, hz=50):
    """The filter of lowpass_data for an array whose last axis is time."""
    iir_params = dict(order=4, ftype='butter')
    return filter_data(np.asarray(data, dtype=np.float64), sfreq, l_freq=None, h_freq=hz, method='iir', iir_params=iir_params, phase='forward', verbose=False)


def sensor_signs(input_folder, channels, lowpass=50):
    """
    Polarity of the sensors in `channels`, used when sensors from opposite sides of the helmet are averaged
    (the magnetic field of one source has opposite signs on the two sides). The polarity is taken from the
    model intercept: the reference is the group-mean intercept time course of the sensor with the largest
    intercept among `channels`, oriented so that its largest deflection is positive. A sensor of a subject
    gets the sign -1 if the intercept of that subject at this sensor correlates negatively (Pearson) with
    the reference, otherwise +1.

    Returns a table with the columns sub, ch_name, r_reference, sign.
    """
    data_dict = import_data(input_folder, mode='intercept', lowpass=lowpass, channels=channels)
    group = data_dict['all'].pivot(index='ch_name', columns='time', values='estimate')
    ref_ch = (group ** 2).mean(axis=1).idxmax()
    ref = group.loc[ref_ch].to_numpy()
    if ref[np.argmax(np.abs(ref))] < 0:
        ref = -ref

    rows = []
    for sub in SUBJECTS:
        intercept = data_dict[sub].pivot(index='ch_name', columns='time', values='estimate')
        for ch in intercept.index:
            r = np.corrcoef(intercept.loc[ch].to_numpy(), ref)[0, 1]
            rows.append({"sub": sub, "ch_name": ch, "r_reference": r, "sign": -1.0 if r < 0 else 1.0})
    return pd.DataFrame(rows)


def plot_topo_timeseries(input_folder, out_dir, color='k', sig_dir=None, lowpass=None, dim_idx=None, dim_idx_2=None, diff=False, title=None):
    if dim_idx is None:
        data_dict = import_data(input_folder, mode='intercept', lowpass=lowpass)
    else:
        data_dict = import_data(input_folder, mode='channel', lowpass=lowpass, dim_idx=dim_idx)
    df = data_dict['all']

    max_est = df['estimate'].max()
    min_est = min(df["estimate"].min(), 0)
    times = np.sort(df["time"].unique())
    times = times[(times >= -0.2) & (times <= 0.4)]

    if dim_idx_2 is not None:
        data_dict_2 = import_data(input_folder, mode='channel', lowpass=lowpass, dim_idx=dim_idx_2)
        df_2 = data_dict_2['all']
        if diff:
            df["estimate"] = df["estimate"] - df_2["estimate"]
            max_est = df["estimate"].max()
            min_est = min(df["estimate"].min(), 0)
        else:
            max_est = max(max_est, df_2['estimate'].max())
            min_est = min(min_est, df_2["estimate"].min())
            curves_2 = {}

    if sig_dir is not None:
        df_sig = pd.read_csv(sig_dir)
        df_sig['sig_mask'] = df_sig['pval_bh'] < 0.05

    curves = {}
    sig_mask = {}
    for ch in df["ch_name"].unique():
        sub = df[df["ch_name"] == ch].set_index("time")["estimate"]
        curves[ch] = sub.reindex(times).values.astype(float)

        if dim_idx_2 is not None and diff is False:
            sub_2 = df_2[df_2["ch_name"] == ch].set_index("time")["estimate"]
            curves_2[ch] = sub_2.reindex(times).values.astype(float)

        if sig_dir is not None:
            sig = df_sig[df_sig["ch_name"] == ch].set_index("time")["sig_mask"]
            sig_mask[ch] = sig.reindex(times).values.astype(bool)


    fig = plt.figure(figsize=(10, 8))
    subplot_size = 0.06
    for ch in curves:
        # Extract this channel’s normalized x, y (0 ≤ x,y ≤ 1)
        x_center = float(df.loc[df["ch_name"] == ch, "x"].iloc[0])
        y_center = float(df.loc[df["ch_name"] == ch, "y"].iloc[0])
        left   = np.clip((x_center - subplot_size / 2),   0.0, 1.0 - subplot_size)
        bottom = np.clip((y_center - subplot_size / 2), 0.0, 1.0 - subplot_size)

        # Add an inset axes at [left, bottom, width, height]
        ax = fig.add_axes([left, bottom, subplot_size, subplot_size])
        if sig_dir is not None:
            ax.fill_between(times, min_est, max_est, where=sig_mask[ch], color='red', alpha=0.5)
        ax.axvline(0, color='black', linestyle='--', linewidth=0.7)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.7)
        tick_x   = np.arange(times.min(), times.max() + 1e-6, 0.1)   # −0.2 … 0.5, every 0.1 s
        tick_len = 0.05 * (max_est - min_est)                        # 5 % of the y-range
        ax.vlines(tick_x, -tick_len, tick_len, color='k', linewidth=0.4)
        ax.set_ylim(min_est, max_est)
        if dim_idx_2 is not None and diff is False:
            ax.plot(times, curves[ch], color="#005A9C", linewidth=1) #blue #005A9C
            ax.plot(times, curves_2[ch], color="#B14A00", linewidth=1) #orange #B14A00
        else:
            ax.plot(times, curves[ch], color=color, linewidth=1) #blue #005A9C

        # Remove all ticks/labels so it looks like a clean topomap
        ax.set_title(ch, fontsize=5, pad=-5)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_frame_on(False)

    fig.text(
        0.02, 0.02,
        f"Max β = {max_est:.3f}\nMin β = {min_est:.3f}", 
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.8)
    )
    plt.subplots_adjust(top=0.95, left=0.03, right=0.97, bottom=0.03)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out_dir, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _sig_mask_from_csv(sig_path, times, alpha=0.05, round_dec=6):
    s = pd.read_csv(sig_path, usecols=["time", "pval_bh"])
    # if multiple rows per time (e.g., multiple coefname), keep the most significant
    s = s.groupby("time", as_index=False)["pval_bh"].min()
    s["time_r"] = s["time"].round(round_dec)

    tt = np.asarray(times)
    tt_r = np.round(tt, round_dec)

    m = pd.DataFrame({"time_r": tt_r}).merge(s[["time_r", "pval_bh"]], on="time_r", how="left")
    return (m["pval_bh"].to_numpy() < alpha) & np.isfinite(m["pval_bh"].to_numpy())


def _draw_sig_bar(ax, times, sig_mask, y, color, lw=3):
    t = np.asarray(times)
    sig = np.asarray(sig_mask, dtype=bool)
    if sig.sum() == 0:
        return

    idx = np.where(sig)[0]
    # split into contiguous runs
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)

    for r in runs:
        ax.hlines(y, t[r[0]], t[r[-1]], color=color, linewidth=lw, clip_on=False, zorder=10)


def plot_single_event(
    input_folder,
    out_path,
    lowpass=50,
    channels=MAGS,
    dim_idx=all_dim_idx,
    dim_idx_2=None,
    sig_1=None,
    sig_2=None,
    color="#005A9C",
    spread="sem",
    ylim=None,
):
    """
    spread="sem" shades ±1 SEM around the group mean; spread="subjects" draws every
    participant's time course as a thin line in the same colour instead.
    """
    data_dict = import_data(input_folder, mode="both", lowpass=lowpass, channels=channels, dim_idx=all_dim_idx)
    signs = sensor_signs(input_folder, channels, lowpass=lowpass)

    def mean_sem(dim_idx_):
        subj = []

        for key, df_sub in data_dict.items():
            if key == "all":
                continue
            df = df_sub[df_sub["coefname"].isin(dim_idx_)]
            df = df[df["ch_name"].isin(channels)]

            # align the polarity of the sensors before averaging them (see sensor_signs)
            sign = signs[signs["sub"] == key].set_index("ch_name")["sign"]
            df = df.assign(estimate=df["estimate"] * df["ch_name"].map(sign))

            s = df.groupby("time")["estimate"].mean().sort_index()
            subj.append(s.rename(key))

        mat = pd.concat(subj, axis=1)
        all_s = mat.mean(axis=1)
        n = mat.notna().sum(axis=1).to_numpy()
        sem = (mat.std(axis=1, ddof=1) / np.sqrt(n)).to_numpy()

        return all_s.index.to_numpy(), all_s.to_numpy(), sem, mat

    def print_peak_group_locked(name, t, m, mat):
        print(f"\n{name} peak (group-locked):")

        if np.all(np.isnan(m)):
            print("  all values are NaN")
            return

        # group absolute peak
        i_peak = np.nanargmax(np.abs(m))
        t_peak = t[i_peak]
        group_val = m[i_peak]

        subj_vals = mat.iloc[i_peak].to_numpy()

        subj_vals = subj_vals[np.isfinite(subj_vals)]

        if len(subj_vals) == 0:
            print("  no valid subject data")
            return

        print(
            f"  peak={group_val:.6g} at {t_peak:.6g}; "
            f"subjects={np.mean(subj_vals):.6g} ± {np.std(subj_vals, ddof=1):.6g}"
        )

    t1, m1, se1, mat1 = mean_sem(dim_idx)
    print_peak_group_locked("Line 1", t1, m1, mat1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.axhline(0, color="black", linewidth=1)

    def draw_spread(t, m, se, mat, c):
        if spread == "subjects":
            ax.plot(t, mat.to_numpy(), color=c, linewidth=0.6, alpha=0.6, zorder=1.5)
        else:
            ax.fill_between(t, m - se, m + se, color=c, alpha=0.25, linewidth=0)

    c1, c2 = color, "#B14A00"
    ax.plot(t1, m1, color=c1, linewidth=2, zorder=3)
    draw_spread(t1, m1, se1, mat1, c1)

    t2 = None
    if dim_idx_2 is not None:
        t2, m2, se2, mat2 = mean_sem(dim_idx_2)
        print_peak_group_locked("Line 2", t2, m2, mat2)

        ax.plot(t2, m2, color=c2, linewidth=2, zorder=3)
        draw_spread(t2, m2, se2, mat2, c2)

    if ylim is not None:
        ax.set_ylim(ylim)
    y0, y1 = ax.get_ylim()
    ybar1 = y1 - 0.03 * (y1 - y0)
    ybar2 = y1 - 0.06 * (y1 - y0)

    if sig_1 is not None:
        sigmask1 = _sig_mask_from_csv(sig_1, t1, alpha=0.05)
        _draw_sig_bar(ax, t1, sigmask1, ybar1, c1, lw=3)

    if sig_2 is not None and t2 is not None:
        sigmask2 = _sig_mask_from_csv(sig_2, t2, alpha=0.05)
        _draw_sig_bar(ax, t2, sigmask2, ybar2, c2, lw=3)

    ax.set_xlabel("time")
    ax.set_ylabel("estimate")
    ax.set_title("Estimates for selected sensors and dimensions", fontsize=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved plot to {out_path}")


def plot_topo_pred(input_folder, out_dir, lowpass=None, dim_idx=None, time_min=0.1, time_max=0.2, title=None, vmax=0.004):
    """Topography of the absolute group-mean beta, averaged over the time window."""
    data_dict = import_data(input_folder, mode='channel', lowpass=lowpass, dim_idx=dim_idx)
    df = data_dict['all']
    df['estimate'] = df['estimate'].abs()

    wmask = (df['time'] >= time_min) & (df['time'] <= time_max)
    dfw = df.loc[wmask].copy()

    # group by channel name and average over the window
    mean_series = []
    for ch, g in dfw.groupby('ch_name', sort=False):
        mean_series.append((ch, float(g['estimate'].mean())))

    mean_df = pd.DataFrame(mean_series, columns=['ch_name', 'mean_abs']).set_index('ch_name')

    # --- build a single, aligned table (fixes mismatched order) ---
    pos_df = df.groupby('ch_name')[['x', 'y']].first()             # one row per channel
    merged = pos_df.merge(mean_df, left_index=True, right_index=True, how='inner')

    # (optional) handle NaNs in positions so plot_topomap won’t choke
    merged[['x','y']] = merged[['x','y']].apply(
        lambda c: c.fillna(c.mean())
    )
    merged['mean_abs'] = merged['mean_abs'].fillna(0.0)  # keep your 0..max scale

    # center+scale to unit circle (helps interpolation but not strictly required)
    pos = merged[['x','y']].to_numpy(dtype=float)
    pos = pos - pos.mean(axis=0)
    norm = np.max(np.linalg.norm(pos, axis=1))
    if norm > 0:
        pos = pos / norm

    vals = merged['mean_abs'].to_numpy(dtype=float)

    # ---- make the topomap ----
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im, cn = mne.viz.plot_topomap(data=vals, pos=pos, axes=ax, cmap='inferno', contours=6, names=None, show=False, sensors=True)
    im.set_clim(vmin=0.0, vmax=vmax)
    print(float(np.nanmax(vals)))
    cb = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("absolute Unfold betas (mean over the window)")
    ax.set_title(title)
    plt.savefig(out_dir, dpi=200, bbox_inches='tight')
    plt.close(fig)
