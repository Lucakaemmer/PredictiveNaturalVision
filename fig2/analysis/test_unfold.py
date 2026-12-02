from const import AVS_ROOT, MAGS, SUBJECTS, SESSIONS, all_dim_idx
import os
import numpy  as np
import pandas as pd
import mne
from tqdm import tqdm
from plot_unfold import lowpass_data
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def lme_test(input_folder, out_dir, sign_table, channels=MAGS, dim_idx=all_dim_idx, dim_idx_2=None, title=None):
    """
    Mixed model (estimate ~ 1, random intercept per subject, 5 subjects x 10 sessions, maximum likelihood)
    on the mean beta of the dimensions in dim_idx, per sensor and 50 ms bin; BH / BY correction over all
    tests of the call (sensors x time bins).
    dim_idx_2: test the difference  mean(dim_idx) - mean(dim_idx_2)  instead.

    Before the dimensions are averaged, the session-level betas are low-pass filtered (50 Hz, causal) and
    sign-aligned to the intercept: every dimension is multiplied by the sign that plot_unfold.combine_files
    wrote to `sign_table` for this subject (-1 if the beta map of the dimension correlates negatively with
    the beta map of the intercept).
    """
    all_data = []
    raw_path = f"{AVS_ROOT}/population_codes/as01/sensor/erf/filter_0.2_200/ica/as01a_raws_annotated.fif"
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
    ch_names = np.array(raw.ch_names)[mne.pick_types(raw.info, meg='mag')]   # magnetometers, in the order of the betas
    signs = pd.read_csv(sign_table)

    for sub in tqdm(SUBJECTS, desc="Importing data"):
        sign = signs[signs['subject'] == sub].set_index('dimension')['sign']
        for sess in SESSIONS:
            path = os.path.join(input_folder, f"raw/betas_{sub}{sess}.csv")
            if not os.path.isfile(path):
                print(f"File {path} does not exist, skipping...")
                continue
            df = pd.read_csv(path)
            df = df.drop(columns='eventname')
            df = df[df['coefname'].astype(str).str.startswith("Dim")]
            df['channel'] -= 1
            df["ch_name"] = df["channel"].apply(lambda idx: ch_names[int(idx)])
            df['coefname'] = (df['coefname'].str.extract(r'Dim(\d+)', expand=False).astype(int).sub(1))
            df = df[df['ch_name'].isin(channels)]
            df = df[df['coefname'].isin(list(dim_idx) + list(dim_idx_2 or []))]

            # low-pass filter the whole estimated time course, then keep the analysis window
            df = lowpass_data(df, hz=50, downsample=False)
            df = df.query("-0.2 <= time <= 0.5").reset_index(drop=True)

            # --- sign alignment to the intercept ---
            df['estimate'] = df['estimate'] * df['coefname'].map(sign)

            # --- average the dimensions ---
            keys = ['time', 'ch_name']
            if dim_idx_2 is None:
                df = (df.groupby(keys, as_index=False)['estimate'].mean())
            else:
                df_1 = (df[df['coefname'].isin(dim_idx)].groupby(keys, as_index=False)['estimate'].mean())
                df_2 = (df[df['coefname'].isin(dim_idx_2)].groupby(keys, as_index=False)['estimate'].mean())
                df = df_1.merge(df_2, on=keys, suffixes=('', '_2'))
                df['estimate'] = df['estimate'] - df['estimate_2']
                df = df.drop(columns='estimate_2')
            df['sub'] = sub
            df['sess'] = sess
            all_data.append(df)
    df_all = pd.concat(all_data, ignore_index=True)

    # Bin data
    bin_size = 0.05  # 50 ms
    edges = np.arange(-0.2, 0.5 + bin_size, bin_size)          # 15 edges
    centers = edges[:-1] + bin_size / 2                        # 14 bin centers
    df_all['time_bin'] = pd.cut(df_all['time'], bins=edges, labels=np.round(centers, 3), include_lowest=True).astype(float)
    df_all = (df_all.groupby(['sub', 'sess', 'ch_name', 'time_bin'], as_index=False)['estimate'].mean().rename(columns={'time_bin': 'time'}))

    group_cols = ['ch_name','time']
    results = []
    for (ch_name, time), df in tqdm(df_all.groupby(group_cols), total=df_all.groupby(group_cols).ngroups):
        md = smf.mixedlm("estimate ~ 1", df, groups=df["sub"])
        mdf = md.fit(reml=False)

        beta = float(mdf.params['Intercept'])
        p_two = float(mdf.pvalues['Intercept'])

        results.append({
            'coefname': title,
            'ch_name':  ch_name,
            'time':     time,
            'beta':     beta,
            'pval':     p_two
        })

    df_results = pd.DataFrame(results)
    reject_bh, pval_bh, _, _ = multipletests(df_results['pval'].values, alpha=0.05, method='fdr_bh')
    df_results['pval_bh'] = pval_bh
    reject_by, pval_by, _, _ = multipletests(df_results['pval'].values, alpha=0.05, method='fdr_by')
    df_results['pval_by'] = pval_by
    df_results.to_csv(f'{out_dir}/results_{title}_channel.csv', index=False)


def plot_sig_heatmap_single(input_dir, out_dir, color='green', alpha=0.05, tmin=None, tmax=None):
    """
    One sensor map per time bin of the results file; sensors with BH-corrected p < alpha are coloured.
    tmin / tmax: only the bins whose centre lies between them are drawn (the tests and their correction
    are not affected).
    """
    df = pd.read_csv(input_dir)
    df = df[df['ch_name'].isin(MAGS)].copy()
    df['sig_mask'] = df['pval_bh'] < alpha

    raw_path = f"{AVS_ROOT}/population_codes/as01/sensor/erf/filter_0.2_200/ica/as01a_raws_annotated.fif"
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
    layout = mne.channels.find_layout(raw.info, ch_type="meg")
    pos2d = {name: xy for name, xy in zip(layout.names, layout.pos)}

    df = df[df["ch_name"].isin(pos2d.keys())].copy()
    df["x"] = df["ch_name"].map(lambda nm: pos2d[nm][0])
    df["y"] = df["ch_name"].map(lambda nm: pos2d[nm][1])

    # one panel per time bin already in the CSV
    agg = (df.groupby(['time', 'ch_name'], as_index=False)
             .agg({'sig_mask': 'any', 'x': 'first', 'y': 'first'}))

    times = sorted(agg['time'].unique())
    if tmin is not None:
        times = [t for t in times if t >= tmin]
    if tmax is not None:
        times = [t for t in times if t <= tmax]
    n_times = len(times)

    fig, axes = plt.subplots(1, n_times, figsize=(2.5 * n_times, 3), squeeze=False)
    for ax, t in zip(axes.flat, times):
        chunk = agg[agg['time'] == t]

        notsig = chunk[~chunk['sig_mask']]
        ax.scatter(notsig['x'], notsig['y'], s=20, c='lightgrey',
                   edgecolors='k', linewidth=0.3)

        sig = chunk[chunk['sig_mask']]
        ax.scatter(sig['x'], sig['y'], s=40, c=color,
                   edgecolors='k', linewidth=0.5)

        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f"{t:.3f}s", fontsize=25)

    fig.suptitle("Significant heatmaps", y=1.02, fontsize=30)
    plt.tight_layout()
    fig.savefig(out_dir, dpi=300, bbox_inches='tight')
    plt.close(fig)
