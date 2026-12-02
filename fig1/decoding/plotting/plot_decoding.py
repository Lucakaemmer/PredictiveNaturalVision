import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import h5py
from pathlib import Path
import sys
from tslearn.metrics import dtw
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from scipy.signal import find_peaks
from scipy.stats import fisher_exact
from math import isqrt
from sklearn.metrics import silhouette_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from const import (
    DIMENSIONS, TIME_FROM, TIME_TO, MEG_DIR, MEG_DIR_OUT, EVENT_TYPE,
    SMOOTH, cluster_visual, cluster_semantic
)

nDims = len(DIMENSIONS)

if SMOOTH:
    results_dir = f"{MEG_DIR_OUT}/results_decoding_smooth"
    plots_dir = f"{MEG_DIR_OUT}/plots_smooth/decoding"
else:
    results_dir = f"{MEG_DIR_OUT}/results_decoding"
    plots_dir = f"{MEG_DIR_OUT}/plots/decoding"

Path(f"{plots_dir}/all_sensors").mkdir(parents=True, exist_ok=True)

SMOOTH_W = 10  # samples; 20 ms at 500 Hz


def smooth(x, w=SMOOTH_W):
    """
    Causal moving average: every time point is the mean of the current and the w - 1 preceding samples
    (the first samples are averaged over the samples available so far).
    """
    x = np.asarray(x, float)
    if w is None or w <= 1:
        return x
    w = int(w)
    csum = np.cumsum(np.insert(x, 0, 0.0))
    stop = np.arange(1, len(x) + 1)
    start = np.maximum(stop - w, 0)
    return (csum[stop] - csum[start]) / (stop - start)


def plot_decoding_correlation_grid(sensors, sort=False):
    correlations_dict = import_data(f"{results_dir}/{sensors}")
    average_correlation = compute_average_correlation(correlations_dict)
    average_dim_correlation = [smooth(ts, SMOOTH_W) for ts in np.array_split(average_correlation, nDims)]
    timepoints = get_timepoints()

    if sort:
        indices = sorted(
            range(len(average_dim_correlation)),
            key=lambda i: max(average_dim_correlation[i]),
            reverse=True,
        )
    else:
        indices = range(nDims)

    a = isqrt(nDims)
    while nDims % a:
        a -= 1
    rows, cols = a, nDims // a

    fig, axes = plt.subplots(nrows=rows, ncols=cols, figsize=(17.5, 14))
    axes = axes.flatten()

    for d, dim in enumerate(indices):
        ax = axes[d]
        for label, df in correlations_dict.items():
            filtered_df = df[df["Dimension"] == dim]
            ax.plot(timepoints, smooth(filtered_df["Correlation"], SMOOTH_W), label=label, linewidth=0.5)

        ax.plot(timepoints, average_dim_correlation[dim], label="average", linewidth=2, color="black")
        ax.set_title(f"{DIMENSIONS[dim]}", fontsize=12)
        ax.set_ylim((-0.05, 0.05) if EVENT_TYPE == "sacc-fix" else (0, 0.20))
        ax.axvline(x=0, color="black", linestyle="--", linewidth=2)

    plt.tight_layout()
    suffix = "_sorted" if sort else ""
    plt.savefig(f"{plots_dir}/{sensors}/_decoding_results_grid{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close()


def import_data(directory):
    directory = Path(directory)
    correlations_dict = {
        file.stem: pd.read_csv(file).sort_values(["Dimension", "Time Window"]).reset_index(drop=True)
        for file in directory.glob("*.csv")
    }
    return correlations_dict


def get_timepoints():
    if EVENT_TYPE == "sacc-fix":
        file_path = f"{MEG_DIR}/as01/sensor/erf/filter_0.2_200/ica/as01a_population_codes_fixation_500hz_masked_False.h5"
    else:
        file_path = f"{MEG_DIR}/as01/sensor/erf/filter_0.2_200/ica/as01a_population_codes_{EVENT_TYPE}_500hz_masked_False.h5"

    with h5py.File(file_path, "r") as h5_file:
        timepoints = h5_file.attrs["times"]

    return timepoints[(timepoints >= TIME_FROM) & (timepoints <= TIME_TO)]


def compute_average_correlation(correlations_dict):
    all_correlations = [df["Correlation"].values for df in correlations_dict.values()]
    return np.vstack(all_correlations).mean(axis=0)


def zscore_per_dimension(df):
    df = df.sort_values(["Dimension", "Time Window"]).copy()

    def _zs(g):
        x = g["Correlation"].to_numpy(float)
        s = x.std()
        g["Correlation"] = (x - x.mean()) / (s if s > 0 else 1.0)
        return g

    return df.groupby("Dimension", group_keys=False).apply(_zs)


def average_across_subjects(correlations_dict, zscore=False):
    dfs = []

    for df in correlations_dict.values():
        df = df[["Dimension", "Time Window", "Correlation"]].copy()
        if zscore:
            df = zscore_per_dimension(df)
        dfs.append(df)

    big = pd.concat(dfs, ignore_index=True)
    return (
        big.groupby(["Dimension", "Time Window"], as_index=False)["Correlation"]
        .mean()
        .sort_values(["Dimension", "Time Window"])
    )


def subject_curves_by_dimension(correlations_dict, dimensions, zscore=True):
    """
    Returns {dim: array(n_subjects, n_timepoints)} for the surviving dimensions.
    Used to plot mean ± SEM across subjects for each dimension-level curve.
    """
    out = {dim: [] for dim in dimensions}

    for df in correlations_dict.values():
        df = df[["Dimension", "Time Window", "Correlation"]].copy()
        if zscore:
            df = zscore_per_dimension(df)

        for dim in dimensions:
            ts = (
                df[df["Dimension"] == dim]
                .sort_values("Time Window")["Correlation"]
                .to_numpy(float)
            )
            out[dim].append(smooth(ts, SMOOTH_W))

    return {dim: np.vstack(curves) for dim, curves in out.items()}


def compute_DTW_clustering(sensors, thr=0.05, method="complete", n_clusters=2):
    """
    Hierarchical clustering of the decoding time courses on pairwise DTW distances.

    Dimensions whose subject-averaged decoding curve peaks below `thr` are excluded. The clustered time
    courses are z-scored per subject and dimension, averaged across subjects and smoothed with a causal
    moving average of 20 ms.
    """
    correlations_dict = import_data(f"{results_dir}/{sensors}")

    avg_raw = average_across_subjects(correlations_dict, zscore=False)
    avg_z = average_across_subjects(correlations_dict, zscore=True)

    time_series_dict = {}
    all_dims = avg_raw["Dimension"].unique()

    for dim in all_dims:
        ts_raw = (
            avg_raw[avg_raw["Dimension"] == dim]
            .sort_values("Time Window")["Correlation"]
            .to_numpy(float)
        )

        if ts_raw.max() >= thr:
            ts_z = (
                avg_z[avg_z["Dimension"] == dim]
                .sort_values("Time Window")["Correlation"]
                .to_numpy(float)
            )
            time_series_dict[dim] = smooth(ts_z, SMOOTH_W)

    dimensions = list(time_series_dict.keys())
    n_series = len(dimensions)

    if n_series == 0:
        raise ValueError(f"No dimensions reach threshold {thr}")

    time_series_list = [time_series_dict[dim] for dim in dimensions]
    distance_matrix = np.zeros((n_series, n_series))

    for i in range(n_series):
        for j in range(i + 1, n_series):
            dist = dtw(time_series_list[i], time_series_list[j])
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist

    condensed_dist_matrix = squareform(distance_matrix)
    # DTW is not a Euclidean metric, so ward/centroid/median linkage are not
    # well defined on this matrix; complete linkage works on any dissimilarity.
    Z = linkage(condensed_dist_matrix, method=method)

    for k in range(2, 6):
        labels = fcluster(Z, t=k, criterion="maxclust")
        score = silhouette_score(distance_matrix, labels, metric="precomputed")
        sizes = sorted(np.bincount(labels)[1:], reverse=True)
        print(f"n={k}: silhouette={score:.3f} sizes={sizes}")

    max_distance = np.max(Z[:, 2]) / 2
    print(max_distance)

    clusters = fcluster(Z, t=n_clusters, criterion="maxclust")
    cluster_dict = dict(zip(dimensions, clusters))

    return Z, cluster_dict, time_series_dict, dimensions, distance_matrix


def plot_clustered_decoding(sensors, thr=0.05, method="complete", n_clusters=2):
    Z, cluster_dict, time_series_dict, dimensions, dist_mat = compute_DTW_clustering(
        sensors, thr=thr, method=method, n_clusters=n_clusters
    )

    unique_clusters = np.unique(list(cluster_dict.values()))

    for c in unique_clusters:
        members = sorted([d for d, cl in cluster_dict.items() if cl == c], key=int)
        print(f"cluster {c}:", members)

    # Dendrogram with dimension names (blue: high-level, red: low-level)
    dim_labels = [DIMENSIONS[int(d)] for d in dimensions]

    plt.figure(figsize=(3, 10))
    dendrogram(Z, labels=dim_labels, orientation="right")

    ax = plt.gca()
    label_to_dim = {DIMENSIONS[int(d)]: int(d) for d in dimensions}

    for tick in ax.get_yticklabels():
        dim = label_to_dim[tick.get_text()]
        if dim in cluster_semantic:
            tick.set_color("blue")
        elif dim in cluster_visual:
            tick.set_color("red")
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Dimension")
    plt.ylabel("DTW Distance")
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.savefig(f"{plots_dir}/{sensors}/cluster_dendrogram.png", dpi=300, bbox_inches="tight")
    plt.close()

    print_cluster_peak_stats(
        sensors, thr=thr, prominence=0.1, distance=None, window=10,
        method=method, n_clusters=n_clusters,
    )


def print_cluster_peak_stats(sensors, thr=0.05, prominence=0.1, distance=None, window=10,
                             method="complete", n_clusters=2):
    """
    Prints local peaks of each black cluster-average curve.

    For each cluster:
    - computes one cluster-average curve per subject
    - averages those subject-level curves to reconstruct the black curve
    - finds local peaks in the black curve
    - for each group peak, finds each subject's local peak time nearby
    - reports SD of peak timing across subjects

    Parameters
    ----------
    sensors : str
        Sensor folder, e.g. "all_sensors".
    thr : float
        Raw correlation threshold used before DTW clustering.
    prominence : float
        Minimum prominence for local peaks in the black group-average curve.
    distance : int or None
        Minimum distance between detected peaks, in samples.
    window : int
        Search window around each group peak, in samples, for subject-level peak timing.
    """
    _, cluster_dict, _, dimensions, _ = compute_DTW_clustering(
        sensors, thr=thr, method=method, n_clusters=n_clusters
    )

    correlations_dict = import_data(f"{results_dir}/{sensors}")
    timepoints = get_timepoints()
    subject_curves = subject_curves_by_dimension(correlations_dict, dimensions, zscore=True)

    for cluster in sorted(set(cluster_dict.values())):
        subj_cluster_curves = []

        for s in range(len(correlations_dict)):
            curves = [subject_curves[dim][s] for dim, cl in cluster_dict.items() if cl == cluster]
            subj_cluster_curves.append(np.vstack(curves).mean(axis=0))

        subj_cluster_curves = np.vstack(subj_cluster_curves)
        cluster_mean = subj_cluster_curves.mean(axis=0)
        peaks, props = find_peaks(cluster_mean, prominence=prominence, distance=distance)

        print(f"Cluster {cluster}")
        print(f"  Number of dimensions: {sum(cl == cluster for cl in cluster_dict.values())}")
        print(f"  Number of subjects:   {subj_cluster_curves.shape[0]}")

        if len(peaks) == 0:
            peaks = np.array([int(np.argmax(cluster_mean))])
            props = {"prominences": np.array([np.nan])}
            print("  No local peaks found with current prominence; reporting global maximum instead.")

        order = np.argsort(cluster_mean[peaks])[::-1]

        for rank, idx in enumerate(order, 1):
            peak = int(peaks[idx])
            group_peak_time = timepoints[peak]

            lo = max(0, peak - window)
            hi = min(len(cluster_mean), peak + window + 1)

            subj_peak_times = []
            subj_peak_values = []

            for s in range(subj_cluster_curves.shape[0]):
                curve = subj_cluster_curves[s]
                subj_peak = lo + int(np.argmax(curve[lo:hi]))
                subj_peak_times.append(timepoints[subj_peak])
                subj_peak_values.append(curve[subj_peak])

            subj_peak_times = np.asarray(subj_peak_times)
            subj_peak_values = np.asarray(subj_peak_values)

            print(f"  Peak {rank}")
            print(f"    Group peak time:       {group_peak_time:.4f} s")
            print(f"    Mean subject time:     {subj_peak_times.mean():.4f} s")
            print(f"    SD subject time:       {subj_peak_times.std(ddof=1):.4f} s")
            print(f"    Subject peak times:    {np.round(subj_peak_times, 4)}")
            print(f"    Group peak value:      {cluster_mean[peak]:.4f}")
            print(f"    Mean subject value:    {subj_peak_values.mean():.4f}")
            print(f"    SD subject value:      {subj_peak_values.std(ddof=1):.4f}")
            print(f"    Prominence:            {props['prominences'][idx]:.4f}")


def print_cluster_composition(sensors, thr=0.05, method="complete", n_clusters=2):
    """
    Low-/high-level composition of the two clusters.

    Prints the 2 x 2 table (cluster x dimension group), the share of dimensions that follow the pattern
    "high-level dimensions in the cluster with the larger share of high-level dimensions, low-level
    dimensions in the other cluster", the odds ratio and Fisher's exact test (two-sided and one-sided).
    """
    _, cluster_dict, _, dimensions, _ = compute_DTW_clustering(
        sensors, thr=thr, method=method, n_clusters=n_clusters
    )

    counts = {}
    for cluster in sorted(set(cluster_dict.values())):
        members = [int(d) for d, cl in cluster_dict.items() if cl == cluster]
        n_high = sum(d in cluster_semantic for d in members)
        n_low = sum(d in cluster_visual for d in members)
        counts[cluster] = (n_high, n_low)
        print(f"Cluster {cluster}: {n_high} high-level, {n_low} low-level dimensions")

    first, second = sorted(counts, key=lambda c: counts[c][0] / sum(counts[c]), reverse=True)
    table = [list(counts[first]), list(counts[second])]
    share = (table[0][0] + table[1][1]) / len(dimensions)
    odds_ratio, p_two_sided = fisher_exact(table, alternative="two-sided")
    _, p_one_sided = fisher_exact(table, alternative="greater")

    print(f"Table [[high, low] in cluster {first}, [high, low] in cluster {second}]: {table}")
    print(f"Dimensions following the pattern: {100 * share:.1f} %")
    print(f"Fisher's exact test: odds ratio = {odds_ratio:.2f}, p = {p_two_sided:.3f} (two-sided), p = {p_one_sided:.3f} (one-sided)")


SUBJECT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def plot_cluster_timecurves_subjects(sensors, thr=0.05, method="complete", n_clusters=2):
    """
    Cluster time curves with one line per participant (cluster_timecurves_subjects.png).

    Coloured lines: for every participant, the mean of the z-scored, smoothed decoding curves of
    the cluster's dimensions; band = SEM across those dimensions.
    Black line: mean across participants; band = SEM across the cluster's dimensions, each
    dimension first averaged over participants.
    """
    _, cluster_dict, _, dimensions, _ = compute_DTW_clustering(
        sensors, thr=thr, method=method, n_clusters=n_clusters
    )

    correlations_dict = import_data(f"{results_dir}/{sensors}")
    subject_curves = subject_curves_by_dimension(correlations_dict, dimensions, zscore=True)

    # participants in alphabetical order, whatever order the result files were read in
    names = list(correlations_dict.keys())
    subject_order = [names.index(name) for name in sorted(names)]

    timepoints = get_timepoints()
    unique_clusters = np.unique(list(cluster_dict.values()))

    plt.figure(figsize=(10, 10))
    for i, cluster in enumerate(unique_clusters, 1):
        plt.subplot(len(unique_clusters), 1, i)

        # (n_dimensions, n_subjects, n_timepoints)
        curves = np.stack([subject_curves[dim] for dim, cl in cluster_dict.items() if cl == cluster])
        n_dims = curves.shape[0]

        for s, color in zip(subject_order, SUBJECT_COLORS):
            mean = curves[:, s].mean(axis=0)
            sem = curves[:, s].std(axis=0, ddof=1) / np.sqrt(n_dims)

            plt.plot(timepoints, mean, color=color, linewidth=1.5)
            plt.fill_between(timepoints, mean - sem, mean + sem, color=color, alpha=0.15, linewidth=0)

        dim_means = curves.mean(axis=1)
        cluster_mean = dim_means.mean(axis=0)
        cluster_sem = dim_means.std(axis=0, ddof=1) / np.sqrt(n_dims)

        plt.fill_between(timepoints, cluster_mean - cluster_sem, cluster_mean + cluster_sem,
                         color="black", alpha=0.2, linewidth=0)
        plt.plot(timepoints, cluster_mean, color="black", linewidth=3.5)

        plt.axvline(x=0, color="black", linestyle="--", linewidth=2)
        plt.xlim(-0.2, 0.5)
        plt.title(f"Cluster {cluster}")

        ax = plt.gca()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{plots_dir}/{sensors}/cluster_timecurves_subjects.png", dpi=300, bbox_inches="tight")
    plt.close()
