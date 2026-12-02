"""Fig. 1, step 2: clustering of the decoding time courses and plots.

Reads   <DATA_ROOT>/fixation_112/results_decoding/all_sensors/as0X_correlations.csv   (01_run_decoding.py)
Writes  <DATA_ROOT>/fixation_112/plots/decoding/all_sensors/
            _decoding_results_grid_sorted.png   decoding curve of every dimension, sorted by peak
            cluster_dendrogram.png              DTW dendrogram of the decoding curves
            cluster_timecurves_subjects.png     cluster time courses, one line per participant
"""
from plotting.plot_decoding import (
    plot_decoding_correlation_grid,
    plot_clustered_decoding,
    plot_cluster_timecurves_subjects,
    print_cluster_composition,
)


plot_decoding_correlation_grid("all_sensors", sort=True)
plot_clustered_decoding("all_sensors", thr=0.05, method="complete")
plot_cluster_timecurves_subjects("all_sensors", thr=0.05, method="complete")
print_cluster_composition("all_sensors", thr=0.05, method="complete")
