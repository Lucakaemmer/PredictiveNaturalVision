"""Figure 2 (sensor level): combined betas, sign alignment, statistics and plots.

Needs the session-wise Unfold betas in  UNFOLD_ROOT/betas/betas_spose/raw  (see ../unfold_model).
"""
import os
from plot_unfold import combine_files, plot_topo_timeseries, plot_single_event, plot_topo_pred
from test_unfold import plot_sig_heatmap_single, lme_test
from const import UNFOLD_ROOT, cluster_visual, cluster_semantic


version = 'spose'
beta_folder = f'{UNFOLD_ROOT}/betas/betas_{version}'
plot_folder = f'{UNFOLD_ROOT}/plots/plots_{version}'
results_folder = f'{UNFOLD_ROOT}/results/results_{version}'
sign_table = f'{results_folder}/sign_table.csv'
os.makedirs(plot_folder, exist_ok=True)
os.makedirs(results_folder, exist_ok=True)

print(f"Running analyses for {version}")


## Prepare Data ###
# One file per participant: sessions averaged, every dimension sign-aligned to the intercept.
# Also writes the intercept of every participant and the table of signs used by the statistics.
combine_files(f'{beta_folder}/raw', beta_folder, sign_table)


### Plot averaged ERPs ###  (panel D: 10 posterior and 10 anterior sensors)
channels = ["MEG2141", "MEG1931", "MEG1741", "MEG1731", "MEG1711", "MEG2131", "MEG2331", "MEG2541", "MEG2511", "MEG2531"]
plot_single_event(beta_folder, f"{plot_folder}/occ_sem_vis.png", channels=channels, dim_idx=cluster_semantic, dim_idx_2=cluster_visual, ylim=(-0.006, 0.006))

channels = ["MEG1511", "MEG0141", "MEG0131", "MEG0111", "MEG0121", "MEG2611", "MEG1431", "MEG1441", "MEG1421", "MEG1411"]
plot_single_event(beta_folder, f"{plot_folder}/front_sem_vis.png", channels=channels, dim_idx=cluster_semantic, dim_idx_2=cluster_visual, ylim=(-0.006, 0.006))


## Plot Topo ERPs ###
plot_topo_timeseries(beta_folder, f"{plot_folder}/topomap_timeseries_sem_vis.png", lowpass=50, dim_idx=cluster_semantic, dim_idx_2=cluster_visual, title=f"β time-courses for high-level vs. low-level dimensions")


# Calculate Stats and plot topostats ###  (panel E; the panel shows the bins from -200 to 400 ms)
lme_test(beta_folder, f"{results_folder}", sign_table, dim_idx=cluster_semantic, title="sem")
plot_sig_heatmap_single(f"{results_folder}/results_sem_channel.csv", f"{plot_folder}/sig_heatmap_sem.png", color="#005A9C", tmax=0.4)

lme_test(beta_folder, f"{results_folder}", sign_table, dim_idx=cluster_visual, title="vis")
plot_sig_heatmap_single(f"{results_folder}/results_vis_channel.csv", f"{plot_folder}/sig_heatmap_vis.png", color="#B14A00", tmax=0.4)

# high-level minus low-level
lme_test(beta_folder, f"{results_folder}", sign_table, dim_idx=cluster_semantic, dim_idx_2=cluster_visual, title="sem-vis")
plot_sig_heatmap_single(f"{results_folder}/results_sem-vis_channel.csv", f"{plot_folder}/sig_heatmap_sem-vis.png", tmax=0.4)


## Plot topo heatmaps ###  (panel C)
plot_topo_pred(beta_folder, f"{plot_folder}/topopred_sem.png", lowpass=50, dim_idx=cluster_semantic, time_min=-0.1, time_max=0.05, title=f"High-level dimensions, predictive window (-100 to 50 ms)", vmax=0.003)
plot_topo_pred(beta_folder, f"{plot_folder}/topopred_vis.png", lowpass=50, dim_idx=cluster_visual, time_min=-0.1, time_max=0.05,  title=f"Low-level dimensions, predictive window (-100 to 50 ms)", vmax=0.003)
plot_topo_pred(beta_folder, f"{plot_folder}/topopeak_sem.png", lowpass=50, dim_idx=cluster_semantic, time_min=0.1, time_max=0.25, title=f"High-level dimensions, peak window (100 to 250 ms)", vmax=0.004)
plot_topo_pred(beta_folder, f"{plot_folder}/topopeak_vis.png", lowpass=50, dim_idx=cluster_visual, time_min=0.1, time_max=0.25,  title=f"Low-level dimensions, peak window (100 to 250 ms)", vmax=0.004)
