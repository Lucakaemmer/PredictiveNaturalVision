"""Figure 4 (GPN prediction error, sensor level): combined betas, statistics and plots.

Needs the session-wise Unfold betas of the model with the c_dist predictor in
UNFOLD_ROOT/betas/betas_gpn_spose/raw  (see ../unfold_model).
"""
import os
from plot_unfold import combine_files, plot_single_event, plot_topo_pred
from test_unfold import plot_sig_heatmap_single, lme_test
from const import UNFOLD_ROOT


version = 'gpn_spose'
beta_folder = f'{UNFOLD_ROOT}/betas/betas_{version}'
plot_folder = f'{UNFOLD_ROOT}/plots/plots_{version}'
results_folder = f'{UNFOLD_ROOT}/results/results_{version}'
os.makedirs(plot_folder, exist_ok=True)
os.makedirs(results_folder, exist_ok=True)

print(f"Running analyses for {version}")


## Prepare Data ###
combine_files(f'{beta_folder}/raw', beta_folder)


### Plot averaged ERPs ###  (panel D; the ten posterior sensors of Fig. 2D)
channels = ["MEG2141", "MEG1931", "MEG1741", "MEG1731", "MEG1711", "MEG2131", "MEG2331", "MEG2541", "MEG2511", "MEG2531"] 
lme_test(beta_folder, f"{results_folder}", channels=channels, title=f"c_dist_occ", average_channels=True)
plot_single_event(beta_folder, f"{plot_folder}/occ_c_dist_new.png", channels=channels, sig_1=f"{results_folder}/results_c_dist_occ.csv", color="green")


## Plot topo heatmaps ###  (panel E)
plot_topo_pred(beta_folder, f"{plot_folder}/topopeak_3.png", lowpass=50, time_min=0.4, time_max=0.6, title=f"GPN prediction error (400 to 600 ms)", vmax=0.015)


# Calculate Stats and plot topostats ###  (panel F; the panel shows the bins from 0 to 700 ms)
lme_test(beta_folder, f"{results_folder}", title="c_dist", average_channels=False)
plot_sig_heatmap_single(f"{results_folder}/results_c_dist_channel.csv", f"{plot_folder}/sig_heatmap_c_dist.png", tmin=0.0, tmax=0.7)
