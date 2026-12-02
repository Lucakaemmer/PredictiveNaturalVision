# Humans predictively process high-level information during active natural vision

Analysis code for the paper, organised by figure.

| Folder | Analysis |
|---|---|
| `fig1/decoding` | Decoding of the SPoSE dimensions from the MEG signal around fixation onset; DTW clustering of the decoding time courses |
| `fig2` | Linear deconvolution (Unfold) at the sensor level: event files, model, sign alignment, statistics, plots |
| `fig3` | Source reconstruction (LCMV beamformer), deconvolution on the source time courses, region-of-interest statistics |
| `fig4` | GPN prediction error: control features, deconvolution model, statistics, plots |

The scripts take the data locations from three environment variables: `PNV_AVS_ROOT` (AVS dataset,
https://registry.opendata.aws/avs/), `PNV_DATA_ROOT` (derived data) and `PNV_UNFOLD_ROOT` (event files,
betas, results and plots of the deconvolution analyses).

Python 3.10 with MNE-Python 1.9, scikit-learn, statsmodels and tslearn; Julia 1.10 with Unfold.jl 0.8.8.
