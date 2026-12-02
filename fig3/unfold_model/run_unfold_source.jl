#!/usr/bin/env julia
#
# Unfold deconvolution model on the source-space time series of one session (step 3 of the source pipeline).
# Same model as the sensor-level fit of Fig 2 (intercept + 49 SPoSE dimensions + pre- and post-saccadic
# fixation position, saccade amplitude and velocity; FIR basis -0.3 ... 0.8 s; artifact-contaminated
# samples excluded), fitted to every source vertex. The artifact mask is computed on the sensor
# recording of the session, exactly as in the sensor-level fit.
#
# Usage : julia run_unfold_source.jl <subject> <session>
# Input : DATA_ROOT/source_space_raw_beam/<sub><sess>-{lh,rh}.stc          (apply_beamformer_to_raw.py)
#         AVS_ROOT/population_codes/<sub>/sensor/erf/filter_0.2_200/ica/<sub><sess>_raws_annotated.fif
#         UNFOLD_ROOT/event_files/fixation_112_all_control/<sub><sess>_event_file.csv   (fig2/event_files)
# Output: UNFOLD_ROOT/betas/betas_source/raw/betas_<sub><sess>.csv

using Unfold
using DataFrames, CSV
using PyCall
using Statistics
using LinearAlgebra
using StatsBase: mad
using Base.Threads
using StatsBase
using SparseArrays

# ---- CLI (no ArgParse) ----
if length(ARGS) != 2
    println("Usage: run_unfold_source.jl <subject> <session>")
    exit(1)
end
sub  = ARGS[1]
sess = ARGS[2]

LinearAlgebra.BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")))

# ---- Python deps from your conda env ----
const mne = pyimport("mne")
const np  = pyimport("numpy")

# ---- Paths ----
AVS_ROOT    = get(ENV, "PNV_AVS_ROOT", "data/avs")        # AVS dataset: MEG, fixation crops, FreeSurfer
DATA_ROOT   = get(ENV, "PNV_DATA_ROOT", "data/derived")   # derived data written by these scripts
UNFOLD_ROOT = get(ENV, "PNV_UNFOLD_ROOT", "data/unfold")  # Unfold event_files/, betas/, results/, plots/

raw_path = "$(AVS_ROOT)/population_codes/$sub/sensor/erf/filter_0.2_200/ica/$(sub)$(sess)_raws_annotated.fif"
stc_base = "$(DATA_ROOT)/source_space_raw_beam/$(sub)$(sess)"

csv_path = "$(UNFOLD_ROOT)/event_files/fixation_112_all_control/$(sub)$(sess)_event_file.csv"
out_csv_folder = "$(UNFOLD_ROOT)/betas/betas_source/raw"
mkpath(out_csv_folder)
out_csv = joinpath(out_csv_folder, "betas_$(sub)$(sess).csv")

if isfile(out_csv)
    @info "Skipping $sub$sess (already done): $out_csv"
    exit(0)
end


# =========================================================================
# ARTIFACT DETECTION FUNCTIONS (as in the sensor-level fit, fig2/unfold_model/run_unfold.jl)
# =========================================================================

function detect_peak_to_peak_artifacts(data, sfreq;
        mad_multiplier = 5.0,
        window_s       = 2.0,
        step_s         = 0.5)
    nCh, nSamp = size(data)
    window_samp = Int(round(window_s * sfreq))
    step_samp   = max(1, Int(round(step_s * sfreq)))

    # Step 1: compute peak-to-peak per window (max across channels)
    starts = 1:step_samp:(nSamp - window_samp + 1)
    pp_max = Vector{Float64}(undef, length(starts))

    for (wi, start) in enumerate(starts)
        stop = start + window_samp - 1
        worst = 0.0
        for ch in 1:nCh
            seg = @view data[ch, start:stop]
            pp = maximum(seg) - minimum(seg)
            worst = max(worst, pp)
        end
        pp_max[wi] = worst
    end

    # Step 2: adaptive threshold via MAD
    med = median(pp_max)
    mad_val = mad(pp_max; normalize=true)
    threshold = med + mad_multiplier * mad_val

    @info "Adaptive threshold: median_pp=$(round(med, sigdigits=4)), " *
          "MAD=$(round(mad_val, sigdigits=4)), threshold=$(round(threshold, sigdigits=4))"

    # Step 3: flag windows that exceed threshold
    bad_mask = falses(nSamp)
    for (wi, start) in enumerate(starts)
        if pp_max[wi] > threshold
            stop = start + window_samp - 1
            bad_mask[start:stop] .= true
        end
    end

    n_bad = sum(bad_mask)
    pct = round(100 * n_bad / nSamp, digits=2)
    @info "Peak-to-peak: $n_bad bad samples ($pct%) [$(sum(pp_max .> threshold))/$(length(pp_max)) windows]"
    return bad_mask
end

# Same exclusion as in the sensor-level fit: the rows of the time-expanded design matrix that belong to
# artifact samples are set to zero. The source data are set to zero at these samples before the fit
# (see below) instead of inside the solver, which avoids a second copy of the source time series.
function make_artifact_excluding_solver(bad_mask::BitVector)
    return function(X, y; kwargs...)
        n_rows = size(X, 1)
        n_mask = length(bad_mask)

        # Trim or pad mask to match Xdc length
        if n_rows <= n_mask
            mask = bad_mask[1:n_rows]
        else
            @warn "Xdc ($n_rows) longer than mask ($n_mask); padding with false"
            mask = vcat(bad_mask, falses(n_rows - n_mask))
        end

        bad_idx = findall(mask)
        if !isempty(bad_idx)
            @info "Zeroing $(length(bad_idx)) rows of Xdc ($(round(100*length(bad_idx)/n_rows, digits=1))%)"
            X = copy(X)
            X[bad_idx, :] .= 0
        end

        return Unfold.solver_predefined(
            X, y;
            solver=:cholesky,
            multithreading=false,
            show_progress=true,
            show_time=true
        )
    end
end


# =========================================================================
# ARTIFACT DETECTION (on the sensor recording of the session)
# =========================================================================
raw_py = mne.io.read_raw_fif(raw_path; preload=true, verbose=false)
raw_py = raw_py.pick_types(meg=true, eeg=false, eog=false, ecg=false, stim=false, misc=false)
sensor_data  = Array{Float64}(raw_py["get_data"]())     # channels × samples
sensor_sfreq = Float64(raw_py[:info]["sfreq"])
nSampSensor  = size(sensor_data, 2)

# adaptive peak-to-peak detection across the MEG channels (no manual threshold needed)
bad_mask = detect_peak_to_peak_artifacts(sensor_data, sensor_sfreq;
    mad_multiplier = 5.0,
    window_s = 2.0,
    step_s   = 0.5
)
n_bad_total = sum(bad_mask)
pct_bad = round(100 * n_bad_total / nSampSensor, digits=2)
if pct_bad > 50
    @warn "More than 50% of data marked as bad — check your thresholds!"
end

sensor_data = nothing
raw_py = nothing
GC.gc()


# ---- READ SOURCE DATA ----
stc = mne.read_source_estimate(stc_base)
data = Array{Float64}(stc[:data])
tstep = Float64(stc[:tstep])
sfreq = 1.0 / tstep
stc = nothing
GC.gc()


# ---- DATA INFO ----
nCh, nSamp = size(data)
println("Data for $(sub)$(sess): $nCh × $nSamp  (sfreq=$(sfreq) Hz)")
println("Threads available: $(Threads.nthreads())")
println(sfreq)
@assert nSamp == nSampSensor "Source estimate ($nSamp samples) and sensor recording ($nSampSensor samples) differ in length"
@assert isapprox(sfreq, sensor_sfreq) "Source estimate and sensor recording differ in sampling rate"

# sanity checks
@threads for ch in 1:nCh
    @assert all(isfinite, @view data[ch, :]) "Channel $ch has Inf/NaN"
    @assert std(@view data[ch, :]; corrected=false) > 0 "Channel $ch is constant"
end


# =========================================================================
# STANDARDIZE (using only clean samples), then set the artifact samples to zero
# =========================================================================
clean_idx = findall(.!bad_mask)
bad_idx_data = findall(bad_mask)
@threads for ch in 1:nCh
    μ   = mean(@view data[ch, clean_idx])
    sig = std(@view data[ch, clean_idx]; corrected=false)
    @inbounds data[ch, :] .-= μ
    @inbounds data[ch, :] ./= sig
    @inbounds data[ch, bad_idx_data] .= 0
end
@info "Standardized $nCh vertices (mean/std computed on $(length(clean_idx)) clean samples)"


# ---- READ EVENTS ----
ev = CSV.read(csv_path, DataFrame)
rename!(ev, Dict(c => strip(String(c)) for c in names(ev)))  # normalize headers

# If I run with dimensions
for i in 1:49
    cname = "Dim$(i)"
    if hasproperty(ev, Symbol(cname))
        ev[!, cname] = Float64.(ev[!, cname])
    else
        error("Column $cname not found in events file: $csv_path")
    end
end

# Control predictors (pre- and post-saccadic fixation position, saccade amplitude and velocity):
# missing values are entered as 0
for cname in ("start_gx", "start_gy", "end_gx", "end_gy", "amplitude", "peak_velocity")
    s = Symbol(cname)
    if hasproperty(ev, s)
        col = ev[!, s]
        ev[!, s] = Float64.(coalesce.(col, 0.0))
    else
        error("Column $cname not found in events file: $csv_path")
    end
end

println(" → ", basename(csv_path), "   events = ", nrow(ev), "   samples = ", size(data,2))
println(first(ev, 3))


# ---- UNFOLD DESIGN ----
rhs = join("Dim" .* string.(1:49), " + ")
formula_expr = Meta.parse("0 ~ 1 + $rhs + start_gx + start_gy + end_gx + end_gy + amplitude + peak_velocity")
form = @eval @formula($formula_expr)

bf = firbasis(τ=(-0.3, 0.8), sfreq=sfreq)
design = [1 => (form, bf)]

if hasproperty(ev, :latency)
    minlat, maxlat = minimum(ev.latency), maximum(ev.latency)
    @info "latency range = [$minlat, $maxlat]  |  data samples = 0 … $(nSamp-1)"
end


# ---- FIT (single-threaded Unfold) — uses artifact-excluding solver ----
uf = fit(
    UnfoldModel, design, ev, data;
    eventcolumn="event",
    show_progress=true,
    solver = make_artifact_excluding_solver(bad_mask)
)


# ---- SAVE ----
coef_tbl = coeftable(uf)
allowmissing!(coef_tbl)
foreach(col -> replace!(col, nothing => missing), eachcol(coef_tbl))
drop_cols = intersect(Symbol.(["group", "stderror"]), propertynames(coef_tbl))
if !isempty(drop_cols); select!(coef_tbl, Not(drop_cols)); end
mkpath(dirname(out_csv))
CSV.write(out_csv, coef_tbl)
println("\n✓ Finished — betas written to\n  $out_csv")
