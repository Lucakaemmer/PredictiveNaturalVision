#!/usr/bin/env julia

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
    println("Usage: run_unfold_gpn.jl <subject> <session>")
    exit(1)
end
sub  = ARGS[1]
sess = ARGS[2]

LinearAlgebra.BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")))

# ---- Python deps from your conda env ----
const mne = pyimport("mne")
const np  = pyimport("numpy")

# ---- Paths ----
avs_root    = get(ENV, "PNV_AVS_ROOT", "data/avs")        # AVS dataset: MEG, fixation crops, FreeSurfer
unfold_root = get(ENV, "PNV_UNFOLD_ROOT", "data/unfold")  # Unfold event_files/, betas/, results/, plots/
raw_path = "$(avs_root)/population_codes/$sub/sensor/erf/filter_0.2_200/ica/$(sub)$(sess)_raws_annotated.fif"

csv_path = "$(unfold_root)/event_files/fixation_112_all_control/$(sub)$(sess)_event_file.csv"
out_csv_folder = "$(unfold_root)/betas/betas_gpn_spose/raw"
mkpath(out_csv_folder)
out_csv = joinpath(out_csv_folder, "betas_$(sub)$(sess).csv")

if isfile(out_csv)
    @info "Skipping $sub$sess (already done): $out_csv"
    exit(0)
end

# ---- READ SENSOR DATA ----
raw_py = mne.io.read_raw_fif(raw_path; preload=true, verbose=false)
raw_py = raw_py.pick_types(meg=true, eeg=false, eog=false, ecg=false, stim=false, misc=false)
data  = Array{Float64}(raw_py["get_data"]())     # channels × samples
sfreq = Float64(raw_py[:info]["sfreq"])


# =========================================================================
# ARTIFACT DETECTION FUNCTIONS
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
            if ndims(y) == 2
                y = copy(y)
                y[:, bad_idx] .= 0
            elseif ndims(y) == 1
                y = copy(y)
                y[bad_idx] .= 0
            end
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
# DATA INFO & SANITY CHECKS
# =========================================================================
nCh, nSamp = size(data)
println("Data for $(sub)$(sess): $nCh × $nSamp  (sfreq=$(sfreq) Hz)")
println("Threads available: $(Threads.nthreads())")
println(sfreq)

@threads for ch in 1:nCh
    @assert all(isfinite, @view data[ch, :]) "Channel $ch has Inf/NaN"
    @assert std(@view data[ch, :]; corrected=false) > 0 "Channel $ch is constant"
end


# =========================================================================
# ARTIFACT DETECTION
# =========================================================================

# adaptive peak-to-peak detection across the MEG channels (no manual threshold needed)
bad_mask = detect_peak_to_peak_artifacts(data, sfreq;
    mad_multiplier = 5.0,
    window_s = 2.0,
    step_s   = 0.5
)
n_bad_total = sum(bad_mask)
pct_bad = round(100 * n_bad_total / nSamp, digits=2)
if pct_bad > 50
    @warn "More than 50% of data marked as bad — check your thresholds!"
end


# =========================================================================
# THE MODEL IS FITTED TO THE 102 MAGNETOMETERS
# =========================================================================
mag_idx = findall(==("mag"), String.(raw_py.get_channel_types()))
data = data[mag_idx, :]
nCh = size(data, 1)
@info "Keeping $nCh magnetometers"


# =========================================================================
# STANDARDIZE (using only clean samples)
# =========================================================================
clean_idx = findall(.!bad_mask)
@threads for ch in 1:nCh
    μ   = mean(@view data[ch, clean_idx])
    sig = std(@view data[ch, clean_idx]; corrected=false)
    @inbounds data[ch, :] .-= μ
    @inbounds data[ch, :] ./= sig
end
@info "Standardized $nCh channels (mean/std computed on $(length(clean_idx)) clean samples)"


# =========================================================================
# READ EVENTS
# =========================================================================
ev = CSV.read(csv_path, DataFrame)
rename!(ev, Dict(c => strip(String(c)) for c in names(ev)))

for i in 1:49
    cname = "Dim$(i)"
    if hasproperty(ev, Symbol(cname))
        ev[!, cname] = Float64.(ev[!, cname])
    else
        error("Column $cname not found in events file: $csv_path")
    end
end

# GPN prediction error and control predictors (similarity to the previous fixation, luminance, edge density,
# pre- and post-saccadic fixation position, saccade amplitude and velocity): missing values are entered as 0
for cname in ("c_dist", "dim_corr_prev", "luminance", "edge_density", "start_gx", "start_gy", "end_gx", "end_gy", "amplitude", "peak_velocity")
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


# =========================================================================
# UNFOLD DESIGN
# =========================================================================
rhs = join("Dim" .* string.(1:49), " + ")
formula_expr = Meta.parse("0 ~ 1 + $rhs + c_dist + dim_corr_prev + luminance + edge_density + start_gx + start_gy + end_gx + end_gy + amplitude + peak_velocity")
form = @eval @formula($formula_expr)

bf = firbasis(τ=(-0.3, 0.8), sfreq=sfreq)
design = [1 => (form, bf)]

if hasproperty(ev, :latency)
    minlat, maxlat = minimum(ev.latency), maximum(ev.latency)
    @info "latency range = [$minlat, $maxlat]  |  data samples = 0 … $(nSamp-1)"
end


# =========================================================================
# FIT — uses artifact-excluding solver
# =========================================================================
uf = fit(
    UnfoldModel, design, ev, data;
    eventcolumn="event",
    show_progress=true,
    solver = make_artifact_excluding_solver(bad_mask)
)


# =========================================================================
# DIAGNOSTICS
# =========================================================================
println("\n--- Reportable Unfold diagnostics ---")

println("n_channels = ", nCh)
println("n_samples = ", nSamp)
println("sfreq_Hz = ", sfreq)
println("duration_s = ", round(nSamp / sfreq, digits=2))
println("n_events = ", nrow(ev))
println("n_predictors = 60")

# Artifact diagnostics
println("n_bad_samples = ", n_bad_total)
println("pct_bad = ", pct_bad)

if hasproperty(ev, :latency)
    lat = sort(Float64.(ev.latency))
    iei = diff(lat) ./ sfreq
    println("latency_range_samples = [", Int(minimum(lat)), ", ", Int(maximum(lat)), "]")
    println("IEI_mean_s = ", round(mean(iei), digits=4))
    println("IEI_median_s = ", round(median(iei), digits=4))
    println("IEI_min_s = ", round(minimum(iei), digits=4))
    println("IEI_max_s = ", round(maximum(iei), digits=4))
end

dim_syms = Symbol.("Dim" .* string.(1:49))
X = Matrix{Float64}(ev[:, dim_syms])

Z = (X .- mean(X; dims=1)) ./ std(X; dims=1, corrected=false)
s = svdvals(Matrix(Z))
condZ = maximum(s) / minimum(s)
println("cond_X_z = ", round(condZ, sigdigits=4))

C = cor(Matrix(X))
let maxabs = 0.0
    for i in 1:size(C,1)-1, j in i+1:size(C,2)
        maxabs = max(maxabs, abs(C[i,j]))
    end
    println("max_abs_r_dims = ", round(maxabs, sigdigits=4))
end


# ---- SAVE ----
coef_tbl = coeftable(uf)
allowmissing!(coef_tbl)
foreach(col -> replace!(col, nothing => missing), eachcol(coef_tbl))
drop_cols = intersect(Symbol.(["group", "stderror"]), propertynames(coef_tbl))
if !isempty(drop_cols); select!(coef_tbl, Not(drop_cols)); end
mkpath(dirname(out_csv))
CSV.write(out_csv, coef_tbl)
println("\n✓ Finished — betas written to\n  $out_csv")
