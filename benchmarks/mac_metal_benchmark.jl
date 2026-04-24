# benchmarks/mac_metal_benchmark.jl
#
# Apple Silicon (Metal) FP32 Lanczos benchmark for Sunny KAExt.
#
# Apples-to-apples comparison.  Both paths run the SAME Lanczos algorithm
# (Sunny's `SpinWaveTheoryKPM(...; method=:lanczos)`) on the SAME model,
# the SAME q/energy grid, and the SAME seeded RNG before every measured
# trial.  Only the precision differs:
#
#     CPU baseline:   intensities(::SpinWaveTheoryKPM)      Float64
#     GPU comparison: intensities(::Metal device wrapper)   Float32
#
# Chebyshev KPM is intentionally NOT exercised here.  The default Metal
# dispatch routes Float32 → Lanczos; users who want the opt-in FP32
# Chebyshev path (`method=:kpm`) can construct it explicitly, but its
# accuracy / speed trade-off is a separate measurement.
#
# Sizes:
#   30x30   = L=900   sites (10×10 supercell of the 3×3×1 base)
#   99x99   = L=9801  sites (33×33 supercell)
# Set `SUNNY_BENCH_SIZES=30x30,99x99,150x150` to also include the
# 150x150 (L=22500) configuration; expect ~30 minutes wall time at the
# default trial counts.
#
# Methodology:
#   - SpinWaveTheoryKPM is built ONCE per size, reused across trials
#   - to_device_batched is called ONCE per size for the GPU path
#   - Every trial begins with GC.gc(true) and Random.seed!(SEED)
#   - GPU trials terminate with Metal.synchronize() so the timed region
#     ends only when the device has actually finished
#   - N_WARMUPS untimed trials precede measured trials (JIT compile,
#     L1/L2 warm-up, autotuner stabilization)
#   - N_REPS measured trials, no outliers discarded
#   - Robust statistics: median (primary), mean, std, min, max, IQR, CV
#   - Speedup = CPU median / GPU median (ratio of medians is robust to
#     trial-to-trial noise)
#
# Prerequisites:
#   julia --project=. -e 'using Pkg; Pkg.add("Metal"); Pkg.resolve()'
#
# Run:
#   julia --project=. --threads=auto benchmarks/mac_metal_benchmark.jl
#
# Environment overrides:
#   SUNNY_BENCH_SEED=42                 RNG seed (default 42)
#   SUNNY_BENCH_REPS=5                  measured trials per path
#   SUNNY_BENCH_WARMUPS=2               untimed warmups per path
#   SUNNY_BENCH_SLEEP=2                 seconds between measured trials
#   SUNNY_BENCH_SIZES=30x30,99x99       comma-separated subset
#   SUNNY_BENCH_OUTDIR=benchmarks/results  CSV output directory

using Sunny, LinearAlgebra, Printf, Statistics, Random, Dates
using KernelAbstractions
using Metal

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

const SEED        = parse(Int,     get(ENV, "SUNNY_BENCH_SEED",     "42"))
const N_REPS      = parse(Int,     get(ENV, "SUNNY_BENCH_REPS",     "5"))
const N_WARMUPS   = parse(Int,     get(ENV, "SUNNY_BENCH_WARMUPS",  "2"))
const SLEEP_S     = parse(Float64, get(ENV, "SUNNY_BENCH_SLEEP",    "2.0"))
const OUTDIR      =                get(ENV, "SUNNY_BENCH_OUTDIR",   joinpath(@__DIR__, "results"))
const FP32_REG    = 1e-4   # Recommended for FP32 Metal — see test/test_kpm_ka_fp32.jl

const BENCH_SIZES = Dict(
    "30x30"   => (label = "30x30 (L=900)",     repeat_dims = (10, 10, 1)),
    "99x99"   => (label = "99x99 (L=9801)",    repeat_dims = (33, 33, 1)),
    "150x150" => (label = "150x150 (L=22500)", repeat_dims = (50, 50, 1)),
)

function selected_sizes()
    raw     = get(ENV, "SUNNY_BENCH_SIZES", "30x30,99x99")
    names   = strip.(split(raw, ","))
    unknown = setdiff(names, collect(keys(BENCH_SIZES)))
    isempty(unknown) || error("Unknown SUNNY_BENCH_SIZES entries: $(join(unknown, ", "))")
    return [(key = n, BENCH_SIZES[n]...) for n in names]
end

# ---------------------------------------------------------------------------
# Statistics + timing helpers
# ---------------------------------------------------------------------------

function robust_stats(times)
    sorted = sort(times)
    n      = length(sorted)
    μ      = mean(sorted)
    σ      = n > 1 ? std(sorted) : 0.0
    return (
        n      = n,
        median = median(sorted),
        mean   = μ,
        std    = σ,
        min    = first(sorted),
        max    = last(sorted),
        q25    = quantile(sorted, 0.25),
        q75    = quantile(sorted, 0.75),
        cv     = μ == 0 ? NaN : σ / μ,
    )
end

function print_stats(prefix, stats)
    @printf("%s median %.4f s  mean %.4f s  std %.4f s  min %.4f s  max %.4f s  IQR [%.4f, %.4f]  CV %.2f%%\n",
            prefix, stats.median, stats.mean, stats.std, stats.min, stats.max,
            stats.q25, stats.q75, 100 * stats.cv)
end

function timed_trial(f; seed=SEED, sync=nothing)
    GC.gc(true)
    Random.seed!(seed)
    t = @elapsed begin
        result = f()
        isnothing(sync) || sync()
        result
    end
    return t
end

function run_trials(label, f; n_warmup=N_WARMUPS, n_reps=N_REPS, seed=SEED, sync=nothing)
    println("    warmup:")
    for i in 1:n_warmup
        t = timed_trial(f; seed, sync)
        @printf("      warmup %d: %.4f s\n", i, t)
    end

    println("    measured:")
    times = Float64[]
    for i in 1:n_reps
        t = timed_trial(f; seed, sync)
        push!(times, t)
        @printf("      run %d: %.4f s\n", i, t)
        sleep(SLEEP_S)
    end

    stats = robust_stats(times)
    print_stats("    $label:", stats)
    return (times = times, stats = stats)
end

metal_sync!(f) = Metal.@sync f()

function metal_used_mib()
    try
        return Metal.device().currentAllocatedSize / 1024^2
    catch
        return NaN
    end
end

# ---------------------------------------------------------------------------
# Test system: disordered triangular FM Heisenberg from Tutorial Example 09
# ---------------------------------------------------------------------------
# Realistic non-trivial Hamiltonian with bond-disorder so the spectrum is
# generic (not pathologically symmetric) — this is the workload most
# Sunny KPM users will hit in practice.
function build_ex09(repeat_dims)
    latvecs = lattice_vectors(1, 1, 10, 90, 90, 120)
    cryst   = Crystal(latvecs, [[0, 0, 0]])
    sys     = System(cryst, [1 => Moment(s=1/2, g=1)], :dipole; dims=(3, 3, 1), seed=0)
    set_exchange!(sys, +1.0, Bond(1, 1, [1, 0, 0]))
    randomize_spins!(sys)
    minimize_energy!(sys)

    sys_inhom = to_inhomogeneous(repeat_periodically(sys, repeat_dims))
    for (s1, s2, off) in symmetry_equivalent_bonds(sys_inhom, Bond(1, 1, [1, 0, 0]))
        set_exchange_at!(sys_inhom, 1.0 + randn(sys_inhom.rng) / 3, s1, s2; offset=off)
    end
    minimize_energy!(sys_inhom, maxiters=2_000)
    return cryst, sys_inhom
end

# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

function write_csv(path, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "size,L,path,n,median_s,mean_s,std_s,min_s,max_s,q25_s,q75_s,cv,rel_err_vs_cpu,metal_mib,raw_times_s")
        for row in rows
            raw = join((@sprintf("%.6f", t) for t in row.times), ";")
            @printf(io, "%s,%d,%s,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9e,%.3f,%s\n",
                    row.size, row.L, row.path, row.stats.n,
                    row.stats.median, row.stats.mean, row.stats.std,
                    row.stats.min, row.stats.max, row.stats.q25, row.stats.q75, row.stats.cv,
                    row.rel_err_vs_cpu, row.metal_mib, raw)
        end
    end
end

# ---------------------------------------------------------------------------
# Per-size benchmark driver
# ---------------------------------------------------------------------------

function run_sized_benchmark(key, label, repeat_dims)
    println("=" ^ 78)
    println("  $label")
    println("=" ^ 78)

    cryst, sys_inhom = build_ex09(repeat_dims)
    L = length(sys_inhom.dipoles)
    println("  Sites: $L")

    qs_path    = [[0, 0, 0], [1/3, 1/3, 0], [1/2, 0, 0], [0, 0, 0]]
    path       = q_space_path(cryst, qs_path, 150)
    energies   = range(0.0, 3.0, 150)
    broadening = lorentzian(fwhm=0.4)
    measure_   = ssf_perp(sys_inhom)

    swt = SpinWaveTheoryKPM(sys_inhom; measure=measure_, tol=0.05, method=:lanczos,
                            regularization=FP32_REG)

    println("\n  CPU FP64 Lanczos reference (single untimed call for accuracy baseline):")
    Random.seed!(SEED)
    t_ref = @elapsed res_cpu_ref = intensities(swt, path; energies, kernel=broadening)
    maxref = maximum(abs, res_cpu_ref.data)
    @printf("    reference: %.4f s   max|data| = %.6e\n", t_ref, maxref)

    println("\n  [1] CPU FP64 Lanczos timing (seeded every trial):")
    cpu = run_trials("CPU FP64 Lanczos",
                     () -> intensities(swt, path; energies, kernel=broadening))

    println("\n  [2] GPU FP32 Lanczos Metal timing (seeded every trial):")
    gpu        = nothing
    err_vs_cpu = NaN
    metal_mib  = NaN
    try
        mem_before = metal_used_mib()
        swt_d      = Sunny.to_device_batched(swt, Metal.MetalBackend(); precision=Float32)
        mem_after  = metal_used_mib()
        @printf("    After to_device_batched: +%.1f MiB\n", mem_after - mem_before)

        gpu = run_trials("GPU FP32 Lanczos",
                         () -> Sunny.intensities(swt_d, path; energies, kernel=broadening);
                         sync = () -> Metal.synchronize())

        Random.seed!(SEED)
        res_gpu = metal_sync!(() -> Sunny.intensities(swt_d, path; energies, kernel=broadening))
        err_vs_cpu = maximum(abs, res_gpu.data .- res_cpu_ref.data) / maxref
        metal_mib  = metal_used_mib()
        @printf("    rel err vs CPU FP64 Lanczos: %.3e\n", err_vs_cpu)
        @printf("    Peak/current Metal memory:   %.1f MiB\n", metal_mib)
    catch e
        @printf("    GPU FP32 Lanczos FAILED: %s\n", sprint(showerror, e)[1:min(500, end)])
    end

    println("\n  Summary:")
    println("  " * "-" ^ 96)
    @printf("  %-22s  %10s  %10s  %10s  %10s  %s\n",
            "Path", "Median(s)", "Mean(s)", "Std(s)", "Speedup", "Accuracy")
    println("  " * "-" ^ 96)
    @printf("  %-22s  %10.4f  %10.4f  %10.4f  %10s  reference baseline\n",
            "CPU FP64 Lanczos", cpu.stats.median, cpu.stats.mean, cpu.stats.std, "1.00x")
    if !isnothing(gpu)
        @printf("  %-22s  %10.4f  %10.4f  %10.4f  %9.2fx  vs CPU FP64 %.2e\n",
                "GPU FP32 Lanczos Metal", gpu.stats.median, gpu.stats.mean, gpu.stats.std,
                cpu.stats.median / gpu.stats.median, err_vs_cpu)
    else
        @printf("  %-22s  %10s  %10s  %10s  %10s  FAILED\n",
                "GPU FP32 Lanczos Metal", "-", "-", "-", "-")
    end
    println()

    rows = Any[
        (size = key, L = L, path = "cpu_fp64_lanczos", stats = cpu.stats, times = cpu.times,
         rel_err_vs_cpu = 0.0, metal_mib = NaN),
    ]
    if !isnothing(gpu)
        push!(rows, (size = key, L = L, path = "gpu_fp32_lanczos_metal",
                     stats = gpu.stats, times = gpu.times,
                     rel_err_vs_cpu = err_vs_cpu, metal_mib = metal_mib))
    end

    return (key = key, label = label, L = L, t_ref = t_ref,
            cpu = cpu, gpu = gpu, err_vs_cpu = err_vs_cpu, rows = rows)
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

let dev = Metal.device()
    println("Device:       ", dev.name)
    println("VRAM (recommended max): ",
            @sprintf("%.2f GiB", dev.recommendedMaxWorkingSetSize / 1024^3))
end
println()

results = [run_sized_benchmark(s.key, s.label, s.repeat_dims) for s in selected_sizes()]

println()
let dev = Metal.device()
    println("Machine: ", dev.name, " / Julia ", VERSION, " / ",
            Threads.nthreads(), " Julia threads / ", BLAS.get_num_threads(), " BLAS threads")
end
println()

@printf("%-10s  %6s  %16s  %16s  %10s  %14s  %10s\n",
        "Size", "L", "CPU Lanczos (s)", "GPU FP32 (s)", "Speedup", "Rel err", "CPU CV")
println("-" ^ 96)
for r in results
    if !isnothing(r.gpu)
        speedup = r.cpu.stats.median / r.gpu.stats.median
        @printf("%-10s  %6d  %16.3f  %16.3f  %9.2fx  %14.2e  %9.2f%%\n",
                r.key, r.L, r.cpu.stats.median, r.gpu.stats.median,
                speedup, r.err_vs_cpu, 100 * r.cpu.stats.cv)
    else
        @printf("%-10s  %6d  %16.3f  %16s  %10s  %14s  %9.2f%%\n",
                r.key, r.L, r.cpu.stats.median, "FAILED", "-", "-",
                100 * r.cpu.stats.cv)
    end
end

timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
csv_path  = joinpath(OUTDIR, "mac_metal_benchmark_$timestamp.csv")
write_csv(csv_path, reduce(vcat, (r.rows for r in results)))

println()
println("Raw results CSV: ", csv_path)
println("BENCHMARK COMPLETE")
