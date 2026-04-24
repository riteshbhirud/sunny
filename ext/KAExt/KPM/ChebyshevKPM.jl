
using LinearAlgebra: dot, mul!, eigmin, eigmax
import FFTW

function _eigbounds_with_vstart(swt, q_reshaped, niters::Int, v_start::Vector{ComplexF64})
    q_reshaped_vec = Sunny.Vec3(q_reshaped)
    L = Sunny.nbands(swt)
    twoL = 2 * L
    @assert length(v_start) == twoL "v_start length must equal 2L"

    mulA! = function (w, v)
        @views w[1:L]        = +v[1:L]
        @views w[L+1:twoL]   = -v[L+1:twoL]
        return w
    end
    mulS! = function (w, v)
        Sunny.mul_dynamical_matrix!(swt, reshape(w, 1, :), reshape(v, 1, :), [q_reshaped_vec])
        return w
    end

    v = copy(v_start)
    Sv = zero(v)
    mulS!(Sv, v)
    v ./= sqrt(v' * Sv)
    T, _ = Sunny.lanczos(mulA!, mulS!, v; min_iters=niters)
    return eigmin(T), eigmax(T)
end

# Batched GPU Chebyshev KPM driver.
#
# Mirrors the CPU `intensities_kpm!` at src/KPM/SpinWaveTheoryKPM.jl but runs
# all q-points through a single batched Chebyshev recursion on the device.
# Stable in reduced precision (no reorthogonalization required).
#
# Key optimizations vs. a naive port:
#   (a) Threaded per-q eigbounds.  Per-q Lanczos runs in parallel across Julia
#       threads; each chain retains its own 1/γ_q so the Chebyshev scaling
#       matches the CPU :kpm reference exactly (bit-identical with same seed).
#   (b) GPU-side moment accumulation.  `accumulate_moments_ka!` writes directly
#       to a device buffer across all M Chebyshev steps; a single copyto! at
#       the end replaces M per-step GPU→CPU syncs.
#   (c) Pre-created FFTW plan + thread-local scratch.  When all M_q are equal
#       (fixed-niters path), one plan is created once and shared across threads
#       (FFTW plan execution is thread-safe). Per-thread scratch matrices
#       eliminate per-q heap allocation inside the threaded loop.
#   (d) Batched-over-ω gemm.  One BLAS gemm per q contracts moments against
#       Chebyshev coefficients for all ω simultaneously.
#
# Chain layout: chain c = (iq-1)*Nobs + ξ carries observable ξ at q-point iq.
# α_batch[c, k] stores the k-th boson component of the m-th Chebyshev vector.

function intensities_kpm_device_batched_ka!(
    data, swt_kry_d::SpinWaveTheoryKPMBatchedDeviceKA{T}, qpts;
    energies, kernel, kT, verbose,
) where T

    iszero(kT) || error("The Chebyshev KPM backend does not support finite kT")

    swt = swt_kry_d.swt_host
    sys = swt.sys
    measure = swt.measure
    cryst = Sunny.orig_crystal(sys)

    isnothing(kernel.fwhm) && error("Cannot determine the kernel fwhm")

    @assert eltype(data) == eltype(measure)
    @assert size(data) == (length(energies), size(qpts.qs)...)
    fill!(data, zero(eltype(data)))

    Na      = Sunny.nsites(sys)
    Ncells  = Na / Sunny.natoms(cryst)
    Nf      = Sunny.nflavors(swt)
    L       = Nf * Na
    twoL    = 2 * L

    Nobs    = size(measure.observables, 1)
    Ncorr   = length(measure.corr_pairs)
    Nq      = length(qpts.qs)
    N_chains = Nq * Nobs

    tol           = swt_kry_d.tol
    niters_user   = swt_kry_d.niters
    niters_bounds = swt_kry_d.niters_bounds

    CT = Complex{T}
    backend = KernelAbstractions.get_backend(swt_kry_d.swt_d.sys.extfield)

    q_reshaped_host = Sunny.Vec3[Sunny.to_reshaped_rlu(sys, q) for q in vec(qpts.qs)]

    resolution = if niters_user > 0
        @assert tol == 1
        Inf
    else
        @assert 0.0 < tol <= 1
        (kernel.fwhm/2) / (-log10(tol))
    end

    # --- Per-q threaded eigbounds, then take the global max ---
    # Each q-point gets its own Lanczos bound so that γ_global = max(γ_per_q)
    # is guaranteed to cover all q-point spectra. The Chebyshev expansion is
    # stable iff all eigenvalues of D/γ lie in [-1,1]; using the per-q max
    # ensures this universally. All chains then share the same inv_γ_scalar,
    # which lets us use a single FFTW plan and the GPU-side moments buffer.
    v_starts = Vector{Vector{ComplexF64}}(undef, Nq)
    for iq in 1:Nq
        v_starts[iq] = randn(ComplexF64, twoL)
    end
    γ_per_q  = Vector{Float64}(undef, Nq)
    Δϵ_per_q = Vector{Float64}(undef, Nq)
    M_per_q  = Vector{Int}(undef, Nq)
    Threads.@threads for iq in 1:Nq
        lo, hi = _eigbounds_with_vstart(swt, q_reshaped_host[iq],
                                        niters_bounds, v_starts[iq])
        γ_per_q[iq]  = 1.1 * max(abs(lo), hi)
        Δϵ_per_q[iq] = hi - lo
        M_per_q[iq]  = niters_user > 0 ? niters_user :
                       max(round(Int, Δϵ_per_q[iq] / resolution), 2)
    end
    M = maximum(M_per_q)

    @assert M >= 2 "M must be >= 2 for Chebyshev recursion"

    if verbose
        println("Chebyshev KPM: γ range [", minimum(γ_per_q), ", ", maximum(γ_per_q),
                "], M = ", M, " (max over ", Nq, " q-pts)")
    end

    # Per-chain inv_γ: each chain carries its q-point's 1/γ_q for Chebyshev
    # scaling.  The per-chain q array is no longer needed here — q enters the
    # H·v kernel only through the pre-computed phase table built below.
    inv_γ_chain_host = Vector{T}(undef, N_chains)
    @inbounds for iq in 1:Nq
        inv_γ_q = T(1 / γ_per_q[iq])
        for ξ in 1:Nobs
            c = (iq - 1) * Nobs + ξ
            inv_γ_chain_host[c] = inv_γ_q
        end
    end
    inv_γ_chain_dev = _backend_array(backend, inv_γ_chain_host)

    # --- GPU buffers ---
    α0 = KernelAbstractions.zeros(backend, CT, N_chains, twoL)
    α1 = KernelAbstractions.zeros(backend, CT, N_chains, twoL)
    α2 = KernelAbstractions.zeros(backend, CT, N_chains, twoL)

    lhs_dev      = KernelAbstractions.zeros(backend, CT, twoL, Nobs, Nq)
    moments_dev  = KernelAbstractions.zeros(backend, CT, Ncorr, M, Nq)
    moments_host = Array{CT}(undef, Ncorr, M, Nq)

    # Pair index arrays for the GPU moments accumulation kernel
    μ_pairs_dev = _backend_array(backend, Int32[μ for (μ, _) in measure.corr_pairs])
    ν_pairs_dev = _backend_array(backend, Int32[ν for (_, ν) in measure.corr_pairs])

    # --- Host-side u construction ---
    u_host_per_chain = zeros(ComplexF64, twoL, N_chains)
    Avec_pref = zeros(ComplexF64, Na)

    @assert sys.mode in (:dipole, :dipole_uncorrected) "GPU Chebyshev KPM is dipole-only"

    let
        (; sqrtS, observables_localized) = swt.data::Sunny.SWTDataDipole
        for iq in 1:Nq
            q = qpts.qs[iq]
            q_reshaped = q_reshaped_host[iq]
            q_global = cryst.recipvecs * q

            for i in 1:Na
                r = sys.crystal.positions[i]
                ff = Sunny.get_swt_formfactor(measure, 1, i)
                Avec_pref[i] = exp(2π*im * dot(q_reshaped, r))
                Avec_pref[i] *= Sunny.compute_form_factor(ff, Sunny.norm2(q_global))
            end

            for ξ in 1:Nobs
                c = (iq - 1) * Nobs + ξ
                for i in 1:Na
                    O = observables_localized[ξ, i]
                    u_host_per_chain[i,   c] = Avec_pref[i] * (sqrtS[i] / √2) * (O[1] + im*O[2])
                    u_host_per_chain[i+L, c] = Avec_pref[i] * (sqrtS[i] / √2) * (O[1] - im*O[2])
                end
            end
        end
    end

    copyto!(reshape(lhs_dev, twoL, N_chains), convert(Array{CT}, u_host_per_chain))

    # α0 = Ĩ * u  (sign flip on lower half)
    u_sign_flipped_host = copy(u_host_per_chain)
    @views u_sign_flipped_host[L+1:twoL, :] .*= -1
    α0_host = permutedims(u_sign_flipped_host, (2, 1))
    copyto!(α0, convert(Array{CT}, α0_host))

    # --- Bond-phase pre-computation (Tier-1 optimisation) ---
    # exp(2πi·q_iq·bond.n) is constant throughout the Chebyshev recursion:
    # q and bond geometry are both fixed for the duration of this call.
    # Pre-computing once before the M-step loop eliminates
    #   M × N_chains × n_bonds_per_site
    # transcendental exp() calls from the hot H·v kernel, replacing them with
    # a cheap table lookup.
    #
    # phases_out[iq, idx] = exp(2πi · q_iq · pairs[idx].bond.n)
    # phases_in [iq, idx] = exp(2πi · q_iq · incoming_pairs[idx].bond.n)
    # (incoming bonds use conj(phase) at the call site, as before)
    total_out = length(swt_kry_d.swt_d.sys.pairs)
    total_in  = length(swt_kry_d.incoming.incoming_pairs)
    q_per_iq_dev   = _backend_array(backend,
                         SVector{3,T}[SVector{3,T}(q_reshaped_host[iq]) for iq in 1:Nq])
    phases_out_dev = KernelAbstractions.zeros(backend, CT, Nq, total_out)
    phases_in_dev  = KernelAbstractions.zeros(backend, CT, Nq, total_in)
    precompute_bond_phases_ka!(phases_out_dev, q_per_iq_dev,
                               swt_kry_d.swt_d.sys.pairs, Nq)
    precompute_bond_phases_ka!(phases_in_dev,  q_per_iq_dev,
                               swt_kry_d.incoming.incoming_pairs, Nq)

    # α1 = (Ĩ D / γ_chain) * α0   (matvec then fused rescaling kernel)
    mul_dynamical_matrix_batched_phased_ka!(swt_kry_d.swt_d, swt_kry_d.incoming, α1, α0,
                                            phases_out_dev, phases_in_dev, Nobs)
    apply_A_scaling_ka!(α1, inv_γ_chain_dev, L)

    accumulate_moments_ka!(moments_dev, lhs_dev, α0, μ_pairs_dev, ν_pairs_dev, 1)
    accumulate_moments_ka!(moments_dev, lhs_dev, α1, μ_pairs_dev, ν_pairs_dev, 2)

    # Chebyshev recursion: α2 = 2*(Ĩ D / γ_chain) * α1 - α0
    @inbounds for m in 3:M
        mul_dynamical_matrix_batched_phased_ka!(swt_kry_d.swt_d, swt_kry_d.incoming, α2, α1,
                                                phases_out_dev, phases_in_dev, Nobs)
        chebyshev_update_ka!(α2, α0, inv_γ_chain_dev, L)
        accumulate_moments_ka!(moments_dev, lhs_dev, α2, μ_pairs_dev, ν_pairs_dev, m)
        α0, α1, α2 = α1, α2, α0
    end

    # Single GPU→CPU transfer for all accumulated moments
    copyto!(moments_host, moments_dev)
    moments_all = zeros(ComplexF64, Ncorr, M, Nq)
    @inbounds for iq in 1:Nq, step in 1:M, p in 1:Ncorr
        moments_all[p, step, iq] = ComplexF64(moments_host[p, step, iq])
    end

    # --- (b) Host-side batched-over-ω moment→intensity transform, per q ---
    Nω = length(energies)
    accuracy_prefactor = 2 * max(sqrt(-log10(tol)), 1)

    # Fixed-niters path: all M_q are equal so plan size is the same for every q.
    # Pre-create one plan and reuse it; per-thread scratch avoids per-q allocation.
    # Tol-based path: M_q may differ per q; fall back to per-q plan creation.
    fixed_niters = niters_user > 0
    fftw_plan_shared = fixed_niters ?
        FFTW.plan_r2r!(Matrix{Float64}(undef, 2*M, Nω), FFTW.REDFT10, 1) : nothing
    # maxthreadid() is the true upper bound on threadid() — nthreads() can be
    # smaller when interactive/GC threads are in play (causes BoundsError otherwise).
    _ntids = Threads.maxthreadid()
    samples_tls = fixed_niters ?
        [Matrix{Float64}(undef, 2*M, Nω) for _ in 1:_ntids] : nothing
    corrbuf_tls = [Vector{ComplexF64}(undef, Ncorr) for _ in 1:_ntids]

    Threads.@threads for iq_linear in 1:Nq
        iq_ci = CartesianIndices(qpts.qs)[iq_linear]
        q_global = cryst.recipvecs * qpts.qs[iq_ci]

        M_q   = M_per_q[iq_linear]
        γ_q   = γ_per_q[iq_linear]
        Δϵ_q  = Δϵ_per_q[iq_linear]
        σ     = accuracy_prefactor * (Δϵ_q / M_q)
        inv_σ = 1 / σ

        N = 2 * M_q
        samples = samples_tls !== nothing ? samples_tls[Threads.threadid()] :
                  Matrix{Float64}(undef, N, Nω)
        @inbounds for i in 1:N
            x_i = cos((i - 0.5) * π / N)
            x_scaled = x_i * γ_q
            thermal = (tanh(x_scaled * inv_σ) + 1) / 2
            for iω in 1:Nω
                samples[i, iω] = kernel(x_scaled, energies[iω]) * thermal
            end
        end

        plan = fftw_plan_shared !== nothing ? fftw_plan_shared :
               FFTW.plan_r2r!(samples, FFTW.REDFT10, 1)
        mul!(samples, plan, samples)
        samples ./= N
        @views samples[1, :] ./= 2
        coefs_q = @views samples[1:M_q, :]

        moments_q = @views moments_all[:, 1:M_q, iq_linear]
        corr_q = moments_q * coefs_q
        corr_q ./= Ncells

        corrbuf = corrbuf_tls[Threads.threadid()]
        @inbounds for iω in 1:Nω
            for i in 1:Ncorr
                corrbuf[i] = corr_q[i, iω]
            end
            data[iω, iq_ci] = measure.combiner(q_global, corrbuf)
        end
    end

    return Sunny.Intensities(cryst, qpts, collect(energies), data)
end

