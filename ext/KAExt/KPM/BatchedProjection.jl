
@kernel inbounds=true function batched_projection_kernel_ka!(
    corr, lhs, v_batch, Nobs, Nq, twoL,
)
    tid = @index(Global, Linear)
    CT = @uniform eltype(corr)

    μ    = ((tid - 1) % Nobs) + 1
    rest =  (tid - 1) ÷ Nobs
    ξ    =  (rest % Nobs) + 1
    iq   =  (rest ÷ Nobs) + 1

    c = (iq - 1) * Nobs + ξ

    acc = CT(0)
    for k in 1:twoL
        acc += conj(CT(lhs[k, μ, iq])) * CT(v_batch[c, k])
    end
    corr[μ, ξ, iq] = acc
end

function batched_projection_ka!(
    corr::AbstractArray{<:Complex, 3},
    lhs::AbstractArray{<:Complex, 3},
    v_batch::AbstractMatrix{<:Complex},
)
    Nobs = size(lhs, 2)
    Nq   = size(lhs, 3)
    twoL = size(lhs, 1)
    total = Nobs * Nobs * Nq

    backend = KernelAbstractions.get_backend(corr)
    workgroup = min(total, 256)
    workgroup = workgroup < 1 ? 1 : workgroup
    kernel! = batched_projection_kernel_ka!(backend, workgroup)
    kernel!(corr, lhs, v_batch, Nobs, Nq, twoL; ndrange=total)
    return corr
end

# Writes moments_dev[:, m, :] directly on the GPU, eliminating the
# (Nobs×Nobs) intermediate and the GPU→CPU sync that batched_projection_ka! requires.
@kernel inbounds=true function accumulate_moments_kernel_ka!(
    moments_dev, lhs, v_batch,
    μ_pairs, ν_pairs,
    m, Nobs, Ncorr, twoL,
)
    tid = @index(Global, Linear)
    CT = @uniform eltype(moments_dev)

    pair_idx = ((tid - 1) % Ncorr) + 1
    iq       = ((tid - 1) ÷ Ncorr) + 1

    μ = μ_pairs[pair_idx]
    ν = ν_pairs[pair_idx]
    c = (iq - 1) * Nobs + ν

    acc = CT(0)
    for k in 1:twoL
        acc += conj(CT(lhs[k, μ, iq])) * CT(v_batch[c, k])
    end
    moments_dev[pair_idx, m, iq] = acc
end

function accumulate_moments_ka!(
    moments_dev::AbstractArray{<:Complex, 3},
    lhs::AbstractArray{<:Complex, 3},
    v_batch::AbstractMatrix{<:Complex},
    μ_pairs, ν_pairs, m::Int,
)
    Nobs  = size(lhs, 2)
    Nq    = size(lhs, 3)
    twoL  = size(lhs, 1)
    Ncorr = length(μ_pairs)
    total = Ncorr * Nq

    backend  = KernelAbstractions.get_backend(moments_dev)
    workgroup = min(total, 256)
    workgroup = workgroup < 1 ? 1 : workgroup
    kernel!  = accumulate_moments_kernel_ka!(backend, workgroup)
    kernel!(moments_dev, lhs, v_batch, μ_pairs, ν_pairs,
            m, Nobs, Ncorr, twoL; ndrange=total)
    return moments_dev
end
