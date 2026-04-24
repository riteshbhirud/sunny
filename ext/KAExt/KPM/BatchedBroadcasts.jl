
@kernel inbounds=true function batched_w_update_kernel_ka!(w, α, vp, β, v)
    tid = @index(Global, Linear)
    N_chains = size(w, 1)
    CT = @uniform eltype(w)

    c = ((tid - 1) % N_chains) + 1
    k = ((tid - 1) ÷ N_chains) + 1
    w[c, k] = CT(w[c, k] - α[c] * vp[c, k] - β[c] * v[c, k])
end

function batched_w_update_ka!(
    w::AbstractMatrix{<:Complex},
    α::AbstractVector{<:Complex},
    vp::AbstractMatrix{<:Complex},
    β::AbstractVector,
    v::AbstractMatrix{<:Complex},
)
    total = length(w)
    backend = KernelAbstractions.get_backend(w)
    workgroup = min(total, 256)
    workgroup = workgroup < 1 ? 1 : workgroup
    kernel! = batched_w_update_kernel_ka!(backend, workgroup)
    kernel!(w, α, vp, β, v; ndrange=total)
    return w
end

# Chebyshev KPM: Y[c, k] *= (sign_k * inv_γ[c])   where sign_k = +1 for k≤L, -1 for k>L.
# Fused (Ĩ/γ) rescaling after a batched dynamical-matrix multiply, per chain γ.
@kernel inbounds=true function apply_A_scaling_kernel_ka!(Y, inv_γ_chain, L)
    tid = @index(Global, Linear)
    N_chains = size(Y, 1)
    CT = @uniform eltype(Y)
    T  = @uniform real(eltype(Y))

    c = ((tid - 1) % N_chains) + 1
    k = ((tid - 1) ÷ N_chains) + 1

    sign = k <= L ? T(1) : T(-1)
    s    = sign * inv_γ_chain[c]
    Y[c, k] = CT(s * Y[c, k])
end

function apply_A_scaling_ka!(Y::AbstractMatrix{<:Complex},
                             inv_γ_chain::AbstractVector,
                             L::Int)
    total = length(Y)
    backend = KernelAbstractions.get_backend(Y)
    workgroup = min(total, 256)
    workgroup = workgroup < 1 ? 1 : workgroup
    kernel! = apply_A_scaling_kernel_ka!(backend, workgroup)
    kernel!(Y, inv_γ_chain, L; ndrange=total)
    return Y
end

# Chebyshev KPM three-term recurrence, fused into one kernel:
#   α2[c, k] = 2 * sign_k * inv_γ[c] * α2[c, k]  -  α0[c, k]
# Input α2 must already hold D*α_{m-1} (i.e., the raw batched matvec output).
# This single kernel replaces `apply_A_scaling!(α2); α2 .= 2 .* α2 .- α0`,
# eliminating all intermediate broadcast allocations.
@kernel inbounds=true function chebyshev_update_kernel_ka!(α2, α0, inv_γ_chain, L)
    tid = @index(Global, Linear)
    N_chains = size(α2, 1)
    CT = @uniform eltype(α2)
    T  = @uniform real(eltype(α2))

    c = ((tid - 1) % N_chains) + 1
    k = ((tid - 1) ÷ N_chains) + 1

    sign = k <= L ? T(1) : T(-1)
    s    = sign * inv_γ_chain[c]
    α2[c, k] = CT(T(2) * s * α2[c, k] - α0[c, k])
end

function chebyshev_update_ka!(α2::AbstractMatrix{<:Complex},
                              α0::AbstractMatrix{<:Complex},
                              inv_γ_chain::AbstractVector,
                              L::Int)
    total = length(α2)
    @assert size(α2) == size(α0) "chebyshev_update_ka! α2 and α0 must have the same shape"
    backend = KernelAbstractions.get_backend(α2)
    workgroup = min(total, 256)
    workgroup = workgroup < 1 ? 1 : workgroup
    kernel! = chebyshev_update_kernel_ka!(backend, workgroup)
    kernel!(α2, α0, inv_γ_chain, L; ndrange=total)
    return α2
end
