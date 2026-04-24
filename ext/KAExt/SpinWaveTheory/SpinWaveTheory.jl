
struct SWTDataDipoleDeviceKA{TVecRot, TArrObs, TVecCoef, TVecS}
    local_rotations       :: TVecRot
    observables_localized :: TArrObs
    stevens_coefs         :: TVecCoef
    sqrtS                 :: TVecS
end

function SWTDataDipoleDeviceKA(host::Sunny.SWTDataDipole, backend, ::Type{T}=Float64) where T<:AbstractFloat
    lr_d    = _backend_array(backend, host.local_rotations, T)
    obs_d   = _backend_array(backend, host.observables_localized, T)
    sc_d    = _backend_array(backend, map(x -> StevensExpansionP{T}(x), host.stevens_coefs))
    sqrtS_d = _backend_array(backend, host.sqrtS, T)
    SWTDataDipoleDeviceKA(lr_d, obs_d, sc_d, sqrtS_d)
end

function Adapt.adapt_structure(to, data::SWTDataDipoleDeviceKA)
    local_rotations       = Adapt.adapt_structure(to, data.local_rotations)
    observables_localized = Adapt.adapt_structure(to, data.observables_localized)
    stevens_coefs         = Adapt.adapt_structure(to, data.stevens_coefs)
    sqrtS                 = Adapt.adapt_structure(to, data.sqrtS)
    SWTDataDipoleDeviceKA(local_rotations, observables_localized, stevens_coefs, sqrtS)
end

struct SpinWaveTheoryDeviceKA{TSys, TData} <: Sunny.AbstractSpinWaveTheory
    sys            :: TSys
    data           :: TData
    regularization :: Float64
end

function SpinWaveTheoryDeviceKA(host::Sunny.SpinWaveTheory, backend, ::Type{T}=Float64) where T<:AbstractFloat
    isa(host.data, Sunny.SWTDataDipole) || error(
        "SpinWaveTheoryDeviceKA only supports dipole-mode SpinWaveTheory. " *
        "Got data type $(typeof(host.data))."
    )
    return SpinWaveTheoryDeviceKA(
        SystemDeviceKA(host.sys, backend, T),
        SWTDataDipoleDeviceKA(host.data, backend, T),
        host.regularization,
    )
end

function Adapt.adapt_structure(to, swt::SpinWaveTheoryDeviceKA)
    sys            = Adapt.adapt_structure(to, swt.sys)
    data           = Adapt.adapt_structure(to, swt.data)
    regularization = Adapt.adapt_structure(to, swt.regularization)
    SpinWaveTheoryDeviceKA(sys, data, regularization)
end

Sunny.nflavors(::SpinWaveTheoryDeviceKA) = 1

function Sunny.nbands(swt::SpinWaveTheoryDeviceKA)
    return Sunny.nflavors(swt) * Sunny.natoms(swt.sys.crystal)
end

function Sunny.to_device(swt::Sunny.SpinWaveTheory, backend::KernelAbstractions.Backend,
                         ::Type{T}=Float64) where T<:AbstractFloat
    return SpinWaveTheoryDeviceKA(swt, backend, T)
end
