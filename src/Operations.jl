module Operations

export
    sum,
    reciprocate,
    sqrt_mps,
    invsqrt_mps

import Base

using ITensors:
    dim,
    Algorithm

using ITensorMPS:
    @Algorithm_str,
    AbstractMPS,
    MPS,
    MPO,
    apply,
    siteinds,
    inner,
    orthogonalize,
    orthogonalize!,
    check_hascommoninds,
    scalartype

using ..Mps:
    ones_mps

using ..Mpo:
    hadamard_mpo

using ..Dmrg:
    solvelinear

using Printf: @sprintf

using Logging:
    @logmsg,
    LogLevel,
    Debug

using Preferences:
    @load_preference

const loglevel = LogLevel(@load_preference("loglevel", default=Debug))

const default_aalg = Algorithm("densitymatrix")
const default_calg = Algorithm("cbc")

"sum reduce MPS to find sum of all elements"
function Base.sum(M::MPS)
    I = ones_mps(M)
    return inner(I, M)
end

"""
elementwise reciprocate MPS using Newton-Raphson of f(x) = 1/x - D
initial guess must ensure xD < 2, or result will diverge
"""
function reciprocate(M::MPS, Init::MPS; kwargs...)
    return _reciprocate(M, Init, hadamard_mpo(M); kwargs...)
end

"""
elementwise reciprocate MPS initialised using polynomial approximation
For a good approximation, see DOI:10.1145/3708472
"""
function reciprocate(
    M::MPS,
    Polynomial::NTuple{3,T};
    kwargs...
) where {T<:Number}
    # get kwargs
    aalg = get(kwargs, :aalg, default_aalg)
    calg = get(kwargs, :calg, default_calg)
    cutoff = get(kwargs, :cutoff, 1e-12)
    maxdim = get(kwargs, :maxdim, Inf)
    mindim = get(kwargs, :mindim, 1)

    N = length(M)
    M = orthogonalize(M, N)
    D = hadamard_mpo(M)
    orthogonalize!(D, N)

    M2 = apply(D, M; alg = calg, cutoff, maxdim, mindim)
    Init = +(Polynomial[1] * ones_mps(M), Polynomial[2] * M, Polynomial[3] * M2; alg = aalg, cutoff, maxdim, mindim)
    return _reciprocate(M, Init, D; kwargs...)
end

function _reciprocate(
    M::MPS,
    Init::MPS,
    D::MPO;
    aalg = default_aalg,
    calg = default_calg,
    nsweeps::Int = 10,
    tolerance::Float64 = 1e-9,
    div_n = 3,
    div_c = 1e3,
    aalg_tolerance::Float64 = 1e-6,
    admrgsweeps::Int = 1,
    admrgtolerance = 1e-10,
    warn_converge = false,
    kwargs...
)::MPS
    TimeStartInNanoSeconds = time_ns()
    check_hascommoninds(siteinds, M, Init)
    TotalSize = reduce(*, dim.(siteinds(all, M))) # total physical size
    Length = length(M)

    # orthogonalize for optimal runtime
    X = orthogonalize(Init, Length)
    M = orthogonalize(M, Length)
    D = orthogonalize(D, Length)

    calculateresidue(X) = abs(inner(X, M) - TotalSize) / TotalSize
    Residue = calculateresidue(X)
    TimeEndInNanoSeconds = time_ns()

    ResidueLog = typeof(Residue)[Residue]
    TimeLogInSeconds = Float64[(TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9]
    MinimumResidue = Inf

    for ii in 1:nsweeps
        TimeStartInNanoSeconds = time_ns()
        H = hadamard_mpo(X)
        X2 = apply(H, X; alg = calg, kwargs...)
        DX2 = apply(D, X2; alg = calg, kwargs...)
        # use default aalg if far, dmrg addition algorithm for accuracy when close
        # DM addition only 1e-8 when x_{i+1} ≈ x_{i}, dmrg 1e-15 in double precision
        # but only for small tests, generally limit to 1 sweep
        if Residue > aalg_tolerance
            X = +(2 * X, -DX2; alg = aalg, kwargs...)
        else
            X = +(2 * X, -DX2;
                alg = "dmrg", init = X,
                nsweeps = admrgsweeps, tolerance = admrgtolerance,
                warn_converge, kwargs...)
        end
        orthogonalize!(X, Length) # optimise for apply
        Residue = calculateresidue(X)
        TimeEndInNanoSeconds = time_ns()

        push!(ResidueLog, Residue)
        push!(TimeLogInSeconds, (TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9)
        MinimumResidue = min(Residue, MinimumResidue)

        if Residue < tolerance
            # converged
            break
        elseif ii > div_n && Residue > MinimumResidue * div_c
            # diverging result
            @logmsg loglevel "reciprocate logs" ResidueLog
            error("diverging result, residue=$Residue")
        end
    end

    @logmsg loglevel "reciprocate logs" ResidueLog TimeLogInSeconds
    if warn_converge && Residue > tolerance
        @warn @sprintf "reciprocate did not converge in %2d sweeps, residue %.3g" nsweeps Residue
    end
    return X
end

"""
elementwise square root of MPS using Newton-Raphson
deprecated, since it uses solvelinear which is much worse than reciprocate
all elements must be positive
"""
function sqrt_mps(
    M::MPS;
    aalg = default_aalg,
    calg = default_calg,
    sqrtsweeps::Int = 3,
    sqrttolerance::Float64 = 1e-9,
    divsweeps::Int = 5,
    divtolerance::Float64 = 1e-9,
    warn_converge = false,
    kwargs...
)::MPS
    TimeStartInNanoSeconds = time_ns()

    TargetValue = sum(M)
    calculateresidue(X) = abs(inner(X, X) - TargetValue) / TargetValue
    residue = calculateresidue(M)
    TimeEndInNanoSeconds = time_ns()

    ResidueLog = typeof(residue)[residue]
    TimeLogInSeconds = Float64[(TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9]

    # iteration
    X = copy(M)
    X_dot = hadamard_mpo(X)
    for _ in 1:sqrtsweeps
        TimeStartInNanoSeconds = time_ns()
        MOnX = solvelinear(X_dot, M; nsweeps = divsweeps, tolerance = divtolerance, warn_converge, kwargs...)
        X = 0.5 * +(X, MOnX; alg = aalg, kwargs...)
        X_dot = hadamard_mpo(X)
        residue = calculateresidue(X)
        TimeEndInNanoSeconds = time_ns()

        push!(ResidueLog, residue)
        push!(TimeLogInSeconds, (TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9)

        residue <= sqrttolerance && break # converged
    end

    @logmsg loglevel "sqrt_mps logs" ResidueLog TimeLogInSeconds
    if warn_converge && residue > sqrttolerance
        @warn @sprintf "sqrt did not converge in %2d sweeps, residue %.3g" nsweeps residue
    end
    return X
end

"uses reciprocate instead of solvelinear"
function sqrt_mps(
    M::MPS, InitOrPolynomial;
    aalg = default_aalg,
    calg = default_calg,
    sqrtsweeps::Int = 3,
    sqrttolerance::Float64 = 1e-9,
    divsweeps::Int = 5,
    divtolerance::Float64 = 1e-9,
    warn_converge = false,
    kwargs...
)::MPS
    TimeStartInNanoSeconds = time_ns()

    M = orthogonalize(M, length(M)) # optimise for apply

    TargetValue = sum(M)
    calculateresidue(X) = abs(inner(X, X) - TargetValue) / TargetValue
    Residue = calculateresidue(M)
    TimeEndInNanoSeconds = time_ns()

    ResidueLog = typeof(Residue)[Residue]
    TimeLogInSeconds = Float64[(TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9]

    # iteration
    X = copy(M)
    for _ in 1:sqrtsweeps
        TimeStartInNanoSeconds = time_ns()
        rX = reciprocate(X, InitOrPolynomial;
            aalg, calg, nsweeps = divsweeps, tolerance = divtolerance, warn_converge, kwargs...)
        rX_dot = hadamard_mpo(rX)
        rXM = apply(rX_dot, M; alg = calg, kwargs...)
        X = 0.5 * +(X, rXM; alg = aalg, kwargs...)
        orthogonalize!(X, length(X))
        Residue = calculateresidue(X)
        TimeEndInNanoSeconds = time_ns()

        push!(ResidueLog, Residue)
        push!(TimeLogInSeconds, (TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9)

        Residue <= sqrttolerance && break # converged
    end

    @logmsg loglevel "sqrt_mps logs" ResidueLog TimeLogInSeconds
    if warn_converge && Residue > sqrttolerance
        @warn @sprintf "sqrt did not converge in %2d sweeps, residue %.3g" nsweeps Residue
    end
    return X
end

function invsqrt_mps(
    InputMPS::MPS,
    Init::MPS;
    aalg = default_aalg,
    calg = default_calg,
    nsweeps::Int = 10,
    tolerance::Float64 = 1e-9,
    warn_converge = false,
    kwargs...
)
    TimeStartInNanoSeconds = time_ns()
    T = scalartype(InputMPS)

    InputCopy = orthogonalize(InputMPS, length(InputMPS))
    X = orthogonalize(Init, length(Init))

    HalfD_op = T(0.5) * hadamard_mpo(InputCopy)
    ThreeHalfs = T(1.5) * ones_mps(InputCopy)
    TimeEndInNanoSeconds = time_ns()

    TimeLogInSeconds = Float64[(TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9]
    for _ in 1:nsweeps
        TimeStartInNanoSeconds = time_ns()
        X_op = hadamard_mpo(X)
        X2 = apply(X_op, X; alg = calg, kwargs...)
        HalfDX2 = apply(HalfD_op, X2; alg = calg, kwargs...)
        HalfThreeMinusDX2 = +(ThreeHalfs, -HalfDX2; alg = aalg, kwargs...)
        X = apply(X_op, HalfThreeMinusDX2; alg = calg, kwargs...)
        TimeEndInNanoSeconds = time_ns()

        push!(TimeLogInSeconds, (TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9)
    end

    @logmsg loglevel "invsqrt_mps logs" TimeLogInSeconds
    return X
end

"combine addition by densitymatrix then dmrg"
function Base.:+(
    ::Algorithm"dmdmrg", VM::MPST...; kwargs...
) where {MPST<:AbstractMPS}
    Res = +(Algorithm"densitymatrix"(), VM...; kwargs...)
    return +(Algorithm"dmrg"(), VM...; init = Res, kwargs...)
end

end # module Operations

