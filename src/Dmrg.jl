module Dmrg

export solvelinear

import Base

using ITensors:
    OneITensor,
    ITensor,
    dim,
    dag,
    prime,
    commoninds,
    uniqueinds,
    noprime,
    combiner,
    matrix,
    vector,
    permute

using ITensors.NDTensors:
    Algorithm,
    @Algorithm_str

using ITensorMPS:
    ITensorMPS,
    MPS,
    MPO,
    random_mps,
    inner,
    siteinds,
    linkind,
    linkinds,
    replacebond!,
    truncate!,
    orthogonalize!,
    sim,
    check_hascommoninds,
    site_range,
    nsite,
    Sweeps,
    sweepnext,
    ProjMPS,
    ProjMPO,
    scalartype,
    position!,
    lproj,
    rproj

using Adapt:
    adapt

using ITensors.NDTensors:
    expose

using TypeParameterAccessors:
    type_parameters

using Printf: @sprintf

using Logging:
    @logmsg,
    LogLevel,
    Debug

using Preferences:
    @load_preference

const loglevel = LogLevel(@load_preference("loglevel", default=Debug))

"""
Truncate using DMRG like algorithm
See "Time-evolution methods for matrix-product states" DOI: 10.1016/j.aop.2019.167998
Actually a sum with one term
"""
function ITensorMPS.truncate!(::Algorithm"dmrg", M; kwargs...)
    R = +(Algorithm("dmrg"), ProjMPS(M); init = M, kwargs...)
    return M .= R
end

"""
Sum using DMRG like algorithm
Right orthogonal inputs, right orthogonal output
"""
function Base.:+(
    ::Algorithm"dmrg",
    VPM::ProjMPS...;
    init = nothing,
    nsweeps = 10,
    tolerance = 1e-10,
    warn_converge = false,
    kwargs...
)
    TimeStartInNanoSeconds = time_ns()
    NTerms = length(VPM)
    if NTerms < 1
        error("Trying to sum 0 terms?")
    end

    Length = length(VPM[1])
    Sites = siteinds(VPM[1].M)
    Eltype = scalartype(VPM[1].M)
    T = type_parameters(expose(VPM[1].M[1]), 1)

    for i in 2:NTerms
        # check all terms have same siteinds
        check_hascommoninds(siteinds, VPM[1].M, VPM[i].M)
        Eltype = promote_type(Eltype, scalartype(VPM[i].M))
    end

    # initial guess
    if isnothing(init)
        X = random_mps(Eltype, Sites)
    else
        check_hascommoninds(siteinds, VPM[1].M, init)
        X = sim(linkinds, init)
    end
    X = adapt(T, X)

    VPM = map(copy, VPM)

    # right orthogonalise
    orthogonalize!(X, 1)
    map(VPM) do PM
        orthogonalize!(PM.M, 1)
        position!(PM, X, 1)
    end

    TotalSize = prod(dim.(Sites))
    function r(X)
        # check convergence using random ITensor
        z = adapt(T, random_mps(Sites; linkdims = 2))
        abs((inner(z, X) - mapreduce(PM -> inner(z, PM.M), +, VPM))) / TotalSize
    end
    Residue = r(X)
    TimeEndInNanoSeconds = time_ns()

    ResidueLog = typeof(Residue)[Residue]
    TimeLogInSeconds = Float64[(TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9]

    for _ in 1:nsweeps
        TimeStartInNanoSeconds = time_ns()
        for (n, ha) in sweepnext(Length; ncenter = nsite(VPM[1]))
            # shift site
            map(PM -> position!(PM, X, n), VPM)
            VE = createenvironment.(VPM)
            ortho = ha == 1 ? "left" : "right"
            replacebond!(VPM[1], X, n, sum(VE); ortho, kwargs...)
        end
        Residue = r(X)
        TimeEndInNanoSeconds = time_ns()

        push!(ResidueLog, Residue)
        push!(TimeLogInSeconds, (TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9)

        Residue <= tolerance && break # converged
    end

    @logmsg loglevel "dmrg :+ logs" ResidueLog TimeLogInSeconds
    if warn_converge && Residue > tolerance
        @warn @sprintf "dmrg :+ did not converge in %2d sweeps, residue %.3g" nsweeps Residue
    end
    return X
end

Base.:+(::Algorithm"dmrg", M...; kwargs...) = +(Algorithm("dmrg"), ProjMPS.(M)...; kwargs...)

"""
Solver linear system using DMRG like algorithm
Note this only works for single-site MPS
Convert to single-site before using this function
"""
function solvelinear(A::MPO, b::MPS; kwargs...)::MPS
    check_hascommoninds(siteinds, A, b)
    check_hascommoninds(siteinds, A, b')

    # Permute the indices to have a better memory layout
    # and minimize permutations
    A = permute(A, (linkind, siteinds, linkind))
    b = permute(b, (linkind, siteinds, linkind))

    # TODO: make nsite a choice
    nsite = 2
    PA = ProjMPO(A)
    PA = ITensorMPS.set_nsite!(PA, nsite)

    Pb = ProjMPS(b)
    Pb = ITensorMPS.set_nsite!(Pb, nsite)

    return solvelinear(PA, Pb; kwargs...)
end

"""
Solve linear system using DMRG like algorithm
See <https://doi.org/10.1137/110833142>
Heavy inspiration from ITensorMPS dmrg()
"""
function solvelinear(
    A::ProjMPO, b::ProjMPS;
    nsweeps = 10,
    tolerance = 1e-10,
    init::Union{MPS,Nothing} = nothing,
    noise::Union{Vector,Nothing} = nothing,
    warn_converge = false,
    kwargs...
)
    TimeStartInNanoSeconds = time_ns()
    Length = length(b)
    Sites = siteinds(b.M)
    Eltype = promote_type(scalartype(A.H), scalartype(b.M))
    T = type_parameters(expose(b.M[1]), 1) # storage type

    # initial guess
    if isnothing(init)
        x = random_mps(Eltype, Sites)
    else
        check_hascommoninds(siteinds, A.H, init)
        x = init
    end
    x = adapt(T, x)

    """
    # right orthogonalise
    if !isortho(x) || orthocenter(x) != 1
        orthogonalize!(x, 1)
    end
    @assert isortho(x) && orthocenter(x) == 1
    """

    A = position!(A, x, 1)
    b = position!(b, x, 1)

    z = adapt(T, random_mps(Sites; linkdims = 2))
    bz = inner(b.M, z)
    Residue = abs(inner(z', A.H, x) - bz) / abs(bz)
    TimeEndInNanoSeconds = time_ns()

    ResidueLog = typeof(Residue)[Residue]
    TimeLogInSeconds = Float64[(TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9]
    addnoise = false

    for sw in 1:nsweeps
        TimeStartInNanoSeconds = time_ns()
        # solve using built-in linear solver
        # TODO: change to some iterative solver if environment is too large
        for (n, ha) in sweepnext(Length; ncenter = nsite(A))
            # shift site
            A = position!(A, x, n)
            b = position!(b, x, n)

            # create environment tensors
            B = createenvironment(A)
            y = createenvironment(b)

            # combiners for indices
            ccomb = combiner(commoninds(B, y))
            ucomb = combiner(uniqueinds(B, y))

            # convert to matrices
            # TODO: use iterative solver to avoid full matrix
            # These lines are problematic, as ITensor allocates memory here unnecessarily
            B = B * ccomb * ucomb
            y = y * ccomb

            # common on columns, unique on rows
            cind = commoninds(B, y)
            uind = uniqueinds(B, y)

            # solve local system
            x_local = matrix(B, uind..., cind...) \ vector(y, cind...)

            # reform ITensor
            x_local = ITensor(x_local, uind) * dag(ucomb)
            x_local = noprime(x_local)

            ortho = ha == 1 ? "left" : "right"

            # noise term
            dx = nothing
            if !isnothing(noise) && addnoise
                no = sw > length(noise) ? 0.0 : noise[sw]
                dx = real(Eltype)(no) * noiseterm(A, x_local, ortho)
            end

            # replace local core depending on left or right sweep
            replacebond!(A, x, n, x_local, ortho = ortho, eigen_perturbation = dx; kwargs...)
            # does not actually do anything for now
            #replacebond!(y, x, n, x_local, ortho = ortho, eigen_perturbation = dx; kwargs...)
        end

        # check convergence using random ITensor
        z = adapt(T, random_mps(Sites; linkdims = 2))
        bz = inner(b.M, z)
        Residue = abs(inner(z', A.H, x) - bz) / abs(bz)

        # add noise if stuck in minimum
        # define stuck as not getting order of magnitude improvement
        residue_change = last(ResidueLog) - Residue
        if residue_change <= 0 || log10(residue_change) < 1
            addnoise = true
        else
            addnoise = false
        end
        TimeEndInNanoSeconds = time_ns()

        push!(ResidueLog, Residue)
        push!(TimeLogInSeconds, (TimeEndInNanoSeconds - TimeStartInNanoSeconds) / 1e9)

        Residue <= tolerance && break # converged
    end

    @logmsg loglevel "solvelinear logs" ResidueLog TimeLogInSeconds
    if warn_converge && Residue > tolerance
        @warn @sprintf "solvelinear did not converge in %2d sweeps, residue %.3g" nsweeps Residue
    end
    return x
end

"""
create environment tensor from ProjectorMPO
"""
function createenvironment(P::ProjMPO)::ITensor
    # taken from first part of product()
    itensor_map = Union{ITensor,OneITensor}[lproj(P)]
    append!(itensor_map, P.H[site_range(P)])
    push!(itensor_map, rproj(P))

    # combined evnironment
    return reduce(*, itensor_map)
end

"""
create environment tensor from ProjectorMPS
"""
function createenvironment(P::ProjMPS)::ITensor
    # taken from first part of product()
    itensor_map = dag.(prime.(P.M[site_range(P)], "Link"))
    !isnothing(lproj(P)) && push!(itensor_map, lproj(P))
    !isnothing(rproj(P)) && push!(itensor_map, rproj(P))

    # combined environment
    return reduce(*, itensor_map)
end

end
