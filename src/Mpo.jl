module Mpo

export
    hadamard_mpo

using TypeParameterAccessors:
    type_parameters

using Adapt:
    adapt

using ITensors.NDTensors:
    expose,
    Algorithm,
    @Algorithm_str

using ITensors:
    ITensors,
    ITensor,
    dag,
    sim,
    replaceinds!,
    replacetags!,
    tags,
    commoninds,
    dim,
    delta,
    dense,
    combiner,
    combinedind,
    factorize,
    rq

using ITensorMPS:
    ITensorMPS,
    AbstractMPS,
    MPS,
    MPO,
    Index,
    IndexSet,
    siteinds,
    linkind,
    linkinds,
    defaultlinktags,
    maxlinkdim,
    sim!,
    findsite,
    truncate!,
    orthogonalize,
    orthogonalize!,
    set_ortho_lims!

"""
returns the MPO representation of an MPS for performing a hadamard (elementwise)
product with another MPS
"""
function hadamard_mpo(M::MPS)
    hadamard_mpo(type_parameters(expose(M[1]), 1), M)
end

function hadamard_mpo(T::Type{<:AbstractArray}, InputMPS::MPS)
    InputMPS = copy(InputMPS)
    # TODO: parallelise outer loop
    for (ii, SiteVector) in enumerate(siteinds(all, InputMPS))
        for Site in SiteVector
            d = delta(Site, Site', Site'')
            d = adapt(T, dense(d))
            InputMPS[ii] *= d
            # prime! does not work because of multi-site
            # TODO: use prime! when it supports multi-site MPS
            replaceinds!(InputMPS[ii], [Site', Site''], [Site, Site'])
        end
    end
    sim!(linkinds, InputMPS)
    return convert(MPO, InputMPS)
end

"""
contracts MPO with another MPO/MPS
assumes length(A) <= length(B)
assumes only 1 site matches in A and B
supports different length MPO/MPS, and multi-site MPS
"""
function ITensors.contract(
    ::Algorithm"partial",
    A::MPO,
    B::AbstractMPS;
    truncate = false,
    kwargs...
)
    # In case A and B have the same link indices
    A = sim(linkinds, A)

    NA = length(A)
    NB = length(B)

    if NA > NB
        error("length(A) > length(B), try calling with reverse order")
    end

    B_sites = siteinds(all, B)
    B_out = typeof(B)(NB)

    for b in 1:NB
        a = findsite(A, B_sites[b])

        if isnothing(a)
            B_out[b] = B[b]
            continue
        end
        B_out[b] = B[b] * A[a]

        Al = linkinds(A, a - 1)
        Bl = linkinds(B, b - 1)
        l = vcat(Al, Bl)
        if !isempty(l) && b > 1
            t = linkind(B, b - 1)
            C = combiner(l)
            if !isnothing(t)
                replacetags!(C, tags(combinedind(C)), tags(t))
            end
            B_out[b] *= C
            B_out[b - 1] *= dag(C)
        end
    end

    if truncate
        truncate!(B_out; kwargs...)
    end

    return B_out
end

"""
Successive Deterministic Compression
based on Milbradt et al. (2025), DOI:10.48550/arXiv.2601.19650
"""
function ITensorMPS.contract(
    ::Algorithm"sdc",
    A::MPO,
    x::MPS,
    ::Val{:right};
    cutoff = 1.0e-15,
    maxdim = maxlinkdim(A) * maxlinkdim(x),
    mindim = 1,
    kwargs...
)
    Length = length(A)
    Length != length(x) &&
        throw(DimensionMismatch("lengths of MPO ($Length) and MPS ($(length(x))) do not match"))
    if Length == 1
        return MPS([A[1] * x[1]])
    end
    mindim = max(mindim, 1)
    requested_maxdim = maxdim
    OutputMPS = similar(x)

    any(i -> isempty(i), siteinds(commoninds, A, x)) &&
        error("In `contract(A::MPO, x::MPS)`, `A` and `x` must share a set of site indices")

    # In case A and x have the same link indices
    A = sim(linkinds, A)

    # orthogonalize makes SVDs faster
    A = orthogonalize(A, 1)
    x = orthogonalize(x, 1)

    # Store the left environment tensors
    Env = Vector{ITensor}(undef, Length)
    # Store environment sites
    EnvSites = Vector{IndexSet}(undef, Length - 1)

    # forward sweep
    Env[1] = x[1] * A[1]
    Env[2] = Env[1] # store to next index to preserve previous calculation
    EnvSites[1] = siteinds(A, 1; plev = 1)
    for j in 2:(Length - 1)
        Env[j] = Env[j] * x[j] * A[j]
        LeftInds = vcat(EnvSites[j - 1], siteinds(A, j; plev = 1))
        ProductOfDims = *(dim.(LeftInds)...)
        maxdim = min(ProductOfDims, requested_maxdim)
        _, R, _, l = factorize(Env[j], LeftInds...; maxdim, mindim, cutoff, kwargs...)
        EnvSites[j] = [l]
        Env[j + 1] = R
    end

    # backward sweep
    S = Env[Length] * x[Length] * A[Length]
    _, Q = rq(S, EnvSites[Length - 1]...; tags = defaultlinktags(Length-1))
    OutputMPS[Length] = Q
    R = conj(Q) * x[Length] * A[Length]
    for j in reverse(2:(Length - 1))
        S = Env[j] * R
        _, Q = rq(S, EnvSites[j - 1]...; tags = defaultlinktags(j-1))
        R = R * x[j] * A[j] * conj(Q)
        OutputMPS[j] = Q
    end
    OutputMPS[1] = R * x[1] * A[1]
    set_ortho_lims!(OutputMPS, 1:1)
    return OutputMPS
end

"SDC with reversed sweep orders"
function ITensorMPS.contract(
    ::Algorithm"sdc",
    A::MPO,
    x::MPS,
    ::Val{:left};
    cutoff = 1.0e-15,
    maxdim = maxlinkdim(A) * maxlinkdim(x),
    mindim = 1,
    kwargs...
)
    Legnth = length(A)
    Legnth != length(x) &&
        throw(DimensionMismatch("lengths of MPO ($Legnth) and MPS ($(length(x))) do not match"))
    if Legnth == 1
        return MPS([A[1] * x[1]])
    end
    mindim = max(mindim, 1)
    requested_maxdim = maxdim
    OutputMPS = similar(x)

    any(i -> isempty(i), siteinds(commoninds, A, x)) &&
        error("In `contract(A::MPO, x::MPS)`, `A` and `x` must share a set of site indices")

    # In case A and x have the same link indices
    A = sim(linkinds, A)

    # orthogonalize makes SVDs faster
    A = orthogonalize(A, Legnth)
    x = orthogonalize(x, Legnth)

    # Store the left environment tensors
    Env = Vector{ITensor}(undef, Legnth)
    # Store environment sites
    EnvSites = Vector{IndexSet}(undef, Legnth - 1)

    # forward sweep
    Env[Legnth] = x[Legnth] * A[Legnth]
    Env[Legnth - 1] = Env[Legnth]
    EnvSites[Legnth - 1] = siteinds(A, Legnth; plev = 1)
    for j in reverse(2:(Legnth - 1))
        Env[j] = Env[j] * x[j] * A[j]
        LeftInds = vcat(EnvSites[j], siteinds(A, j; plev = 1))
        ProductOfDims = *(dim.(LeftInds)...)
        maxdim = min(ProductOfDims, requested_maxdim)
        _, R, _, l = factorize(Env[j], LeftInds...; maxdim, mindim, cutoff, kwargs...)
        EnvSites[j - 1] = [l]
        Env[j - 1] = R
    end

    # backward sweep
    S = Env[1] * x[1] * A[1]
    _, Q = rq(S, EnvSites[1]...; tags = "Link,l=1)")
    OutputMPS[1] = Q
    R = conj(Q) * x[1] * A[1]
    for j in 2:(Legnth - 1)
        S = Env[j] * R
        _, Q = rq(S, EnvSites[j]...; tags = "Link,l=$(j)")
        R = R * x[j] * A[j] * conj(Q)
        OutputMPS[j] = Q
    end
    OutputMPS[Legnth] = R * x[Legnth] * A[Legnth]
    set_ortho_lims!(OutputMPS, Legnth:Legnth)
    return OutputMPS
end

"default to left orthogonal"
ITensorMPS.contract(::Algorithm"sdc", A, x; ortho = "left", kwargs...) =
    ITensorMPS.contract(Algorithm("sdc"), A, x, Val(Symbol(ortho)); kwargs...)

end # module Mpo

