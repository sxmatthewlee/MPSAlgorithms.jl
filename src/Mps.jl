module Mps

export
    # methods
    getbackend,
    toITensor,
    todense,
    # mps creation
    fill_mps,
    ones_mps,
    zeros_mps

using ITensors:
    ITensor,
    Index,
    Indices,
    array,
    dag,
    combiner,
    combinedind,
    @disable_warn_order

using ITensors.NDTensors.Expose: expose

using ITensorMPS:
    AbstractMPS,
    MPS,
    siteinds,
    defaultlinktags

using TypeParameterAccessors:
    type_parameters

using Adapt:
    adapt

"""get Array backend for MPS/MPO, useful for checking data moved to GPU"""
function getbackend(M::AbstractMPS)
    return type_parameters(expose(first(M)), 1)
end

"""
Converts MPS/MPO to ITensor by contracting all cores
"""
function toITensor(InputMPS::AbstractMPS)::ITensor
    return @disable_warn_order foldl(*, InputMPS)
end

"""
Converts MPS to a dense array
Uses foldl(), so index ordering is left to right
"""
function todense(InputMPS::MPS, Shape::Tuple{Vararg{<:Integer}})
    return reshape(array(toITensor(InputMPS)), Shape)
end

"possible siteind types"
SiteType = Union{I,Vector{I}} where {I<:Indices}

"creates MPS filled with value with no links"
function fill_mps(Value::T, Sites::SiteType) where {T<:Number}
    Length = length(Sites)
    OutputMPS = MPS(Length)

    if Length == 1
        OutputMPS[1] = ITensor(Value, Sites[1])
        return OutputMPS
    end

    OutputMPS[1] = ITensor(Value, Sites[1])
    for n in 1:Length
        OutputMPS[n] = ITensor(Value, Sites[n])
    end

    return OutputMPS
end

"creates MPS filled with value with linkdim=1"
function fill_mps_link(Value::T, Sites::SiteType) where {T<:Number}
    Length = length(Sites)
    OutputMPS = MPS(Length)

    if Length == 1
        OutputMPS[1] = ITensor(Value, Sites[1])
        return OutputMPS
    end

    Links = [Index(1; tags = defaultlinktags(n)) for n in 1:(Length - 1)]
    OutputMPS[1] = ITensor(Value, Sites[1], Links[1])
    for n in 2:(Length - 1)
        OutputMPS[n] = ITensor(Value, dag(Links[n - 1]), Sites[n], Links[n])
    end
    OutputMPS[Length] = ITensor(Value, dag(Links[Length - 1]), Sites[Length])

    return OutputMPS
end

"value is converted to eltupe of MPS[1], use siteinds(M) if this is undesired"
function fill_mps(Value::T, M::MPS) where {T<:Number}
    if length(M) == 0
        return MPS()
    end
    Value = eltype(first(M))(Value)
    backend = getbackend(M)
    Sites = siteinds(all, M)
    return adapt(backend, fill_mps(Value, Sites))
end

"""
MPS representing ones() in dense form
"""
function ones_mps(::Type{T}, Sites::SiteType) where {T<:Number}
    return fill_mps(one(T), Sites)
end

ones_mps(Sites) = fill_mps(1.0, Sites)

"""
MPS representing zeros() in dense form
"""
function zeros_mps(::Type{T}, Sites::SiteType) where {T<:Number}
    return fill_mps(zero(T), Sites)
end

zeros_mps(Sites) = fill_mps(0.0, Sites)

end # module Mps

