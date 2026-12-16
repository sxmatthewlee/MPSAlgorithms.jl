module FiniteDifferences

export
    shift_mpo,
    diff_mpo,
    average_mpo,
    boxfilter_mpo

using ITensors:
    Index,
    IndexSet,
    ITensor,
    dag

using ITensorMPS:
    MPS,
    MPO,
    defaultlinktags

"""
shift left MPO for quantics MPS
tensor stucture:
    |
L - C^n - R
    |
notation:
up + left -> down  (right)
a  + carry -> b    (carry out)
carry out: 0 -> 1, +1 -> 2
"""
function shift_mpo(Sites::Vector{<:Index})
    C = zeros((2, 2, 2, 2))   # up, left, down, right
    # 1 left: +0
    C[1, 1, 1, 1] = 1    # 0 + 0 -> 0 (0)
    C[2, 1, 2, 1] = 1    # 1 + 0 -> 1 (0)

    # 2 left: +1
    C[1, 2, 2, 1] = 1    # 0 + 1 -> 1 (0)
    C[2, 2, 1, 2] = 1    # 1 + 1 -> 0 (+1)

    L = [0 1] # coefficients
    R = [1 1] # sum all parts

    Length = length(Sites)
    OutputMPO = MPO(Length)

    Links = [Index(2, tags = defaultlinktags(ii)) for ii in 1:(Length - 1)] # links

    for (ii, Site) in enumerate(Sites)
        if ii == 1
            EdgeIndex = Index(2)
            LT = ITensor(L, EdgeIndex)
            OutputMPO[ii] = ITensor(C, Site, dag(EdgeIndex), Site', Links[ii]) * LT
        elseif ii == Length
            EdgeIndex = Index(2)
            RT = ITensor(R, dag(EdgeIndex))
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', EdgeIndex) * RT
        else
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', Links[ii])
        end
    end

    return OutputMPO
end

"""
```
diff_mpo([T=Float64,] sites::IndexSet, derivative::Int, accuracy::Int)::MPO
```

MPO for finite difference for quantics MPS for selected derivative order and accuracy
"""
function diff_mpo(
    T::Type{<:Number},
    Sites::IndexSet,
    DerivativeOrder::Int,
    SpatialAccuracy::Int
)
    if DerivativeOrder == 1
        if SpatialAccuracy == 2
            L = T[0, -1 / 2]
            return diff_pm1(Sites, L, false)
        elseif SpatialAccuracy == 4
            L = T[0, -2 / 3, 1 / 12]
            return diff_pm2(Sites, L, false)
        elseif SpatialAccuracy == 8
            L = T[0, -4 / 5, 1 / 5, -4 / 105, 1 / 280]
            return diff_pm4(Sites, L, false)
        end
    elseif DerivativeOrder == 2
        if SpatialAccuracy == 2
            L = T[-2, 1]
            return diff_pm1(Sites, L, true)
        elseif SpatialAccuracy == 4
            L = T[-5 / 2, 4 / 3, -1 / 2]
            return diff_pm2(Sites, L, true)
        elseif SpatialAccuracy == 8
            L = T[-205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560]
            return diff_pm4(Sites, L, true)
        end
    end
    error("Derivative=$DerivativeOrder, Accuracy=$SpatialAccuracy not implemented")
end

diff_mpo(args...) = diff_mpo(Float64, args...)

"""
MPO for a box filter
each point is the average of ±NeighbourPoints neighbouring points """
function boxfilter_mpo(
    T::Type{<:Number},
    SitesVector::Vector{<:IndexSet},
    NeighbourPoints::Int
)
    ComponentMPOVector = [average_mpo(T, Sites, NeighbourPoints) for Sites in SitesVector]
    return MPO(vcat(map(x -> getproperty(x, :data), ComponentMPOVector)...))
end

boxfilter_mpo(args...) = boxfilter_mpo(Float64, args...)

"""
finite difference for ±1 indices, length(L)==2
L are coefficients for indices [0, -1]
sym=true|false determines whether the fd is symmetric or antisymmetric

tensor stucture:
    |
L - C^(1:n) - R
    |
notation:
up + left -> down  (right)
a  + carry -> b    (carry out)
carry out: 0 -> 1, +1 -> 2, -1 -> 3
"""
function diff_pm1(
    Sites::IndexSet,
    Coefficients::Vector{T},
    Symmetric::Bool
) where {T<:AbstractFloat}
    @assert length(Coefficients) == 2
    s = Symmetric ? one(T) : -one(T)

    C = zeros(T, (2, 3, 2, 3))   # up, left, down, right
    # 1 left: +0
    C[1, 1, 1, 1] = 1    # 0 + 0 -> 0 (0)
    C[2, 1, 2, 1] = 1    # 1 + 0 -> 1 (0)

    # 2 left: +1
    C[1, 2, 2, 1] = 1    # 0 + 1 -> 1 (0)
    C[2, 2, 1, 2] = 1    # 1 + 1 -> 0 (+1)

    # 3 left: -1
    C[1, 3, 2, 3] = 1    # 0 - 1 -> 1 (-1)
    C[2, 3, 1, 1] = 1    # 1 - 1 -> 0 (0)

    Coefficients = T[Coefficients[1], Coefficients[2], s * Coefficients[2]]
    R = [1 1 1] # sum all parts

    Length = length(Sites)
    OutputMPO = MPO(Length)

    Links = [Index(3, tags = defaultlinktags(ii)) for ii in 1:(Length - 1)]

    for (ii, s) in enumerate(Sites)
        if ii == 1
            EdgeIndex = Index(3)
            LT = ITensor(Coefficients, EdgeIndex)
            OutputMPO[ii] = ITensor(C, s, dag(EdgeIndex), s', Links[ii]) * LT
        elseif ii == Length
            EdgeIndex = Index(3)
            RT = ITensor(R, dag(EdgeIndex))
            OutputMPO[ii] = ITensor(C, s, dag(Links[ii - 1]), s', EdgeIndex) * RT
        else
            OutputMPO[ii] = ITensor(C, s, dag(Links[ii - 1]), s', Links[ii])
        end
    end

    return OutputMPO
end

"""
finite difference for ±2 indices, length(L)==3
L are coefficients for indices [0, -1, -2]
sym=true|false determines whether the fd is symmetric or antisymmetric

tensor stucture:
    |    |
L - C1 - C^(2:n) - R
    |    |
notation:
up + left -> down  (right)
a  + carry -> b    (carry out)
carry out: 0 -> 1, +1 -> 2, -1 -> 3, ±2 -> 4
see comments for more on last nodes
"""
function diff_pm2(
    Sites::IndexSet,
    Coefficients::Vector{T},
    Symmetric::Bool
) where {T<:AbstractFloat}
    @assert length(Coefficients) == 3
    s = Symmetric ? one(T) : -one(T)

    C = zeros(T, (2, 3, 2, 3))   # up, left, down, right

    # 1 left: +0
    C[1, 1, 1, 1] = 1    # 0 + 0 -> 0 (0)
    C[2, 1, 2, 1] = 1    # 1 + 0 -> 1 (0)

    # 2 left: +1
    C[1, 2, 2, 1] = 1    # 0 + 1 -> 1 (0)
    C[2, 2, 1, 2] = 1    # 1 + 1 -> 0 (+1)

    # 3 left: -1
    C[1, 3, 2, 3] = 1    # 0 - 1 -> 1 (-1)
    C[2, 3, 1, 1] = 1    # 1 - 1 -> 0 (0)

    # 1 node
    C1 = zeros(T, (2, 4, 2, 3))
    # first block same as central nodes
    C1[:, 1:3, :, 1:3] = C

    # 4 left: +-2
    C1[1, 4, 1, 2] = 1    # 0 + 2 -> 0 (+1)
    C1[2, 4, 2, 2] = 1    # 1 + 2 -> 1 (+1)
    C1[1, 4, 1, 3] = s    # 0 - 2 -> 0 (-1)
    C1[2, 4, 2, 3] = s    # 1 - 2 -> 1 (-1)

    Coefficients = T[Coefficients[1], Coefficients[2], s * Coefficients[2], Coefficients[3]]
    R = T[1, 1, 1] # sum all parts

    Length = length(Sites)
    OutputMPO = MPO(Length)

    Links = [Index(3, defaultlinktags(ii)) for ii in 1:(Length - 1)]

    for (ii, Site) in enumerate(Sites)
        if ii == 1
            EdgeIndex = Index(4)
            LT = ITensor(Coefficients, EdgeIndex)
            OutputMPO[ii] = ITensor(C1, Site, dag(EdgeIndex), Site', Links[ii]) * LT
        elseif ii == Length
            EdgeIndex = Index(3)
            RT = ITensor(T, R, dag(EdgeIndex))
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', EdgeIndex) * RT
        else
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', Links[ii])
        end
    end

    return OutputMPO
end

"""
finite difference for ±3 indices, length(L)==4
L are coefficients for indices [0, -1, -2, -3]
sym=true|false determines whether the fd is symmetric or antisymmetric

tensor stucture:
    |    |    |
L - C1 - C2 - C^(3:n) - R
    |    |    |
notation:
up + left -> down  (right)
a  + carry -> b    (carry out)
carry out: 0 -> 1, +1 -> 2, -1 -> 3, ±2 -> 4, ±3 -> 5
see comments for more on last nodes
"""
function diff_pm3(
    Sites::IndexSet,
    Coefficients::Vector{T},
    Symmetric::Bool
) where {T<:AbstractFloat}
    @assert length(Coefficients) == 4
    s = Symmetric ? one(T) : -one(T)

    C = zeros(T, (2, 3, 2, 3))   # up, left, down, right

    # 1 left: +0
    C[1, 1, 1, 1] = 1    # 0 + 0 -> 0 (0)
    C[2, 1, 2, 1] = 1    # 1 + 0 -> 1 (0)

    # 2 left: +1
    C[1, 2, 2, 1] = 1    # 0 + 1 -> 1 (0)
    C[2, 2, 1, 2] = 1    # 1 + 1 -> 0 (+1)

    # 3 left: -1
    C[1, 3, 2, 3] = 1    # 0 - 1 -> 1 (-1)
    C[2, 3, 1, 1] = 1    # 1 - 1 -> 0 (0)

    # 2 node
    C2 = zeros(T(2, 5, 2, 3))
    # first block same as central nodes
    C2[:, 1:3, :, :] = C

    # 4 left: +2
    C2[1, 4, 1, 2] = 1   # 0 + 2 -> 0 (+1)
    C2[2, 4, 2, 2] = 1   # 1 + 2 -> 1 (+1)

    # 5 left: -2
    C2[1, 5, 1, 3] = 1   # 0 - 2 -> 0 (-1)
    C2[2, 5, 2, 3] = 1   # 1 - 2 -> 1 (-1)

    # 1 node
    C1 = zeros((2, 5, 2, 5))
    # first block same as central nodes
    C1[:, 1:3, :, 1:3] = C

    # 4 left: +-2
    C1[1, 4, 1, 2] = 1    # 0 + 2 -> 0 (+1)
    C1[2, 4, 2, 2] = 1    # 1 + 2 -> 1 (+1)
    C1[1, 4, 1, 3] = s    # 0 - 2 -> 0 (-1)
    C1[2, 4, 2, 3] = s    # 1 - 2 -> 1 (-1)

    # 5 left: +-3
    C1[1, 5, 2, 2] = 1    # 0 + 3 -> 1 (+1)
    C1[2, 5, 1, 4] = 1    # 1 + 3 -> 0 (+2)
    C1[1, 5, 2, 5] = s    # 0 - 3 -> 1 (-2)
    C1[2, 5, 1, 3] = s    # 1 - 3 -> 0 (-1)

    Coefficients = T[Coefficients[1], Coefficients[2], s * Coefficients[2], Coefficients[3], Coefficients[4]]
    R = [1, 1, 1] # sum all parts

    Length = length(Sites)
    OutputMPO = MPO(Length)

    Links = [Index(5, defaultlinktags(1)); [Index(3, defaultlinktags(ii)) for ii in 2:(Length - 1)]]

    for (ii, Site) in enumerate(Sites)
        if ii == 1
            EdgeIndex = Index(5)
            LT = ITensor(Coefficients, EdgeIndex)
            OutputMPO[ii] = ITensor(C1, Site, dag(EdgeIndex), Site', Links[ii]) * LT
        elseif ii == 2
            OutputMPO[ii] = ITensor(C2, Site, dag(Links[ii - 1]), Site', Links[ii])
        elseif ii == Length
            EdgeIndex = Index(3)
            RT = ITensor(R, dag(EdgeIndex))
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', EdgeIndex) * RT
        else
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', Links[ii])
        end
    end

    return OutputMPO
end

"""
finite difference for ±4 indices, length(L)==5
L are coefficients for indices [0, -1, -2, -3, -4]
sym=true|false determines whether the fd is symmetric or antisymmetric

tensor stucture:
    |    |    |
L - C1 - C2 - C^(3:n) - R
    |    |    |
notation:
up + left -> down  (right)
a  + carry -> b    (carry out)
carry out: 0 -> 1, +1 -> 2, -1 -> 3, ±2 -> 4, ±3 -> 5, ±4 -> 6
see comments for more on last nodes
"""
function diff_pm4(
    Sites::IndexSet,
    Coefficients::Vector{T},
    Symmetric::Bool
) where {T<:AbstractFloat}
    @assert length(Coefficients) == 5
    s = Symmetric ? one(T) : -one(T)

    C = zeros(T, (2, 3, 2, 3))   # up, left, down, right

    # 1 left: +0
    C[1, 1, 1, 1] = 1    # 0 + 0 -> 0 (0)
    C[2, 1, 2, 1] = 1    # 1 + 0 -> 1 (0)

    # 2 left: +1
    C[1, 2, 2, 1] = 1    # 0 + 1 -> 1 (0)
    C[2, 2, 1, 2] = 1    # 1 + 1 -> 0 (+1)

    # 3 left: -1
    C[1, 3, 2, 3] = 1    # 0 - 1 -> 1 (-1)
    C[2, 3, 1, 1] = 1    # 1 - 1 -> 0 (0)

    # 2 node
    C2 = zeros(T, (2, 5, 2, 3))
    # first block same as central nodes
    C2[:, 1:3, :, :] = C

    # 4 left: +2
    C2[1, 4, 1, 2] = 1   # 0 + 2 -> 0 (+1)
    C2[2, 4, 2, 2] = 1   # 1 + 2 -> 1 (+1)

    # 5 left: -2
    C2[1, 5, 1, 3] = 1   # 0 - 2 -> 0 (-1)
    C2[2, 5, 2, 3] = 1   # 1 - 2 -> 1 (-1)

    # 1 node
    C1 = zeros((2, 6, 2, 5))
    # first block same as central nodes
    C1[:, 1:3, :, 1:3] = C

    # 4 left: +-2
    C1[1, 4, 1, 2] = 1    # 0 + 2 -> 0 (+1)
    C1[2, 4, 2, 2] = 1    # 1 + 2 -> 1 (+1)
    C1[1, 4, 1, 3] = s    # 0 - 2 -> 0 (-1)
    C1[2, 4, 2, 3] = s    # 1 - 2 -> 1 (-1)

    # 5 left: +-3
    C1[1, 5, 2, 2] = 1    # 0 + 3 -> 1 (+1)
    C1[2, 5, 1, 4] = 1    # 1 + 3 -> 0 (+2)
    C1[1, 5, 2, 5] = s    # 0 - 3 -> 1 (-2)
    C1[2, 5, 1, 3] = s    # 1 - 3 -> 0 (-1)

    # 6 left: +-4
    C1[1, 6, 1, 4] = 1    # 0 + 4 -> 0 (+2)
    C1[2, 6, 2, 4] = 1    # 1 + 4 -> 1 (+2)
    C1[1, 6, 1, 5] = s    # 0 - 4 -> 0 (-2)
    C1[2, 6, 2, 5] = s    # 1 - 4 -> 1 (-2)

    Coefficients = T[
        Coefficients[1], Coefficients[2], s * Coefficients[2],
        Coefficients[3], Coefficients[4], Coefficients[5]
    ]
    R = [1, 1, 1] # sum all parts

    Length = length(Sites)
    OutputMPO = MPO(Length)

    Links = [Index(5, defaultlinktags(1)); [Index(3, defaultlinktags(ii)) for ii in 2:(Length - 1)]]

    for (ii, Site) in enumerate(Sites)
        if ii == 1
            EdgeIndex = Index(6)
            LT = ITensor(Coefficients, EdgeIndex)
            OutputMPO[ii] = ITensor(C1, Site, dag(EdgeIndex), Site', Links[ii]) * LT
        elseif ii == 2
            OutputMPO[ii] = ITensor(C2, Site, dag(Links[ii - 1]), Site', Links[ii])
        elseif ii == Length
            EdgeIndex = Index(3)
            RT = ITensor(R, dag(EdgeIndex))
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', EdgeIndex) * RT
        else
            OutputMPO[ii] = ITensor(C, Site, dag(Links[ii - 1]), Site', Links[ii])
        end
    end

    return OutputMPO
end

"""
±n point average for quantics MPS
tensor stucture:
    |
L - C^n - R
    |
notation:
up + left -> down (right)
a  + carry -> b    (carry out)
carry out: 0 -> 1, +1 -> 2, -1 -> 3
"""
function average_mpo(T::Type{<:Number}, Sites::IndexSet, NPoints::Int)
    L = fill(one(T) / (2 * NPoints + 1), NPoints + 1)
    if NPoints == 1
        return diff_pm1(Sites, L, true)
    elseif NPoints == 2
        return diff_pm2(Sites, L, true)
    elseif NPoints == 3
        return diff_pm3(Sites, L, true)
    elseif NPoints == 4
        return diff_pm4(Sites, L, true)
    end
    error("NPoints=$NPoints not implemented")
end

end # module FiniteDIffernces

