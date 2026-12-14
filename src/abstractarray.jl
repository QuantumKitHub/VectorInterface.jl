# Vector interface implementation for subtypes of `AbstractArray`
##################################################################
const BLAS1Vector{T <: BlasFloat} = Union{DenseArray{T}, StridedVector{T}}
const BLAS2Vector{T <: BlasFloat} = DenseArray{T}

# scalartype
#------------
scalartype(::Type{A}) where {T, A <: AbstractArray{T}} = scalartype(T) # recursive

# zerovector & zerovector!!
#---------------------------
# because broadcasting treats zero-dimensional arrays special
function zerovector(x::AbstractArray{<:Any, 0}, ::Type{S}) where {S <: Number}
    return fill(zerovector(x[], S))
end
function zerovector(x::AbstractArray, ::Type{S}) where {S <: Number}
    return zerovector.(x, S)
end

function zerovector!(x::AbstractArray{<:Number})
    return fill!(x, zero(scalartype(x)))
end
function zerovector!(x::AbstractArray)
    T = eltype(x)
    for I in eachindex(x)
        if isbitstype(T) || isassigned(x, I)
            x[I] = zerovector!!(x[I])
        else
            x[I] = zero(eltype(x))
        end
    end
    return x
end

zerovector!!(x::AbstractArray) = zerovector!(x)

# scale, scale! & scale!!
#-------------------------
function scale(x::DenseArray{<:Number}, α::Number)
    y = similar(x, promote_scale(x, α))
    y .= scale.(x, α)
    return y
end
# because broadcasting treats zero-dimensional arrays special, use map
scale(x::AbstractArray, α::Number) = map(Base.Fix2(scale, α), x)
function scale!(x::AbstractArray, α::Number)
    α === One() && return x
    x .= scale!!.(x, α)
    return x
end
function scale!(y::AbstractArray, x::AbstractArray, α::Number)
    y .= scale!!.(y, x, α)
    return y
end

function scale!!(x::AbstractArray, α::Number)
    α === One() && return x
    if promote_scale(x, α) <: scalartype(x)
        return scale!(x, α)
    else
        return scale!!.(x, α)
    end
end
function scale!!(y::AbstractArray, x::AbstractArray, α::Number)
    if promote_scale(y, x, α) <: scalartype(y)
        return scale!(y, x, α)
    else
        return scale!!.(y, x, α)
    end
end

# add, add! & add!!
#-------------------
# for dense arrays of numbers, allocate the output with the promoted scalar type and fill it
# with an in-place broadcast, which avoids the element type inference of `map`
function add(y::DenseArray{<:Number}, x::AbstractArray{<:Number}, α::Number, β::Number)
    ax = axes(x)
    ay = axes(y)
    ax == ay || throw(DimensionMismatch("Output axes $ay differ from input axes $ax"))
    z = similar(y, promote_add(y, x, α, β))
    z .= add.(y, x, α, β)
    return z
end
# because broadcasting treats zero-dimensional arrays special, use map
function add(y::AbstractArray, x::AbstractArray, α::Number, β::Number)
    _add(y, x) = add(y, x, α, β)
    return map(_add, y, x)
end

# Special case: simple numerical arrays with BLAS-compatible floating point type
function add!(
        y::BLAS1Vector{T}, x::BLAS1Vector{T}, α::Number, β::Number
    ) where {T <: BlasFloat}
    if β === One()
        LinearAlgebra.axpy!(convert(T, α), x, y)
    elseif β === Zero() || β === false
        scale!(y, x, convert(T, α))
    else
        LinearAlgebra.axpby!(convert(T, α), x, convert(T, β), y)
    end
    return y
end
# General case:
function add!(y::AbstractArray, x::AbstractArray, α::Number, β::Number)
    ax = axes(x)
    ay = axes(y)
    ax == ay || throw(DimensionMismatch("Output axes $ay differ from input axes $ax"))
    y .= add!!.(y, x, α, β) # might error
    return y
end

function add!!(y::AbstractArray, x::AbstractArray, α::Number, β::Number)
    if promote_add(y, x, α, β) <: scalartype(y)
        return add!(y, x, α, β)
    else
        ax = axes(x)
        ay = axes(y)
        ax == ay || throw(DimensionMismatch("Output axes $ay differ from input axes $ax"))
        return add!!.(y, x, α, β)
    end
end

# inner
#-------
function inner(x::BLAS1Vector{T}, y::BLAS1Vector{T}) where {T <: BlasFloat}
    return LinearAlgebra.dot(x, y)
end
function inner(x::AbstractArray, y::AbstractArray)
    ax = axes(x)
    ay = axes(y)
    ax == ay || throw(DimensionMismatch("Non-matching axes $ax and $ay"))
    T = promote_inner(x, y)
    # this version is friendlier to GPU arrays with mixed element types
    # declaring the type keeps the result inferable when this method recurses into itself
    # for nested arrays, where inference gives up on the recursive call
    s::T = mapreduce(inner, +, x, y; init = zero(T))
    return s
end

# project!
#---------
const BLOCKSIZE = 4096

function _basis_matrix(b, r, V::AbstractVector)
    Q = similar(V, length(V), length(r))
    for (j, i) in enumerate(r)
        copyto!(view(Q, :, j), vec(b[i]))
    end
    return Q
end

function project!(y::StridedVector{T}, b, x::BLAS1Vector{T}, α::Number = true, β::Number = false, r = Base.OneTo(length(b))) where {T <: BlasFloat}
    length(y) == length(r) || throw(DimensionMismatch())
    isempty(r) && return y
    xv = vec(x)
    Q = _basis_matrix(b, r, xv)
    y = mul!(y, Q', xv, α, β)
    return y
end

function unproject!!(y::BLAS1Vector{T}, b, x::StridedVector{T}, α::Number = true, β::Number = false, r = Base.OneTo(length(b))) where {T <: BlasFloat}
    length(x) == length(r) || throw(DimensionMismatch())
    yv = vec(y)
    if isempty(r)
        return β == 1 ? y : β == 0 ? zerovector!(y) : scale!(y, β)
    end
    Q = _basis_matrix(b, r, yv)
    mul!(yv, Q, x, α, β)
    return y
end

# rank1update!
#-------------
function rank1update!(
        b::OrthonormalBasis{<:BLAS1Vector{T}}, y::BLAS2Vector{T}, x::StridedVector{T},
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    ) where {T <: BlasFloat}
    length(x) == length(r) || throw(DimensionMismatch())
    isempty(r) && return b
    yv = vec(y)
    m = length(yv)
    for ri in r
        length(b[ri]) == m || throw(DimensionMismatch())
    end
    Q = β == 0 ? fill!(similar(yv, m, length(r)), zero(T)) : _basis_matrix(b, r, yv)
    mul!(Q, yv, x', α, ifelse(β == 0, false, β))
    for (j, ri) in enumerate(r)
        copyto!(vec(b[ri]), view(Q, :, j))
    end
    return b
end

# U should also be expected to have proper BLAS format
function basistransform!(b::OrthonormalBasis{<:BLAS1Vector{T}}, U::DenseMatrix) where {T <: BlasFloat}
    m, n = size(U)
    m == length(b) || throw(DimensionMismatch())
    V = vec(b[1])
    Q = _basis_matrix(b, 1:m, V)
    QU = Q * U
    for j in 1:n
        copyto!(vec(b[j]), view(QU, :, j))
    end
    return b
end
