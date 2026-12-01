# Vector interface implementation for subtypes of `AbstractArray`
##################################################################
const BLASVector{T <: BlasFloat} = Union{DenseArray{T}, StridedVector{T}}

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
# because broadcasting treats zero-dimensional arrays special, use map
function add(y::AbstractArray, x::AbstractArray, α::Number, β::Number)
    _add(y, x) = add(y, x, α, β)
    return map(_add, y, x)
end

# Special case: simple numerical arrays with BLAS-compatible floating point type
function add!(
        y::BLASVector{T}, x::BLASVector{T}, α::Number, β::Number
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
function inner(x::BLASVector{T}, y::BLASVector{T}) where {T <: BlasFloat}
    return LinearAlgebra.dot(x, y)
end
function inner(x::AbstractArray, y::AbstractArray)
    ax = axes(x)
    ay = axes(y)
    ax == ay || throw(DimensionMismatch("Non-matching axes $ax and $ay"))
    T = promote_inner(x, y)
    return mapreduce(inner, +, x, y; init = zero(T))
    # this version is friendlier to GPU arrays with mixed element types
end

# project!!
#----------
const BLOCKSIZE = 4096

function _basis_matrix(b, r, V::AbstractVector)
    Q = similar(V, length(V), length(r))
    for (j, i) in enumerate(r)
        copyto!(view(Q, :, j), vec(b[i]))
    end
    return Q
end

function project!!(y::BLASVector{T}, b, x::BLASVector{T}, α::Number = true, β::Number = false, r = Base.OneTo(length(b))) where {T <: BlasFloat}
    length(y) == length(r) || throw(DimensionMismatch())
    isempty(r) && return y
    xv = vec(x)
    Q = _basis_matrix(b, r, xv)
    d = Array(Q' * xv)
    if β == 0
        y .= α .* d
    else
        y .= β .* y .+ α .* d
    end
    return y
end

function unproject!!(y::BLASVector{T}, b, x::BLASVector{T}, α::Number = true, β::Number = false, r = Base.OneTo(length(b))) where {T <: BlasFloat}
    length(x) == length(r) || throw(DimensionMismatch())
    yv = vec(y)
    if isempty(r)
        return β == 1 ? y : β == 0 ? zerovector!(y) : scale!(y, β)
    end
    Q = _basis_matrix(b, r, yv)
    xd = copyto!(similar(yv, length(r)), collect(x))
    mul!(yv, Q, xd, α, β)
    return y
end
function unproject!!(y::AbstractArray, b, x::AbstractArray, α::Number = true, β::Number = false, r = Base.OneTo(length(b)))
    length(x) == length(r) || throw(DimensionMismatch())
    if get_num_threads() > 1
        return unproject_linear_multithreaded!(y, b, x, α, β, r)
    else
        return _unproject!!(y, b, x, α, β, r)
    end
end
function unproject_linear_multithreaded!(
        y::AbstractArray, b, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    # multi-threaded implementation, similar to BLAS level 2 matrix vector multiplication
    m = length(y)
    n = length(r)
    length(x) == n || throw(DimensionMismatch())
    for rj in r
        length(b[rj]) == m || throw(DimensionMismatch())
    end
    if n == 0
        return β == 1 ? y : β == 0 ? zerovector!(y) : scale!(y, β)
    end
    let m = m, n = n, y = y, x = x, b = b, blocksize = prevpow(2, div(BLOCKSIZE, n))
        @sync for II in splitrange(1:blocksize:m, get_num_threads())
            Threads.@spawn for I in $II
                unproject_linear_kernel!(y, b, x, I:min(I + blocksize - 1, m), α, β, r)
            end
        end
    end
    return y
end

function unproject_linear_kernel!(
        y::AbstractArray, b, x::AbstractVector,
        I, α::Number, β::Number, r
    )
    return @inbounds begin
        if β == 0
            @simd for i in I
                y[i] = zero(y[i])
            end
        elseif β != 1
            @simd for i in I
                y[i] *= β
            end
        end
        for (j, rj) in enumerate(r)
            xj = x[j] * α
            Vj = b[rj]
            @simd for i in I
                y[i] += Vj[i] * xj
            end
        end
    end
end

# rank1update!
#-------------
function rank1update!(
        b::OrthonormalBasis{<:AbstractArray}, y::AbstractArray, x::AbstractVector,
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    )
    length(x) == length(r) || throw(DimensionMismatch())
    if get_num_threads() > 1
        return rank1update_linear_multithreaded!(b, y, x, α, β, r)
    else
        return _rank1update!(b, y, x, α, β, r)
    end
end
function rank1update!(
        b::OrthonormalBasis{<:BLASVector{T}}, y::BLASVector{T}, x::BLASVector{T},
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
    xd = copyto!(similar(yv, length(r)), collect(x))
    mul!(Q, reshape(yv, m, 1), xd', α, ifelse(β == 0, false, β))
    for (j, ri) in enumerate(r)
        copyto!(vec(b[ri]), view(Q, :, j))
    end
    return b
end
@fastmath function rank1update_linear_multithreaded!(
        b::OrthonormalBasis{<:AbstractArray}, y::AbstractArray, x::AbstractVector,
        α::Number, β::Number, r
    )
    # multi-threaded implementation, similar to BLAS level 2 matrix vector multiplication
    m = length(y)
    n = length(r)
    length(x) == n || throw(DimensionMismatch())
    for rj in r
        length(b[rj]) == m || throw(DimensionMismatch())
    end
    if n == 0
        return b
    end
    let m = m, n = n, y = y, x = x, b = b, blocksize = prevpow(2, div(BLOCKSIZE, n))
        @sync for II in splitrange(1:blocksize:m, get_num_threads())
            Threads.@spawn for I in $II
                @inbounds begin
                    for (j, rj) in enumerate(r)
                        xj = α * conj(x[j])
                        Vj = b[rj]
                        if β == 0
                            @simd for i in I:min(I + blocksize - 1, m)
                                Vj[i] = zero(Vj[i])
                            end
                        elseif β != 1
                            @simd for i in I:min(I + blocksize - 1, m)
                                Vj[i] *= β
                            end
                        end
                        if I + blocksize - 1 <= m
                            @simd for i in Base.OneTo(blocksize)
                                Vj[I - 1 + i] += y[I - 1 + i] * xj
                            end
                        else
                            @simd for i in I:m
                                Vj[i] += y[i] * xj
                            end
                        end
                    end
                end
            end
        end
    end
    return b
end

function basistransform!(b::OrthonormalBasis{<:BLASVector{T}}, U::AbstractMatrix) where {T <: BlasFloat}
    m, n = size(U)
    m == length(b) || throw(DimensionMismatch())
    V = vec(b[1])
    Q = _basis_matrix(b, 1:m, V)
    Ud = copyto!(similar(V, m, n), collect(U))
    QU = Q * Ud
    for j in 1:n
        copyto!(vec(b[j]), view(QU, :, j))
    end
    return b
end
