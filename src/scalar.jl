mutable struct Scalar{T, A} <: Number
    a::A
    Scalar{T, A}(a::A) where {T <: Number, A <: AbstractVector{T}} = new(a)
    Scalar{T, A}(s::T) where {T <: Number, A <: AbstractVector{T}} = Scalar{T, A}(fill!(A(undef, 1), s))
    Scalar{T, A}(s::T2) where {T <: Number, T2 <: Number, A <: AbstractVector{T}} = Scalar{T, A}(fill!(A(undef, 1), convert(T, s)))
    Scalar{T, A}(s::Scalar{T, A}) where {T <: Number, A <: AbstractVector{T}} = s
    Scalar{T, A}(::One) where {T <: Number, A <: AbstractVector{T}} = new(fill!(A(undef, 1), one(T)))
    Scalar{T, A}(::Zero) where {T <: Number, A <: AbstractVector{T}} = new(fill!(A(undef, 1), zero(T)))
end
Scalar{T}(a::A) where {T <: Number, A <: AbstractVector{T}} = Scalar{T, A}(a)
Scalar{T}(s::Scalar{T, A}) where {T <: Number, A <: AbstractVector{T}} = s
function Scalar(a::A) where {T <: Number, A <: AbstractArray{T}}
    length(a) == 1 || throw(ArgumentError(lazy"underlying array for Scalar must have length 1"))
    return Scalar{T}(vec(a))
end
Scalar(s::Scalar{T, A}) where {T <: Number, A <: AbstractVector{T}} = s

scalartype(::Scalar{T, A}) where {T, A} = T
scalartype(::Type{Scalar{T, A}}) where {T, A} = T

Base.setindex!(s::Scalar{T, A}, v::T) where {T <: Number, A} = fill!(s.a, v)

Base.promote(::Type{T}, s::Scalar{T}) where {T} = s

for op in (Symbol(*), Symbol(/), Symbol(-), Symbol(+))
    @eval Base.$op(s1::Scalar, s2::Scalar) = Scalar(broadcast($op, s1.a, s2.a))
    @eval Base.$op(s::Scalar, α::Number) = Scalar(broadcast($op, s.a, α))
    @eval Base.$op(α::Number, s::Scalar) = Scalar(broadcast($op, α, s.a))
end
Base.:*(s::Scalar, α::One) = s
Base.:*(α::One, s::Scalar) = s
Base.:*(s::Scalar, α::Zero) = Scalar(scale(s.a, α))
Base.:*(α::Zero, s::Scalar) = Scalar(scale(s.a, α))
# `true`/`false` act as strong one/zero, as in Base; avoid launching a kernel for `true * s`
Base.:*(s::Scalar, α::Bool) = α ? s : s * Zero()
Base.:*(α::Bool, s::Scalar) = α ? s : Zero() * s
Base.:/(s::Scalar, α::One) = s
Base.:/(s::Scalar, α::Zero) = throw(DivideError())
Base.:/(α::One, s::Scalar) = inv(s)
Base.:/(α::Zero, s::Scalar) = s * α
Base.:+(s::Scalar, α::Zero) = s
Base.:+(α::Zero, s::Scalar) = s
Base.:-(s::Scalar, α::Zero) = s
Base.:-(α::Zero, s::Scalar) = -s

Base.:-(s::Scalar) = Scalar(-1 .* s.a)

# Comparisons return a host `Bool`, so they must read back from the device. A `Scalar` holds
# exactly one element, so read that element (one transfer) instead of running an `all`
# reduction (memset + reduction kernel + transfer). Scalar-vs-Scalar comparisons fuse into a
# single broadcast so that they still cost only one transfer.
_hostvalue(s::Scalar) = first(collect(s.a))
_fusedcmp(op, x::Scalar, y::Scalar) = first(collect(broadcast(op, x.a, y.a)))

Base.iszero(s::Scalar) = iszero(_hostvalue(s))
Base.:(==)(s1::Scalar, s2::Scalar) = _fusedcmp(==, s1, s2)
Base.isless(x::Scalar, y::Number) = isless(_hostvalue(x), y)
Base.isless(x::Number, y::Scalar) = isless(x, _hostvalue(y))
Base.isless(x::Scalar, y::Scalar) = _fusedcmp(isless, x, y)
Base.:<(x::Scalar, y::Number) = _hostvalue(x) < y
Base.:<(x::Number, y::Scalar) = x < _hostvalue(y)
Base.:<(x::Scalar, y::Scalar) = _fusedcmp(<, x, y)
Base.:>(x::Scalar, y::Number) = _hostvalue(x) > y
Base.:>(x::Number, y::Scalar) = x > _hostvalue(y)
Base.:>(x::Scalar, y::Scalar) = _fusedcmp(>, x, y)
Base.copyto!(s::Scalar, v) = (s.a .= v; return s)

Base.broadcastable(s::Scalar) = s.a

Base.inv(s::Scalar) = Scalar(inv.(s.a))
Base.abs(s::Scalar) = Scalar(abs.(s.a))
Base.real(s::Scalar) = Scalar(Base.real.(s.a))
Base.imag(s::Scalar) = Scalar(Base.imag.(s.a))
Base.conj(s::Scalar) = Scalar(Base.conj.(s.a))
Base.sqrt(s::Scalar) = Scalar(Base.sqrt.(s.a))
Base.rtoldefault(::Type{<:Scalar{T}}) where {T} = Base.rtoldefault(T)
Base.isapprox(x::Scalar, y::Number; kwargs...) = all(_x -> isapprox(_x, y; kwargs...), x.a)
Base.isapprox(x::Scalar, y::Scalar; kwargs...) = all(splat((a, b) -> isapprox(a, b; kwargs...)), zip(x.a, y.a))

Base.hypot(x::Scalar, y::Scalar) = Scalar(hypot.(x.a, y.a))
Base.hypot(x::Scalar, y::Number) = Scalar(hypot.(x.a, y))
Base.hypot(x::Scalar, y::Scalar, xs::Scalar) = Scalar(hypot.(x.a, y.a, xs.a))
Base.hypot(x::Scalar, y::Scalar, xs::Number) = Scalar(hypot.(x.a, y.a, xs))
Base.hypot(x::Scalar, y::Number, xs::Number) = Scalar(hypot.(x.a, y, xs))
Base.hypot(x::Scalar, y::Number, xs::Scalar) = Scalar(hypot.(x.a, y, xs.a))

Base.eps(s::Scalar) = eps(typeof(s))
Base.eps(::Type{Scalar{T, A}}) where {T, A} = eps(T)
# for Julia 1.10, which doesn't have eps(::Type{<:Complex})
Base.eps(::Type{Scalar{T, A}}) where {T <: Complex, A} = sqrt(2 * one(real(T))) * eps(real(T))


# split this in two to avoid ambiguity
(::Type{T})(s::Scalar) where {T <: Real} = T(first(collect(s.a)))
(::Type{T})(s::Scalar) where {T <: Complex} = T(first(collect(s.a)))
