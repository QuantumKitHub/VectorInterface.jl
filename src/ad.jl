"""
    project_add!(C, A, α)

Accumulate `A * α` into the tangent `C`, keeping *only* the part that `C` can represent.
If `scalartype(C) <: Real`, then only the real part is kept.
If `C` is `Diagonal`, only the diagonal component is kept.
Nested types such as arrays of arrays, arrays of tuples and tuples of arrays are handled
recursively, like `add!`. Immutable entries are updated with [`project_add!!`](@ref).
"""
project_add!(C, A, α) = _project_add!(C, A, α)
function _project_add!(C, A, α)
    TC = Base.promote_op(+, scalartype(A), scalartype(α))
    return if !(TC <: Real) && scalartype(C) <: Real
        add!(C, real(add!(zerovector(C, TC), A, α)))
    else
        add!(C, A, α)
    end
end
function project_add!(C::AbstractArray, A::AbstractArray, α)
    # arrays of numbers: `add!` and `real` apply directly
    eltype(C) <: Number && return _project_add!(C, A, α)
    axes(C) == axes(A) ||
        throw(DimensionMismatch("Output axes $(axes(C)) differ from input axes $(axes(A))"))
    for I in eachindex(C, A)
        C[I] = project_add!!(C[I], A[I], α)
    end
    return C
end
function project_add!(C::LinearAlgebra.Diagonal, A::AbstractArray, α)
    project_add!(C.diag, LinearAlgebra.diag(A), α)
    return C
end
function project_add!(C::Tuple, A::Tuple, α)
    length(C) == length(A) ||
        throw(DimensionMismatch("non-matching tuple lengths $(length(C)) and $(length(A))"))
    foreach((Cᵢ, Aᵢ) -> project_add!(Cᵢ, Aᵢ, α), C, A)
    return C
end
function project_add!(C::NamedTuple{names}, A::NamedTuple{names}, α) where {names}
    project_add!(values(C), values(A), α)
    return C
end

"""
    project_add!!(C, A, α)

Accumulate `A * α` into the tangent `C` like [`project_add!`](@ref), in place if possible,
and return the result. Unlike `project_add!`, this also supports immutable `C` such as
numbers and tuples of numbers.
"""
project_add!!(C, A, α) = project_add!(C, A, α)
function project_add!!(C::Number, A::Number, α::Number)
    ΔC = scale(A, α)
    return C + (C isa Real ? real(ΔC) : ΔC)
end
function project_add!!(C::Tuple, A::Tuple, α)
    length(C) == length(A) ||
        throw(DimensionMismatch("non-matching tuple lengths $(length(C)) and $(length(A))"))
    return map((Cᵢ, Aᵢ) -> project_add!!(Cᵢ, Aᵢ, α), C, A)
end
function project_add!!(C::NamedTuple{names}, A::NamedTuple{names}, α) where {names}
    return NamedTuple{names}(project_add!!(values(C), values(A), α))
end
