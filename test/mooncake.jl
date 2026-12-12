using VectorInterface
using VectorInterface: MinimalMVec, MinimalSVec, MinimalVec
using Test, TestExtras
using Mooncake
import Mooncake: arrayify
using Random
using LinearAlgebra: Diagonal

Base.collect(x::MinimalVec) = x.vec

rng = Random.default_rng()

precision(::Type{T}) where {T <: Union{Float32, ComplexF32}} = sqrt(eps(Float32))
precision(::Type{T}) where {T <: Union{Float64, ComplexF64}} = sqrt(eps(Float64))

function Mooncake.arrayify(A_dA::Mooncake.CoDual{<:MinimalVec})
    return (Mooncake.primal(A_dA).vec, Mooncake.tangent(A_dA).data.vec)
end
function Mooncake.arrayify(A_dA::Mooncake.Dual{<:MinimalVec})
    return (Mooncake.primal(A_dA).vec, Mooncake.tangent(A_dA).fields.vec)
end

eltypes = (Float32, Float64, ComplexF64)

@testset "scale ($T)" for T in eltypes
    n = 12
    atol = rtol = n * precision(T)

    # Vector
    x = randn(T, n)
    y = randn(T, n)
    α = randn(T)
    Mooncake.TestUtils.test_rule(rng, scale, x, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, x, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, y, x, α; atol, rtol, is_primitive = false)

    # MinimalMVec
    mx = MinimalMVec(x)
    my = MinimalMVec(y)
    Mooncake.TestUtils.test_rule(rng, scale, mx, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, mx, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, my, mx, α; atol, rtol, is_primitive = false)

    # MinimalSVec
    mx = MinimalSVec(x)
    my = MinimalSVec(y)
    Mooncake.TestUtils.test_rule(rng, scale, mx, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, mx, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, my, mx, α; atol, rtol, is_primitive = false)
end

@testset "add ($Tx, $Ty)" for Ty in eltypes, Tx in eltypes
    n = 12
    atol = rtol = n * max(precision(Tx), precision(Ty))
    T = Base.promote_op(+, Tx, Ty)
    # Vector
    x = randn(Tx, n)
    y = randn(Ty, n)
    α = randn(T)
    β = randn(T)
    Mooncake.TestUtils.test_rule(rng, add, y, x, α, β; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, add!!, y, x, α, β; atol, rtol, is_primitive = false)

    # MinimalMVec
    mx = MinimalMVec(x)
    my = MinimalMVec(y)
    Mooncake.TestUtils.test_rule(rng, add, my, mx, α, β; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, add!!, my, mx, α, β; atol, rtol, is_primitive = false)

    # MinimalSVec
    mx = MinimalSVec(x)
    my = MinimalSVec(y)
    Mooncake.TestUtils.test_rule(rng, add, my, mx, α, β; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, add!!, my, mx, α, β; atol, rtol, is_primitive = false)
end

@testset "inner pullbacks ($Tx, $Ty)" for Tx in eltypes, Ty in eltypes
    n = 12
    atol = rtol = n * max(precision(Tx), precision(Ty))

    # Vector
    x = randn(Tx, n)
    y = randn(Ty, n)
    Mooncake.TestUtils.test_rule(rng, inner, x, y; atol, rtol, is_primitive = false)

    # MinimalMVec
    mx = MinimalMVec(x)
    my = MinimalMVec(y)
    Mooncake.TestUtils.test_rule(rng, inner, mx, my; atol, rtol, is_primitive = false)

    # MinimalSVec
    mx = MinimalSVec(x)
    my = MinimalSVec(y)
    Mooncake.TestUtils.test_rule(rng, inner, mx, my; atol, rtol, is_primitive = false)

    # Diagonal with a dense matrix
    m = 4
    X = randn(Tx, m, m)
    D = Diagonal(randn(Ty, m))
    Mooncake.TestUtils.test_rule(rng, inner, X, D; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, inner, D, X; atol, rtol, is_primitive = false)
end

# top-level rather than closures over `w`, which Mooncake cannot perturb in its tests
add_inner(w, y, x, α, β) = inner(w, add!!(y, x, α, β))
scale_inner(w, y, x, α) = inner(w, scale!!(y, x, α))

nested(T, n) = (
    "vector of vectors" => [randn(T, 3) for _ in 1:n],
    "vector of tuples" => [(randn(T), randn(T)) for _ in 1:n],
    "tuple of vectors" => (randn(T, 3), randn(T, 2)),
    "vector of named tuples" => [(a = randn(T), b = randn(T)) for _ in 1:n],
    "vector of named tuples of vectors" => [(a = randn(T, 3), b = randn(T, 2)) for _ in 1:n],
    "named tuple of vectors" => (a = randn(T, 3), b = randn(T, 2)),
)
@testset "nested $name ($Tx, $Ty)" for Tx in eltypes, Ty in eltypes,
        ((name, x), (_, y), (_, w)) in zip(nested(Tx, 4), nested(Ty, 4), nested(promote_type(Tx, Ty), 4))
    atol = rtol = 12 * max(precision(Tx), precision(Ty))
    T = Base.promote_op(+, Tx, Ty)
    α = randn(T)
    β = randn(T)

    Mooncake.TestUtils.test_rule(rng, inner, x, y; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, add_inner, w, deepcopy(y), x, α, β; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, add!!, deepcopy(y), x, α, β; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale_inner, w, deepcopy(y), x, α; atol, rtol, is_primitive = false)
    Mooncake.TestUtils.test_rule(rng, scale!!, deepcopy(y), x, α; atol, rtol, is_primitive = false)
end
