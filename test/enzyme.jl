using VectorInterface
using VectorInterface: MinimalMVec, MinimalSVec, MinimalVec
using Enzyme, EnzymeTestUtils
using Test, TestExtras
using Random
using LinearAlgebra: Diagonal

Base.collect(x::MinimalVec) = x.vec

rng = Random.default_rng()

precision(::Type{T}) where {T <: Union{Float32, ComplexF32}} = sqrt(eps(Float32))
precision(::Type{T}) where {T <: Union{Float64, ComplexF64}} = 2 * sqrt(eps(Float64))

eltypes = (Float64, ComplexF64)

@testset "scale ($T)" for T in eltypes
    n = 12
    atol = rtol = n * precision(T)

    # Vector
    x = randn(T, n)
    y = randn(T, n)
    α = randn(T)
    for Tα in (Const, Active)
        test_reverse(scale, Duplicated, (x, Duplicated), (α, Tα); atol, rtol)
        test_reverse(scale!!, Duplicated, (x, Duplicated), (α, Tα); atol, rtol)
        test_reverse(scale!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα); atol, rtol)
    end
    for Tα in (Const, Duplicated)
        test_forward(scale, Duplicated, (x, Duplicated), (α, Tα); atol, rtol)
        test_forward(scale!!, Duplicated, (x, Duplicated), (α, Tα); atol, rtol)
        test_forward(scale!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα); atol, rtol)
    end

    # MinimalMVec
    mx = MinimalMVec(x)
    my = MinimalMVec(y)
    for Tα in (Const, Active)
        test_reverse(scale, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_reverse(scale!!, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_reverse(scale!!, Duplicated, (my, Duplicated), (mx, Duplicated), (α, Tα); atol, rtol)
    end
    for Tα in (Const, Duplicated)
        test_forward(scale, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_forward(scale!!, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_forward(scale!!, Duplicated, (my, Duplicated), (mx, Duplicated), (α, Tα); atol, rtol)
    end

    # MinimalSVec
    mx = MinimalSVec(x)
    my = MinimalSVec(y)
    for Tα in (Const, Active)
        test_reverse(scale, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_reverse(scale!!, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_reverse(scale!!, Duplicated, (my, Duplicated), (mx, Duplicated), (α, Tα); atol, rtol)
    end
    for Tα in (Const, Duplicated)
        test_forward(scale, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_forward(scale!!, Duplicated, (mx, Duplicated), (α, Tα); atol, rtol)
        test_forward(scale!!, Duplicated, (my, Duplicated), (mx, Duplicated), (α, Tα); atol, rtol)
    end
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
    for Tα in (Const, Active), Tβ in (Const, Active)
        test_reverse(add, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
        test_reverse(add!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end
    for Tα in (Const, Duplicated), Tβ in (Const, Duplicated)
        test_forward(add, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
        test_forward(add!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end

    # MinimalMVec
    mx = MinimalMVec(x)
    my = MinimalMVec(y)
    for Tα in (Const, Active), Tβ in (Const, Active)
        test_reverse(add, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
        test_reverse(add!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end
    for Tα in (Const, Duplicated), Tβ in (Const, Duplicated)
        test_forward(add, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
        test_forward(add!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end

    # MinimalSVec
    mx = MinimalSVec(x)
    my = MinimalSVec(y)
    for Tα in (Const, Active), Tβ in (Const, Active)
        test_reverse(add, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
        test_reverse(add!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end
    for Tα in (Const, Duplicated), Tβ in (Const, Duplicated)
        test_forward(add, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
        test_forward(add!!, Duplicated, (y, Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end
end

@testset "inner ($Tx, $Ty)" for Tx in eltypes, Ty in eltypes
    n = 12
    atol = rtol = n * max(precision(Tx), precision(Ty))

    # Vector
    x = randn(Tx, n)
    y = randn(Ty, n)
    for RT in (Const, Active)
        test_reverse(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end
    for RT in (Const, Duplicated)
        test_forward(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end

    # MinimalMVec
    mx = MinimalMVec(x)
    my = MinimalMVec(y)
    for RT in (Const, Active)
        test_reverse(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end
    for RT in (Const, Duplicated)
        test_forward(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end

    # MinimalSVec
    mx = MinimalSVec(x)
    my = MinimalSVec(y)
    for RT in (Const, Active)
        test_reverse(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end
    for RT in (Const, Duplicated)
        test_forward(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end

    # Diagonal with a dense matrix
    m = 4
    X = randn(Tx, m, m)
    D = Diagonal(randn(Ty, m))
    test_reverse(inner, Active, (X, Duplicated), (D, Duplicated); atol, rtol)
    test_reverse(inner, Active, (D, Duplicated), (X, Duplicated); atol, rtol)
end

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

    for RT in (Const, Active)
        test_reverse(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end
    for RT in (Const, Duplicated)
        test_forward(inner, RT, (x, Duplicated), (y, Duplicated); atol, rtol)
    end
    add_inner(y, x, α, β) = inner(w, add!!(y, x, α, β))
    scale_inner(y, x, α) = inner(w, scale!!(y, x, α))
    for Tα in (Const, Active), Tβ in (Const, Active)
        test_reverse(add_inner, Active, (deepcopy(y), Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end
    for Tα in (Const, Duplicated), Tβ in (Const, Duplicated)
        test_forward(add!!, Duplicated, (deepcopy(y), Duplicated), (x, Duplicated), (α, Tα), (β, Tβ); atol, rtol)
    end
    for Tα in (Const, Active)
        test_reverse(scale_inner, Active, (deepcopy(y), Duplicated), (x, Duplicated), (α, Tα); atol, rtol)
    end
    for Tα in (Const, Duplicated)
        test_forward(scale!!, Duplicated, (deepcopy(y), Duplicated), (x, Duplicated), (α, Tα); atol, rtol)
    end
end

@testset "inactive arguments under runtime activity ($T)" for T in eltypes
    n = 5
    xs = [randn(T, n) for _ in 1:3]
    ws = [randn(T, n) for _ in 1:3]
    ws0 = deepcopy(ws)
    mode = set_runtime_activity(Reverse)

    f(x, w) = real(sum(map(inner, w, x)))
    dxs = Enzyme.make_zero(xs)
    autodiff(mode, f, Active, Duplicated(xs, dxs), Const(ws))
    @test ws == ws0
    @test all(dxs .≈ ws0)

    g(x, w) = real(sum(map((wi, xi) -> inner(xi, add!(copy(xi), wi, 2, 1)), w, x)))
    dxs = Enzyme.make_zero(xs)
    autodiff(mode, g, Active, Duplicated(xs, dxs), Const(ws))
    @test ws == ws0
    @test all(dxs .≈ 2 .* xs .+ 2 .* ws0)
end

struct Wrapped{V}
    data::V
    dim::Int
end
struct Indexed
    x::Float64
    idx::Vector{Int}
end

@testset "is_inactive recognizes shadows that share the primal's storage" begin
    ext = Base.get_extension(VectorInterface, :VectorInterfaceEnzymeExt)
    v = randn(4)
    w = Wrapped(v, 4)
    @test ext.shares_storage(w, w)
    @test ext.shares_storage(Wrapped(v, 0), w)
    @test !ext.shares_storage(Wrapped(zero(v), 0), w)
    @test ext.shares_storage((Wrapped(v, 0), 0.0), (w, 1.0))
    @test !ext.shares_storage((Wrapped(zero(v), 0), 0.0), (w, 1.0))
    idx = [1, 2]
    @test !ext.shares_storage(Indexed(0.0, idx), Indexed(1.0, idx))

    config(runtime_activity) = Enzyme.EnzymeRules.RevConfig{true, true, 1, (false, false), runtime_activity, false}()
    @test ext.is_inactive(config(true), Const(w))
    @test ext.is_inactive(config(true), Duplicated(w, Wrapped(v, 0)))
    @test !ext.is_inactive(config(true), Duplicated(w, Wrapped(zero(v), 0)))
    @test !ext.is_inactive(config(false), Duplicated(w, Wrapped(v, 0)))
end
