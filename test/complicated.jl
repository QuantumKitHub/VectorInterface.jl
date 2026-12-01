using VectorInterface
using Test
using TestExtras

using VectorInterface: One

deepcollect(x) = vcat(map(deepcollect, x)...)
deepcollect(x::Number) = x

x = (
    NamedTuple{(:x, :y)}.(collect(zip(randn(2, 2), rand(2, 2)))),
    (randn(), randn(3), randn(2, 2)'), randn(), (view(randn(4, 4), 1:2, [1, 3, 4]),),
)
y = (
    NamedTuple{(:x, :y)}.(collect(zip(randn(2, 2), rand(2, 2)))),
    (randn(), randn(3), randn(2, 2)'), randn(), (view(randn(4, 4), 1:2, [1, 3, 4]),),
)
nan_y = (
    NamedTuple{(:x, :y)}.(collect(zip(randn(2, 2), rand(2, 2)))),
    (NaN, randn(3), randn(2, 2)'), randn(), (view(randn(4, 4), 1:2, [1, 3, 4]),),
)

@testset "scalartype" begin
    s = @constinferred scalartype(x)
    @test s == Float64
    @test_throws ArgumentError scalartype(())
    @test_throws ArgumentError scalartype((randn(Float64, 2), randn(ComplexF64, 3)))
end

@testset "zerovector" begin
    z = @constinferred zerovector(x)
    @test all(iszero, deepcollect(z))
    @test all(deepcollect(z) .=== zero(scalartype(x)))
    z1 = @constinferred zerovector!!(deepcopy(x))
    @test all(deepcollect(z1) .=== zero(scalartype(x)))

    z2 = @constinferred zerovector(x, ComplexF64)
    @test all(deepcollect(z2) .=== zero(ComplexF64))
    z3 = @constinferred zerovector!!(deepcopy(x), ComplexF64)
    @test all(deepcollect(z3) .=== zero(ComplexF64))

    xy = [deepcopy(x), deepcopy(y)]
    z4 = @constinferred zerovector!(xy)
    @test all(deepcollect(z4) .=== zero(scalartype(xy)))
    @test_throws MethodError zerovector!(xy, ComplexF64)
end

@testset "scale" begin
    α = randn()
    z = @constinferred scale(x, α)
    @test all(deepcollect(z) .== α .* deepcollect(x))
    z = @constinferred scale(x, One())
    @test all(deepcollect(z) .== deepcollect(x))
    z2 = @constinferred scale!!(deepcopy(x), α)
    @test deepcollect(z2) ≈ (α .* deepcollect(x))
    z2 = @constinferred scale!!(deepcopy(x), One())
    @test all(deepcollect(z2) .== deepcollect(x))
    xcopy = deepcopy(x)
    z2 = @constinferred scale!!(deepcopy(y), xcopy, α)
    @test deepcollect(z2) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    xy = [deepcopy(x), deepcopy(y)]
    z3 = @constinferred scale!(deepcopy(xy), α)
    @test deepcollect(z3) ≈ (α .* deepcollect(xy))
    xycopy = deepcopy(xy)
    z3 = @constinferred scale!(zerovector(xy), xycopy, α)
    @test deepcollect(z3) ≈ (α .* deepcollect(xy))
    @test all(deepcollect(xycopy) .== deepcollect(xy))

    α = randn(ComplexF64)
    z4 = @constinferred scale(x, α)
    @test deepcollect(z4) ≈ (α .* deepcollect(x))
    xcopy = deepcopy(x)
    z5 = @constinferred scale!!(xcopy, α)
    @test deepcollect(z5) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    α = randn(ComplexF64)
    xcopy = deepcopy(x)
    z6 = @constinferred scale!!(zerovector(x), xcopy, α)
    @test deepcollect(z6) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    xz = @constinferred zerovector(x, ComplexF64)
    z6 = @constinferred scale!!(xz, xcopy, α)
    @test deepcollect(z6) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))
end

@testset "add" begin
    α, β = randn(2)
    z = @constinferred add(y, x)
    @test all(deepcollect(z) .== deepcollect(x) .+ deepcollect(y))
    z = @constinferred add(y, x, α)
    # for some reason, on some Julia versions on some platforms, but only in test mode
    # there is a small floating point discrepancy, which makes the following test fail:
    # @test all(deepcollect(z) ≈ muladd.(deepcollect(x), α, deepcollect(y)))
    @test deepcollect(z) ≈ muladd.(deepcollect(x), α, deepcollect(y))

    z = @constinferred add(y, x, α, β)
    # for some reason, on some Julia versions on some platforms, but only in test mode
    # there is a small floating point discrepancy, which makes the following test fail:
    # @test all(deepcollect(z) .== muladd.(deepcollect(x), α, deepcollect(y) .* β))
    @test deepcollect(z) ≈ muladd.(deepcollect(x), α, deepcollect(y) .* β)

    z = @constinferred add(y, x, One(), β)
    @test deepcollect(z) ≈ muladd.(deepcollect(y), β, deepcollect(x))
    z = @constinferred add(y, x, α, One())
    @test deepcollect(z) ≈ muladd.(deepcollect(x), α, deepcollect(y))
    z = @constinferred add(y, x, One(), One())
    @test all(deepcollect(z) .== deepcollect(x) .+ deepcollect(y))
    z = @constinferred add(y, x, One())
    @test all(deepcollect(z) .== deepcollect(x) .+ deepcollect(y))

    α, β = randn(2)
    z2 = @constinferred add!!(deepcopy(y), deepcopy(x))
    @test deepcollect(z2) ≈ (deepcollect(x) .+ deepcollect(y))
    z2 = @constinferred add!!(deepcopy(y), deepcopy(x), α)
    @test deepcollect(z2) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    z2 = @constinferred add!!(deepcopy(y), deepcopy(x), α, β)
    @test deepcollect(z2) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))

    z2 = @constinferred add!!(deepcopy(y), deepcopy(x), One(), β)
    @test deepcollect(z2) ≈ muladd.(deepcollect(y), β, deepcollect(x))
    z2 = @constinferred add!!(deepcopy(y), deepcopy(x), α, One())
    @test deepcollect(z2) ≈ muladd.(deepcollect(x), α, deepcollect(y))
    z2 = @constinferred add!!(deepcopy(y), deepcopy(x), One(), One())
    @test all(deepcollect(z2) .== deepcollect(x) .+ deepcollect(y))
    z2 = @constinferred add!!(deepcopy(y), deepcopy(x), One())
    @test all(deepcollect(z2) .== deepcollect(x) .+ deepcollect(y))

    α, β = randn(2)
    xy = [deepcopy(x), deepcopy(y)]
    yx = [deepcopy(y), deepcopy(x)]
    z3 = @constinferred add!(deepcopy(xy), deepcopy(yx))
    @test deepcollect(z3) ≈ (deepcollect(xy) .+ deepcollect(yx))
    z3 = @constinferred add!(deepcopy(xy), deepcopy(yx), α)
    @test deepcollect(z3) ≈ (muladd.(deepcollect(yx), α, deepcollect(xy)))
    z3 = @constinferred add!(deepcopy(xy), deepcopy(yx), α, β)
    @test deepcollect(z3) ≈ (muladd.(deepcollect(yx), α, deepcollect(xy) .* β))

    α, β = randn(ComplexF64, 2)
    z4 = @constinferred add(y, x, α)
    @test deepcollect(z4) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    z4 = @constinferred add(y, x, α, β)
    @test deepcollect(z4) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))

    α, β = randn(ComplexF64, 2)
    z5 = @constinferred add!!(deepcopy(y), deepcopy(x), α)
    @test deepcollect(z5) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    z5 = @constinferred add!!(deepcopy(y), deepcopy(x), α, β)
    @test deepcollect(z5) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))

    # test strong zero
    α = randn(ComplexF64)
    z6 = @constinferred add(y, x, α, Zero())
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* Zero()))
    z6 = @constinferred add(y, x, α, false)
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* false))

    α = randn(scalartype(x))
    z6 = deepcopy(nan_y)
    z6 = @constinferred add(z6, x, α, Zero())
    @test !any(isnan, deepcollect(z6))
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(nan_y) .* Zero()))
    z6 = deepcopy(nan_y)
    z6 = @constinferred add(z6, x, α, false)
    @test !any(isnan, deepcollect(z6))
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(nan_y) .* false))
    z6 = deepcopy(nan_y)
    z6 = @constinferred add(z6, x, α, 0.0)
    @test !any(isnan, deepcollect(z6)) # underlying scale! call forces strong zero
end

@testset "inner" begin
    s = @constinferred inner(x, y)
    @test s ≈ inner(deepcollect(x), deepcollect(y))

    α, β = randn(ComplexF64, 2)
    s2 = @constinferred inner(scale(x, α), scale(y, β))
    @test s2 ≈ inner(α * deepcollect(x), β * deepcollect(y))
end

@testset "project!! and unproject!!" begin
    randx() = (
        NamedTuple{(:x, :y)}.(collect(zip(randn(2, 2), rand(2, 2)))),
        (randn(), randn(3), randn(2, 2)'), randn(), (view(randn(4, 4), 1:2, [1, 3, 4]),),
    )
    n = 3
    b = OrthonormalBasis([randx() for _ in 1:n])
    ref = [inner(deepcollect(b[i]), deepcollect(x)) for i in 1:n]

    c = project!!(zeros(n), b, x)
    @test c ≈ ref
    α, β = randn(2)
    c0 = randn(n)
    c = project!!(copy(c0), b, x, α, β)
    @test c ≈ β .* c0 .+ α .* ref
    r = 2:3
    c = project!!(zeros(length(r)), b, x, true, false, r)
    @test c ≈ ref[r]
    α, β = randn(ComplexF64, 2)
    c0 = randn(ComplexF64, n)
    c = project!!(copy(c0), b, x, α, β)
    @test c ≈ β .* c0 .+ α .* ref
    @test_throws DimensionMismatch project!!(zeros(n - 1), b, x)

    coeffs = randn(n)
    yref = sum(coeffs[i] .* deepcollect(b[i]) for i in 1:n)
    z = unproject!!(zerovector(x), b, coeffs)
    @test deepcollect(z) ≈ yref
    α, β = randn(2)
    z = unproject!!(deepcopy(y), b, coeffs, α, β)
    @test deepcollect(z) ≈ β .* deepcollect(y) .+ α .* yref
    z = unproject!!(deepcopy(nan_y), b, coeffs, α, false)
    @test !any(isnan, deepcollect(z))
    @test deepcollect(z) ≈ α .* yref
    z = unproject!!(zerovector(x), b, coeffs[r], true, false, r)
    @test deepcollect(z) ≈ sum(coeffs[i] .* deepcollect(b[i]) for i in r)
    @test_throws DimensionMismatch unproject!!(zerovector(x), b, coeffs[1:(n - 1)])

    coeffs = randn(ComplexF64, n)
    z = unproject!!(zerovector(x), b, coeffs)
    @test scalartype(z) == ComplexF64
    @test deepcollect(z) ≈ sum(coeffs[i] .* deepcollect(b[i]) for i in 1:n)
    @test deepcollect(b * coeffs) ≈ deepcollect(z)
end

@testset "rank1update!" begin
    randx() = (
        NamedTuple{(:x, :y)}.(collect(zip(randn(2, 2), rand(2, 2)))),
        (randn(), randn(3), randn(2, 2)'), randn(), (view(randn(4, 4), 1:2, [1, 3, 4]),),
    )
    n = 3
    b0 = [randx() for _ in 1:n]
    c = randn(n)

    b = OrthonormalBasis(deepcopy(b0))
    @test rank1update!(b, x, c) === b
    for i in 1:n
        @test deepcollect(b[i]) ≈ deepcollect(b0[i]) .+ deepcollect(x) .* c[i]
    end

    α, β = randn(2)
    b = OrthonormalBasis(deepcopy(b0))
    rank1update!(b, x, c, α, β)
    for i in 1:n
        @test deepcollect(b[i]) ≈ β .* deepcollect(b0[i]) .+ α .* deepcollect(x) .* c[i]
    end

    b = OrthonormalBasis([deepcopy(nan_y) for _ in 1:n])
    rank1update!(b, x, c, α, false)
    for i in 1:n
        @test !any(isnan, deepcollect(b[i]))
        @test deepcollect(b[i]) ≈ α .* deepcollect(x) .* c[i]
    end

    r = 2:3
    b = OrthonormalBasis(deepcopy(b0))
    rank1update!(b, x, c[r], α, β, r)
    for i in 1:n
        if i in r
            @test deepcollect(b[i]) ≈ β .* deepcollect(b0[i]) .+ α .* deepcollect(x) .* c[i]
        else
            @test deepcollect(b[i]) == deepcollect(b0[i])
        end
    end

    @test_throws DimensionMismatch rank1update!(OrthonormalBasis(deepcopy(b0)), x, randn(n + 1))
end

@testset "rank1update! with non-strided arrays" begin
    n = 3
    for T in (Float64, ComplexF64)
        for makearr in (() -> randn(T, 3, 3)', () -> view(randn(T, 4, 4), 1:3, [1, 3, 4]))
            b0 = [makearr() for _ in 1:n]
            v = makearr()
            c = randn(T, n)
            @test !(v isa VectorInterface.BLASVector)

            b = OrthonormalBasis(deepcopy(b0))
            @test rank1update!(b, v, c) === b
            for i in 1:n
                @test collect(b[i]) ≈ collect(b0[i]) .+ collect(v) .* conj(c[i])
            end

            α, β = randn(T, 2)
            b = OrthonormalBasis(deepcopy(b0))
            rank1update!(b, v, c, α, β)
            for i in 1:n
                @test collect(b[i]) ≈ β .* collect(b0[i]) .+ α .* collect(v) .* conj(c[i])
            end

            bnan = [makearr() for _ in 1:n]
            foreach(bi -> fill!(bi, T(NaN)), bnan)
            b = OrthonormalBasis(bnan)
            rank1update!(b, v, c, α, false)
            for i in 1:n
                @test !any(isnan, b[i])
                @test collect(b[i]) ≈ α .* collect(v) .* conj(c[i])
            end

            r = 2:3
            b = OrthonormalBasis(deepcopy(b0))
            rank1update!(b, v, c[r], α, β, r)
            for i in 1:n
                if i in r
                    @test collect(b[i]) ≈ β .* collect(b0[i]) .+ α .* collect(v) .* conj(c[i])
                else
                    @test collect(b[i]) == collect(b0[i])
                end
            end

            @test_throws DimensionMismatch rank1update!(OrthonormalBasis(deepcopy(b0)), v, randn(T, n + 1))
        end
    end
end
