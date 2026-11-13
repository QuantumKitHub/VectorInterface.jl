using Test
using VectorInterface

@testset "Scalar basics" begin
    s = Scalar([2.0])
    @test s * 0.5 == Scalar{Float64, Vector{Float64}}(One())
    @test s * Scalar([0.5]) == Scalar{Float64, Vector{Float64}}(One())
    @test s * One() === One() * s === s
    @test s / One() === s
    @test One() / s == inv(s)
    @test s / 0.5 == Scalar{Float64, Vector{Float64}}([4.0])
    @test s / Scalar([0.5]) == Scalar{Float64, Vector{Float64}}([4.0])
    @test 0.5 / s == Scalar{Float64, Vector{Float64}}([0.25])
    @test s * Zero() == Zero() * s == Scalar{Float64, Vector{Float64}}(Zero())
    @test s + Zero() === Zero() + s === s
    @test s + 2s == Scalar{Float64, Vector{Float64}}(6.0)
    @test s + 4 == Scalar{Float64, Vector{Float64}}(6.0)
    @test 4 + s == Scalar{Float64, Vector{Float64}}(6.0)
    @test s - 2s == Scalar{Float64, Vector{Float64}}(-2.0)
    @test s - 4 == Scalar{Float64, Vector{Float64}}(-2.0)
    @test s - Zero() == s
    @test 4 - s == Scalar{Float64, Vector{Float64}}(2.0)
    @test -s == Scalar{Float64, Vector{Float64}}(-2.0)
    @test inv(s) == Scalar{Float64, Vector{Float64}}(0.5)
    @test isless(s, 10.0)
    @test isless(1.4, s)
    @test iszero(s * Zero())
    @test eps(typeof(s)) == eps(typeof(2.0))
    s2 = Scalar(fill(2.0, 1, 1))
    @test s2 isa Scalar{Float64, Vector{Float64}}
    @test s2 == s
    sc = Scalar([4.0 - 5.0 * im])
    @test real(sc) == Scalar{ComplexF64, Vector{ComplexF64}}(4.0)
    @test imag(sc) == Scalar([-5.0])
    @test conj(sc) == Scalar([4.0 + 5.0im])
    @static if VERSION > v"1.13.0-rc"
        @test eps(typeof(sc)) == eps(typeof(4.0 - 5.0 * im))
    end
end

@testset "Scalar Bool multiplication" begin
    s = Scalar([2.0])
    # `true` is a strong one: no new Scalar is created
    @test true * s === s
    @test s * true === s
    # `false` is a strong zero, as in Base (`false * NaN == 0`)
    @test false * s == s * false == Scalar([0.0])
    nan = Scalar([NaN])
    @test iszero(false * nan)
    @test iszero(nan * false)
    @test isnan(Float64(true * nan))
    @test false * Scalar([2.0im]) == Scalar([0.0im])
end

@testset "Scalar comparisons" begin
    a, b = Scalar([1.0]), Scalar([2.0])
    for (x, y) in ((a, b), (b, a), (a, a))
        vx, vy = Float64(x), Float64(y)
        @test (x < y) == (vx < vy)
        @test (x > y) == (vx > vy)
        @test (x == y) == (vx == vy)
        @test isless(x, y) == isless(vx, vy)
        for c in (0.5, 1.0, 1.5, 3.0)
            @test (x < c) == (vx < c)
            @test (c < x) == (c < vx)
            @test (x > c) == (vx > c)
            @test (c > x) == (c > vx)
            @test isless(x, c) == isless(vx, c)
            @test isless(c, x) == isless(c, vx)
        end
    end
    # chained comparison, as in the iterative-refinement loops of KrylovKit
    @test eps(Float64) < a < 0.75 * b
    @test !(eps(Float64) < b < 0.75 * b)

    @test iszero(Scalar([0.0]))
    @test !iszero(a)

    # NaN: `<`, `>` and `==` follow IEEE semantics, `isless` follows Base's total order
    nan = Scalar([NaN])
    @test !(nan < 1.0)
    @test !(1.0 < nan)
    @test !(nan > 1.0)
    @test !(1.0 > nan)
    @test !(nan < a)
    @test !(a < nan)
    @test !(nan == nan)
    @test isless(1.0, nan)
    @test !isless(nan, 1.0)
    @test isless(a, nan)
    @test !isless(nan, a)
end
