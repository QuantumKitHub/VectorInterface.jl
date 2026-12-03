using VectorInterface
using Test
using TestExtras
using LinearAlgebra: qr, I

deepcollect(x) = vcat(map(deepcollect, x)...)
deepcollect(x::Number) = x

x = randn(3, 3, 3)
y = randn(3, 3, 3)
nan_y = randn(3, 3, 3)
nan_y[end] = NaN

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
    z2 = @constinferred zerovector!(deepcopy(x))
    @test all(deepcollect(z2) .=== zero(scalartype(x)))

    z3 = @constinferred zerovector(x, ComplexF64)
    @test all(deepcollect(z3) .=== zero(ComplexF64))
    z4 = @constinferred zerovector!!(deepcopy(x), ComplexF64)
    @test all(deepcollect(z4) .=== zero(ComplexF64))
    @test_throws MethodError zerovector!(deepcopy(x), ComplexF64)
end

@testset "scale" begin
    α = randn()
    z = @constinferred scale(x, α)
    @test all(deepcollect(z) .== α .* deepcollect(x))

    z2 = @constinferred scale!!(deepcopy(x), α)
    @test deepcollect(z2) ≈ (α .* deepcollect(x))
    xcopy = deepcopy(x)
    z2 = @constinferred scale!!(deepcopy(y), xcopy, α)
    @test deepcollect(z2) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    z3 = @constinferred scale!(deepcopy(x), α)
    @test deepcollect(z3) ≈ (α .* deepcollect(x))
    xcopy = deepcopy(x)
    z3 = @constinferred scale!(zerovector(x), xcopy, α)
    @test deepcollect(z3) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    α = randn(ComplexF64)
    z4 = @constinferred scale(x, α)
    @test deepcollect(z4) ≈ (α .* deepcollect(x))
    xcopy = deepcopy(x)
    z5 = @constinferred scale!!(xcopy, α)
    @test deepcollect(z5) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    @test_throws InexactError scale!(xcopy, α)

    α = randn(ComplexF64)
    xcopy = deepcopy(x)
    z6 = @constinferred scale!!(zerovector(x), xcopy, α)
    @test deepcollect(z6) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    @test_throws InexactError scale!(zerovector(x), xcopy, α)

    xz = @constinferred zerovector(x, ComplexF64)
    z6 = @constinferred scale!!(xz, xcopy, α)
    @test deepcollect(z6) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    z7 = @constinferred scale!(xz, xcopy, α)
    @test deepcollect(z7) ≈ (α .* deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    ycomplex = zerovector(y, ComplexF64)
    α = randn(Float64)
    xcopy = deepcopy(x)
    z8 = @constinferred scale!!(ycomplex, xcopy, α)
    @test z8 === ycomplex
    @test all(deepcollect(z8) .== α .* deepcollect(xcopy))
end

@testset "add" begin
    α, β = randn(2)
    z = @constinferred add(y, x)
    @test all(deepcollect(z) .== deepcollect(x) .+ deepcollect(y))
    z = @constinferred add(y, x, α)
    # for some reason, on some Julia versions on some platforms, but only in test mode
    # there is a small floating point discrepancy, which makes the following test fail:
    # @test all(deepcollect(z) .== muladd.(deepcollect(x), α, deepcollect(y)))
    @test deepcollect(z) ≈ muladd.(deepcollect(x), α, deepcollect(y))
    z = @constinferred add(y, x, α, β)
    # for some reason, on some Julia versions on some platforms, but only in test mode
    # there is a small floating point discrepancy, which makes the following test fail:
    # @test all(deepcollect(z) .== muladd.(deepcollect(x), α, deepcollect(y) .* β))
    @test deepcollect(z) ≈ muladd.(deepcollect(x), α, deepcollect(y) .* β)

    α, β = randn(2)
    xcopy = deepcopy(x)
    z2 = @constinferred add!!(deepcopy(y), xcopy)
    @test deepcollect(z2) ≈ (deepcollect(x) .+ deepcollect(y))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    z2 = @constinferred add!!(deepcopy(y), xcopy, α)
    @test deepcollect(z2) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    z2 = @constinferred add!!(deepcopy(y), xcopy, α, β)
    @test deepcollect(z2) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    α, β = randn(2)
    z3 = @constinferred add!(deepcopy(y), xcopy)
    @test deepcollect(z3) ≈ (deepcollect(y) .+ deepcollect(x))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    z3 = @constinferred add!(deepcopy(y), xcopy, α)
    @test all(deepcollect(xcopy) .== deepcollect(x))
    @test deepcollect(z3) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    z3 = @constinferred add!(deepcopy(y), xcopy, α, β)
    @test deepcollect(z3) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    α, β = randn(ComplexF64, 2)
    z4 = @constinferred add(y, x, α)
    @test deepcollect(z4) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    z4 = @constinferred add(y, x, α, β)
    @test deepcollect(z4) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))

    α, β = randn(ComplexF64, 2)
    z5 = @constinferred add!!(deepcopy(y), xcopy, α)
    @test deepcollect(z5) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    z5 = @constinferred add!!(deepcopy(y), xcopy, α, β)
    @test deepcollect(z5) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    α, β = randn(ComplexF64, 2)
    z5 = @constinferred add!!(deepcopy(y), xcopy, α)
    @test deepcollect(z5) ≈ (muladd.(deepcollect(x), α, deepcollect(y)))
    @test all(deepcollect(xcopy) .== deepcollect(x))
    z5 = @constinferred add!!(deepcopy(y), xcopy, α, β)
    @test deepcollect(z5) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* β))
    @test all(deepcollect(xcopy) .== deepcollect(x))

    # test strong zero
    α = randn(ComplexF64)
    z6 = @constinferred add(y, x, α, Zero())
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* Zero()))
    z6 = @constinferred add(y, x, α, false)
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(y) .* false))

    α = randn(scalartype(x))
    z6 = deepcopy(nan_y)
    z6 = @constinferred add!(z6, x, α, Zero())
    @test !any(isnan, z6)
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(nan_y) .* Zero()))
    z6 = deepcopy(nan_y)
    z6 = @constinferred add!(z6, x, α, false)
    @test !any(isnan, z6)
    @test deepcollect(z6) ≈ (muladd.(deepcollect(x), α, deepcollect(nan_y) .* false))
    z6 = deepcopy(nan_y)
    z6 = @constinferred add!(z6, x, α, 0.0)
    @test !any(isnan, z6) # the BLAS call actually also forces strong zero even for 0.0

    α, β = randn(ComplexF64, 2)
    @test_throws InexactError add!(deepcopy(y), xcopy, α)
    @test_throws InexactError add!(deepcopy(y), xcopy, α, β)
end

@testset "inner" begin
    s = @constinferred inner(x, y)
    @test s ≈ inner(deepcollect(x), deepcollect(y))

    α, β = randn(ComplexF64, 2)
    s2 = @constinferred inner(scale(x, α), scale(y, β))
    @test s2 ≈ inner(α * deepcollect(x), β * deepcollect(y))
end

@testset "project! and unproject!!" begin
    n = 4
    for T in (Float64, ComplexF64)
        xT = randn(T, 3, 3, 3)
        Q = Matrix(qr(randn(T, length(xT), n)).Q)
        b = OrthonormalBasis([reshape(Q[:, i], size(xT)) for i in 1:n])
        ref = [inner(b[i], xT) for i in 1:n]

        c = @constinferred project!(zeros(T, n), b, xT)
        @test c ≈ ref
        α, β = randn(T, 2)
        c0 = randn(T, n)
        c = project!(copy(c0), b, xT, α, β)
        @test c ≈ β .* c0 .+ α .* ref
        c = project!(fill(T(NaN), n), b, xT, α, false)
        @test !any(isnan, c)
        @test c ≈ α .* ref
        r = 2:3
        c = project!(zeros(T, length(r)), b, xT, true, false, r)
        @test c ≈ ref[r]
        @test project!(zeros(T, 0), b, xT, true, false, 1:0) == zeros(T, 0)
        @test_throws DimensionMismatch project!(zeros(T, n - 1), b, xT)

        coeffs = randn(T, n)
        yref = sum(coeffs[i] * b[i] for i in 1:n)
        y = @constinferred unproject!!(zerovector(xT), b, coeffs)
        @test y ≈ yref
        y0 = randn(T, size(xT))
        y = unproject!!(copy(y0), b, coeffs, α, β)
        @test y ≈ β .* y0 .+ α .* yref
        ynan = fill(T(NaN), size(xT))
        y = unproject!!(ynan, b, coeffs, α, false)
        @test !any(isnan, y)
        @test y ≈ α .* yref
        y = unproject!!(zerovector(xT), b, coeffs[r], true, false, r)
        @test y ≈ sum(coeffs[j] * b[i] for (j, i) in zip(r, r))
        y = unproject!!(copy(y0), b, zeros(T, 0), true, β, 1:0)
        @test y ≈ β .* y0
        @test_throws DimensionMismatch unproject!!(zerovector(xT), b, coeffs[1:(n - 1)])

        @test b * coeffs ≈ yref

        @test unproject!!(zerovector(xT), b, project!(zeros(T, n), b, yref)) ≈ yref
        @test project!(zeros(T, n), b, unproject!!(zerovector(xT), b, coeffs)) ≈ coeffs
    end
end

@testset "project! and unproject!! (multithreaded)" begin
    # Non-BLAS element types bypass the BLAS methods, so these hit the threaded
    # code paths in `project!` (fallbacks.jl) and `unproject_linear_multithreaded!`.
    # With n = 32 the unproject kernel uses blocks of 128 entries, so m = 1001 gives
    # several blocks per thread and a ragged final block.
    nthreads = Threads.nthreads()
    if nthreads == 1
        @warn "Julia started with one thread; multithreaded project!/unproject!! code paths are not tested"
    end
    n = 32
    sz = (7, 11, 13) # m = 1001
    r = 3:2:29
    old_nthreads = VectorInterface.get_num_threads()
    try
        for T in (BigFloat, Complex{BigFloat})
            xT = randn(T, sz)
            b = [randn(T, sz) for _ in 1:n]
            coeffs = randn(T, n)
            y0 = randn(T, sz)
            c0 = randn(T, n)
            α, β = randn(T, 2)

            run_all() = (
                project!(zeros(T, n), b, xT),
                project!(copy(c0), b, xT, α, β),
                project!(fill(T(NaN), length(r)), b, xT, α, false, r),
                unproject!!(zerovector(xT), b, coeffs),
                unproject!!(copy(y0), b, coeffs, α, β),
                unproject!!(fill(T(NaN), sz), b, coeffs[1:length(r)], α, false, r),
                unproject!!(copy(y0), b, zeros(T, 0), true, β, 1:0),
            )

            VectorInterface.set_num_threads(1)
            single = run_all()
            VectorInterface.set_num_threads(nthreads)
            @test VectorInterface.get_num_threads() == nthreads
            multi = run_all()

            ref_proj = [inner(b[i], xT) for i in 1:n]
            ref_unproj = sum(coeffs[i] * b[i] for i in 1:n)
            ref_unproj_r = sum(coeffs[j] * b[i] for (j, i) in enumerate(r))
            refs = (
                ref_proj,
                β .* c0 .+ α .* ref_proj,
                α .* ref_proj[r],
                ref_unproj,
                β .* y0 .+ α .* ref_unproj,
                α .* ref_unproj_r,
                β .* y0,
            )
            for (s, m, ref) in zip(single, multi, refs)
                @test !any(isnan, m)
                @test m ≈ ref
                @test m ≈ s
            end

            # mixed element types also miss the BLAS methods
            yF = unproject!!(zeros(Float64, sz), map(v -> Float64.(real(v)), b), Float32.(real(coeffs)))
            @test yF ≈ Float64.(sum(Float32.(real(coeffs[i])) * real(b[i]) for i in 1:n))
            cF = project!(zeros(Float32, n), map(v -> Float64.(real(v)), b), Float64.(real(xT)))
            @test cF ≈ Float32.([inner(real(b[i]), real(xT)) for i in 1:n])

            @test_throws DimensionMismatch unproject!!(zerovector(xT), b, coeffs[1:(n - 1)])
            @test_throws DimensionMismatch unproject!!(zeros(T, length(xT) - 1), b, coeffs)
            @test_throws DimensionMismatch project!(zeros(T, n - 1), b, xT)
        end
    finally
        VectorInterface.set_num_threads(old_nthreads)
    end
end

@testset "rank1update!" begin
    n = 4
    for T in (Float64, ComplexF64)
        xT = randn(T, 3, 3, 3)
        b0 = [randn(T, size(xT)) for _ in 1:n]
        v = randn(T, size(xT))
        c = randn(T, n)

        b = OrthonormalBasis(deepcopy(b0))
        b′ = @constinferred rank1update!(b, v, c)
        @test b′ === b
        for i in 1:n
            @test b[i] ≈ b0[i] .+ v .* conj(c[i])
        end

        α, β = randn(T, 2)
        b = OrthonormalBasis(deepcopy(b0))
        rank1update!(b, v, c, α, β)
        for i in 1:n
            @test b[i] ≈ β .* b0[i] .+ α .* v .* conj(c[i])
        end

        b = OrthonormalBasis([fill(T(NaN), size(xT)) for _ in 1:n])
        rank1update!(b, v, c, α, false)
        for i in 1:n
            @test !any(isnan, b[i])
            @test b[i] ≈ α .* v .* conj(c[i])
        end

        r = 2:3
        b = OrthonormalBasis(deepcopy(b0))
        rank1update!(b, v, c[r], α, β, r)
        for i in 1:n
            if i in r
                @test b[i] ≈ β .* b0[i] .+ α .* v .* conj(c[i])
            else
                @test b[i] == b0[i]
            end
        end
        b = OrthonormalBasis(deepcopy(b0))
        rank1update!(b, v, zeros(T, 0), α, β, 1:0)
        @test all(b[i] == b0[i] for i in 1:n)

        @test_throws DimensionMismatch rank1update!(OrthonormalBasis(deepcopy(b0)), v, randn(T, n + 1))
    end
end

@testset "basistransform! (BLASVector)" begin
    m = 5
    sz = (3, 3, 3)
    function ref_transform(b0, U)
        b = deepcopy(b0)
        for j in 1:size(U, 2)
            b[j] = sum(b0[i] * U[i, j] for i in 1:size(U, 1))
        end
        return b
    end
    gram(b) = [inner(b[i], b[j]) for i in 1:length(b), j in 1:length(b)]

    for T in (Float32, Float64, ComplexF32, ComplexF64)
        Q = Matrix(qr(randn(T, prod(sz), m)).Q)
        b0 = [reshape(Q[:, i], sz) for i in 1:m]
        U = Matrix(qr(randn(T, m, m)).Q)
        Uiso = Matrix(qr(randn(T, m, 3)).Q)
        Ureal = Matrix(qr(randn(real(T), m, m)).Q)

        b = OrthonormalBasis(deepcopy(b0))
        b′ = @constinferred basistransform!(b, U)
        @test b′ === b
        @test collect(b) ≈ ref_transform(b0, U)
        @test gram(b) ≈ I
        @test all(size(b[j]) == sz for j in 1:m)

        bgen = OrthonormalBasis(deepcopy(b0))
        invoke(basistransform!, Tuple{Any, Any}, bgen, U)
        @test collect(b) ≈ collect(bgen)

        b = basistransform!(OrthonormalBasis(deepcopy(b0)), U')
        @test collect(b) ≈ ref_transform(b0, U')
        @test gram(b) ≈ I

        b = basistransform!(OrthonormalBasis(deepcopy(b0)), Uiso)
        @test collect(b) ≈ ref_transform(b0, Uiso)
        @test all(b[j] == b0[j] for j in 4:m)
        @test gram(b)[1:3, 1:3] ≈ I

        b = basistransform!(OrthonormalBasis(deepcopy(b0)), Ureal)
        @test collect(b) ≈ ref_transform(b0, Ureal)

        M = Matrix(qr(randn(T, 20, m)).Q)
        M0 = copy(M)
        bv = OrthonormalBasis([view(M, :, i) for i in 1:m])
        basistransform!(bv, U)
        @test M ≈ M0 * U

        @test_throws DimensionMismatch basistransform!(OrthonormalBasis(deepcopy(b0)), randn(T, m + 1, m))
    end
end
