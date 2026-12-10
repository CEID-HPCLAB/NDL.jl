# Adapted from Fortran PNDL test suite (pi4u/derivatives/pndl), December 2026.
# Original authors: C. Voglis, I. E. Lagaris, P. E. Hadjidoukas, et al.
# Copyright (c) 2026 Dimitris Metaxakis, CEID-HPCLAB, University of Patras.
# Distributed under the GNU General Public License v2.0 (see COPYING).
using Test
using NDL
using Aqua

relerr(fn, fa) = abs(fn - fa) / max(1.0, abs(fa))

# Analytic N-dimensional Rosenbrock function, gradient, and Hessian
function rosenbrock(x::AbstractVector{T}) where {T}
    s = zero(T)
    for i in 1:(length(x) - 1)
        s += T(100) * (x[i + 1] - x[i]^2)^2 + (one(T) - x[i])^2
    end
    return s
end

function rosenbrock_grad(x::AbstractVector{T}) where {T}
    n = length(x)
    g = zeros(T, n)
    for i in 1:(n - 1)
        g[i]     += -T(400) * x[i] * (x[i + 1] - x[i]^2) - T(2) * (one(T) - x[i])
        g[i + 1] +=  T(200) * (x[i + 1] - x[i]^2)
    end
    return g
end

function rosenbrock_hess(x::AbstractVector{T}) where {T}
    n = length(x)
    H = zeros(T, n, n)
    for i in 1:(n - 1)
        H[i, i]         += T(1200) * x[i]^2 - T(400) * x[i + 1] + T(2)
        H[i + 1, i + 1] += T(200)
        H[i, i + 1]      = -T(400) * x[i]
        H[i + 1, i]      = -T(400) * x[i]
    end
    return H
end

@testset "NDL.jl Full Test Suite" begin

    @testset "TEST1: Gradients (pt1.f / t1.out)" begin
        funcs = [
            ("sin(x)",        x -> sin(x[1]),                x -> cos(x[1])),
            ("exp(x)",        x -> exp(x[1]),                x -> exp(x[1])),
            ("x^2 * sin(x)",  x -> x[1]^2 * sin(x[1]),       x -> 2x[1]*sin(x[1]) + x[1]^2*cos(x[1])),
            ("7*exp(-x^2/8)", x -> 7.0 * exp(-x[1]^2 / 8.0), x -> -7.0 * x[1] * exp(-x[1]^2 / 8.0) / 4.0),
        ]
        pts, bnd, big, fail = [-4.0, -2.0, 0.0, 2.0], 1e-9, 1e300, 1e-6

        for backend in (SerialBackend(), ThreadsBackend())
            for (_, f, df) in funcs, x0 in pts, mode in (-1, 0, 1), ord in (1, 2, 4)
                xl = mode == -1 ? [x0 - bnd] : [-big]
                xu = mode ==  1 ? [x0 + bnd] : [ big]
                res = ndl_gradient(f, [x0]; order=ord, xl=xl, xu=xu, backend=backend)
                @test relerr(res.grad[1], df([x0])) <= fail
            end
        end

        @test isapprox(ndl_gradient(x -> sin(x[1]), [-4.0]; order=4).grad[1], -0.65364362085799; atol=1e-13)
        @test isapprox(ndl_gradient(x -> x[1]^2 * sin(x[1]), [0.0]; order=1).grad[1], 1.0e-15; rtol=1e-12)
    end

    @testset "TESTJ: Jacobians (ptj.f / tj.out)" begin
        rsd(x) = [sin(x[1]), exp(x[1]), x[1] * cos(x[1])]
        jac_exact(x) = reshape([cos(x[1]), exp(x[1]), cos(x[1]) - x[1] * sin(x[1])], 3, 1)
        pts, bnd, big, fail = [-4.0, -2.0, 0.0, 2.0, 4.0], 1e-9, 1e300, 1e-6

        for backend in (SerialBackend(), ThreadsBackend())
            for x0 in pts, mode in (-1, 0, 1), ord in (1, 2)
                xl = mode == -1 ? [x0 - bnd] : [-big]
                xu = mode ==  1 ? [x0 + bnd] : [ big]
                res = ndl_jacobian(rsd, [x0]; order=ord, xl=xl, xu=xu, backend=backend)
                @test maximum(relerr.(res.jac, jac_exact([x0]))) <= fail
            end
        end
    end

    @testset "TEST2: Hessians (pt2.f / t2.out)" begin
        f(x) = x[1]^2 * sin(x[2]) + exp(x[1]) * cos(x[2])^2
        grd(x) = [
            2.0 * x[1] * sin(x[2]) + exp(x[1]) * cos(x[2])^2,
            x[1]^2 * cos(x[2]) - 2.0 * exp(x[1]) * cos(x[2]) * sin(x[2]),
        ]
        function hess_exact(x)
            h11 = 2.0 * sin(x[2]) + exp(x[1]) * cos(x[2])^2
            h22 = -x[1]^2 * sin(x[2]) - 2.0 * exp(x[1]) * (cos(x[2])^2 - sin(x[2])^2)
            h21 = 2.0 * x[1] * cos(x[2]) - 2.0 * exp(x[1]) * cos(x[2]) * sin(x[2])
            return [h11 h21; h21 h22]
        end

        x, bnd, big, fail = [-1.0, 1.0], 1e-9, 1e300, 1e-4
        Ha, Ga = hess_exact(x), grd(x)

        for backend in (SerialBackend(), ThreadsBackend())
            for m1 in (-1, 0, 1), m2 in (-1, 0, 1), ord in (1, 2)
                xl = [m1 == -1 ? x[1] - bnd : -big, m2 == -1 ? x[2] - bnd : -big]
                xu = [m1 ==  1 ? x[1] + bnd :  big, m2 ==  1 ? x[2] + bnd :  big]

                rf = ndl_grad_hessian(f, x; order=ord, xl=xl, xu=xu, backend=backend)
                @test maximum(relerr.(rf.hess, Ha)) <= fail
                @test maximum(relerr.(rf.grad, Ga)) <= fail
                @test rf.hess == rf.hess'

                rg = ndl_hessian_from_grad(grd, x; order=ord, xl=xl, xu=xu, backend=backend)
                @test maximum(relerr.(rg.hess, Ha)) <= fail
                @test rg.hess == rg.hess'
            end
        end

        rf2 = ndl_hessian(f, x; order=2)
        @test isapprox(rf2.hess[1, 1],  1.79033576483; atol=1e-8)
        @test isapprox(rf2.hess[2, 1], -1.41511642969; atol=1e-8)
        @test isapprox(rf2.hess[2, 2], -0.535287250552; atol=1e-8)
        @test rf2.noc == 9
    end

    @testset "Higher-Dimensional Rosenbrock (N = 10)" begin
        n = 10
        x = collect(range(-1.2, 1.5; length=n))
        Ga = rosenbrock_grad(x)
        Ha = rosenbrock_hess(x)

        rg = ndl_gradient(rosenbrock, x; order=4, backend=ThreadsBackend())
        @test maximum(relerr.(rg.grad, Ga)) <= 1e-8
        @test rg.noc == 4 * n

        rh = ndl_grad_hessian(rosenbrock, x; order=2, backend=ThreadsBackend())
        @test maximum(relerr.(rh.grad, Ga)) <= 1e-5
        @test maximum(relerr.(rh.hess, Ha)) <= 1e-4
        @test rh.noc == 2 * n^2 + 1  # exact deduplicated count: 201 points
    end

    @testset "Validation, Bounds Edge Cases & Generic Precision" begin
        f(x) = sum(abs2, x)
        @test_throws ArgumentError ndl_gradient(f, [1.0]; order=3)               # invalid IORD
        @test_throws ArgumentError ndl_gradient(f, [1.0]; xl=[1.0], xu=[2.0])    # x on bound (IERR=4)
        @test_throws ArgumentError ndl_gradient(f, [1.0]; xl=[2.0], xu=[0.0])    # xu < xl (IERR=3)
        @test_throws ArgumentError ndl_gradient(f, [1.0]; feps=-0.1)             # invalid feps (IERR=5)

        # Tiny confined interval sets derivative to 0.0 without crashing
        rc = ndl_gradient(f, [1.0]; order=2, xl=[1.0 - 1e-12], xu=[1.0 + 1e-12])
        @test rc.grad[1] == 0.0

        # Float32 generic precision support (not possible in original Fortran)
        r32 = ndl_gradient(x -> sin(x[1]), Float32[0.5]; order=2)
        @test eltype(r32.grad) == Float32
        @test isapprox(r32.grad[1], cos(Float32(0.5)); rtol=1e-4)
    end

    @testset "Code quality (Aqua.jl)" begin
        # MPI and MPIPreferences are kept as direct dependencies so that users can
        # configure a system MPI from the package environment, even though src/ does not load them.
        Aqua.test_all(NDL; stale_deps = (ignore = [:MPI, :MPIPreferences],))
    end
end
