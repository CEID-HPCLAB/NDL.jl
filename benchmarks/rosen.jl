# Copyright (c) 2026 Dimitris Metaxakis, CEID-HPCLAB, University of Patras.
# Distributed under the GNU General Public License v2.0 (see COPYING).

import Torcalia as Torc
using pndlEngine
using Printf

# Top-level objective function (visible to all MPI ranks).
# A ~5 ms CPU busy-loop is utilized to simulate a real black-box simulation.
function expensive_rosenbrock(x::Vector{Float64})::Float64
    t_end = time_ns() + 5_000_000  # 5 ms of simulated solver work
    acc = 0.0
    while time_ns() < t_end
        acc += 1e-12
    end

    s = 0.0
    @inbounds for i in 1:(length(x) - 1)
        s += 100.0 * (x[i + 1] - x[i]^2)^2 + (1.0 - x[i])^2
    end
    return s + acc * 0.0
end

function rosenbrock_hess_exact(x::Vector{Float64})
    n = length(x)
    H = zeros(Float64, n, n)
    for i in 1:(n - 1)
        H[i, i]         += 1200.0 * x[i]^2 - 400.0 * x[i + 1] + 2.0
        H[i + 1, i + 1] += 200.0
        H[i, i + 1]      = -400.0 * x[i]
        H[i + 1, i]      = -400.0 * x[i]
    end
    return H
end

relerr(fn, fa) = abs(fn - fa) / max(1.0, abs(fa))

function main()
    N = 20
    x = collect(range(-1.2, 1.5; length=N))
    Ha = rosenbrock_hess_exact(x)

    Torc.enable_stealing()

    println("="^70)
    @printf("PNDL High-Dimensional Hessian Benchmark (N = %d, expected NOC = %d)\n", N, 2 * N^2 + 1)
    @printf("Resources: %d MPI node(s) × %d worker thread(s)/node = %d total workers\n",
            Torc.num_nodes(), Torc.num_local_workers(), Torc.num_workers())
    println("="^70)

    # Warmup (triggers JIT compilation on workers)
    _ = pndl_gradient(expensive_rosenbrock, x[1:2]; order=1, backend=TorcaliaBackend())

    # Estimate baseline single-core serial time from 10 evaluations
    t_s = @elapsed for _ in 1:10
        expensive_rosenbrock(x)
    end
    est_serial = (t_s / 10) * (2 * N^2 + 1)
    @printf("Estimated 1-core Serial Time (801 evals @ %.2f ms): %.3f s\n\n", (t_s / 10) * 1e3, est_serial)

    configs = [
        ("Torcalia (1 task/pt)",       TorcaliaBackend()),
        ("Torcalia (chunksize=8)",     TorcaliaBackend(chunksize=8)),
        ("Torcalia (max_in_flight=64)", TorcaliaBackend(max_in_flight=64)),
    ]

    for (label, backend) in configs
        t0 = Torc.gettime()
        res = pndl_hessian(expensive_rosenbrock, x; order=2, backend=backend)
        elapsed = Torc.gettime() - t0
        err = maximum(relerr.(res.hess, Ha))
        speedup = est_serial / elapsed

        @printf("%-28s | time = %6.3f s | speedup = %5.2fx | NOC = %d | max_err = %.2e\n",
                label, elapsed, speedup, res.noc, err)
    end
    println("="^70)
end

Torc.init(main)