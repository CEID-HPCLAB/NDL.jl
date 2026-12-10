# PNDL.jl

[![Julia](https://img.shields.io/badge/Julia-1.12-purple?logo=julia&logoColor=white)](https://julialang.org)
![HPC](https://img.shields.io/badge/High--Performance%20Computing-HPC-green)
[![License: GPL v2](https://img.shields.io/badge/License-GPL_v2-blue.svg)](COPYING)

A Julia-native reimplementation of **PNDL (Parallel Numerical Differentiation Library)** from [`CEID-HPCLAB/pi4u`](https://github.com/CEID-HPCLAB/pi4u/tree/main/derivatives/pndl), built for **black-box scientific and engineering simulations** where automatic differentiation is unavailable and function evaluations must be distributed across multicore workstations or MPI clusters.

Distributed shared/distributed-memory execution is powered by [**Torcalia.jl**](https://github.com/CEID-HPCLAB/Torcalia.jl) (an MPI + Threads **Asynchronous Many-Task (AMT)** runtime inspired by `TORC`).

---

## Features

* **Full PNDL Derivative Suite:**
  * **Gradients** (`pndl_gradient`) — orders `1`, `2`, and `4`
  * **Jacobians** (`pndl_jacobian`) — orders `1` and `2`
  * **Hessians from scalar $f(x)$** (`pndl_hessian`) — orders `1` and `2`
  * **Combined Gradient + Hessian** (`pndl_grad_hessian`) — single deduplicated batch, orders `1` and `2`
  * **Hessians from analytic $\nabla f(x)$** (`pndl_hessian_from_grad`) — orders `1` and `2`
* **Bound-Constrained Stencil Shifting:** Accepts lower/upper box bounds (`xl`, `xu`) and automatically switches between central, forward, and backward differences so $f(x)$ is never evaluated outside the feasible region.
* **Noise-Aware Step Sizing:** Computes optimal per-coordinate steps $h_i = \text{CON}(\text{feps}, \text{order}) \cdot \max(\vert{}x_i\vert{}, 1)$ from user-estimated function accuracy `feps` (or custom per-coordinate steps `uh`).
* **Zero Duplicate Evaluations:** A canonical `PointCache` deduplicates all shared center and axis stencil points before dispatching any tasks (e.g., exactly $2N^2 + 1$ evaluations for an unconstrained 2nd-order Hessian).
* **Swappable Execution Backends:**
  * `SerialBackend()` — single-threaded execution for debugging
  * `ThreadsBackend()` — local shared-memory parallelism via `Threads.@spawn`
  * `TorcaliaBackend()` — hybrid MPI + Threads execution with inter-node work stealing, optional `Torcalia.map` chunking (`chunksize`), and wave throttling (`max_in_flight`)
* **Generic Precision:** Works with `Float64`, `Float32`, `BigFloat`, or any `AbstractFloat`.

---

## Installation

`PNDL.jl` requires **Julia 1.11 or 1.12**. Because `Project.toml` specifies [`Torcalia.jl`](https://github.com/CEID-HPCLAB/Torcalia.jl) in its `[sources]` table, `Pkg` automatically fetches both `Torcalia` and `MPI` when instantiating `PNDL.jl` directly.

### Option 1: Clone and Run Locally (Recommended for Tests & Benchmarks)
```bash
git clone https://github.com/CEID-HPCLAB/PNDL.jl.git
cd PNDL.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Option 2: Add to Another Project
Because `Torcalia.jl` is not yet in the General registry, add `Torcalia` first so `Pkg` can resolve `PNDL`'s dependency:

```julia
using Pkg
Pkg.add(url = "https://github.com/CEID-HPCLAB/Torcalia.jl.git", subdir = "Torcalia")
Pkg.add(url = "https://github.com/CEID-HPCLAB/PNDL.jl.git")
```

*(Optional)* To use a system MPI installation (e.g., MPICH or OpenMPI) instead of `MPI.jl`'s default JLL binary:

```julia
using MPIPreferences
MPIPreferences.use_system_binary(;
    extra_paths = ["/opt/mpich/lib/"],
    mpiexec = "/opt/mpich/bin/mpiexec",
)
```

---

## Quick Start

### 1. Local Execution (`SerialBackend` / `ThreadsBackend`)

```julia
using PNDL

f(x) = x[1]^2 * sin(x[2]) + exp(x[1]) * cos(x[2])^2
x = [-1.0, 1.0]

# 4th-order gradient with box bounds
g_res = pndl_gradient(f, x; order = 4, xl = [-1.0 - 1e-9, -Inf], xu = [Inf, Inf])
println("Gradient: ", g_res.grad, " (calls: ", g_res.noc, ")")

# 2nd-order Gradient + Hessian in a single multithreaded batch
gh_res = pndl_grad_hessian(f, x; order = 2, backend = ThreadsBackend())
println("Hessian:\n", gh_res.hess, "\nCalls: ", gh_res.noc)
```

### 2. Distributed MPI + Threads Execution (`TorcaliaBackend`)

Define the objective function at **top level** (outside `main()`) so every MPI rank can resolve it:

```julia
# example_mpi.jl
import Torcalia as Torc
using PNDL

f_obj(x) = sum(100.0 * (x[i+1] - x[i]^2)^2 + (1.0 - x[i])^2 for i in 1:(length(x) - 1))

function main()
    Torc.enable_stealing()  # optional dynamic load balancing across MPI ranks
    x = collect(range(-1.2, 1.5; length = 20))

    # Default: 1 task per unique stencil point
    res = pndl_hessian(f_obj, x; order = 2, backend = TorcaliaBackend())
    println("Computed $(size(res.hess)) Hessian using $(res.noc) unique evaluations.")
end

Torc.init(main)
```

Launch with `mpiexec` (note: when running with `> 1` MPI process, `Torcalia` reserves 1 thread per process as its manager thread, so pass `--threads (W+1),0` on Julia 1.12 for `W` worker threads per rank):

```bash
mpiexec -np 4 julia --project=. --threads 3,0 example_mpi.jl
```

---

## API Reference

All derivative routines accept the following common keyword arguments:

| Keyword | Default | Description |
| :--- | :--- | :--- |
| `order` | `2` | Accuracy order (`1, 2, 4` for gradients; `1, 2` for Jacobians & Hessians) |
| `xl`, `xu` | `±1e300` | Lower and upper box bounds (`x[i]` must satisfy `xl[i] < x[i] < xu[i]`) |
| `uh` | `zeros(N)` | Optional user-specified step sizes (uses automatic step sizing where `uh[i] == 0`) |
| `feps` | `0.0` | Estimated relative function accuracy (`0.0` resolves to `pndl_machine_eps(T)`) |
| `backend` | `SerialBackend()` | `SerialBackend()`, `ThreadsBackend()`, or `TorcaliaBackend(...)` |
| `warn` | `false` | Emit warnings when a variable is confined to an interval too small for any stencil |

### Exported Functions

| Function | Replaces (Fortran PNDL) | Returns |
| :--- | :--- | :--- |
| `pndl_gradient(f, x; ...)` | `PNDLG`, `PNDLGA`, `PNDL1F/Q/N` | `(grad, noc)` |
| `pndl_jacobian(rsd, x; ...)` | `PNDLJ`, `PNDLJA`, `PNDLJF/Q` | `(jac, noc, active)` |
| `pndl_hessian(f, x; ...)` | `PNDLHF`, `PNDLHFA`, `PNDL2FF/Q` | `(hess, noc)` |
| `pndl_grad_hessian(f, x; ...)` | `PNDLGHFA`, `PNDL3FF/Q` | `(grad, hess, noc)` |
| `pndl_hessian_from_grad(grd, x; ...)` | `PNDLHG`, `PNDLHGA`, `PNDL2GF/Q` | `(hess, noc)` |

### `TorcaliaBackend` Options

```julia
TorcaliaBackend(;
    chunksize = nothing,    # Int: bundle points per task via Torcalia.map
    max_in_flight = 0,      # Int > 0: cap concurrent tasks per wave (memory throttling)
    priority = nothing,     # Torcalia.TaskPriority level (default: low)
)
```

---

## Testing & Benchmarks

### Unit Tests (Serial & Threads)
Runs the full Julia port of PNDL's original Fortran verification suites (`pt1.f`, `pt2.f`, `ptj.f`), 10D Rosenbrock checks, input validation, and `Float32` precision tests:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

### Distributed MPI Tests
```bash
mpiexec -np 2 julia --project=. --threads 3,0 test/test_torcalia.jl
```

### High-Dimensional Hessian Benchmark ($N = 20$, 801 Evaluations)
```bash
mpiexec -np 4 julia --project=. --threads 3,0 benchmarks/rosen.jl
```

For fine-grained tasks (< 10 ms), you can reduce Torcalia's default polling sleep via environment variables:

```bash
TORCALIA_WORKER_YIELDTIME=0.0001 TORCALIA_MANAGER_YIELDTIME=0.0001 \
mpiexec -np 4 julia --project=. --threads 3,0 benchmarks/rosen.jl
```

---

## When to Use `PNDL.jl`

* **Use `PNDL.jl`** when differentiating **black-box, legacy, external, or noisy functions** (CFD/FEA solvers, compiled C/Fortran binaries, stochastic simulations) with $N \sim 1\text{–}500$ parameters where evaluations are expensive and parallelizable across an MPI cluster.
* **Use Automatic Differentiation** (`ForwardDiff.jl`, `Enzyme.jl`, `Mooncake.jl`) instead if your model is pure, smooth Julia code or has thousands to millions of parameters.

---

## Acknowledgments

Based on the original **PNDL** library from the [pi4u](https://github.com/CEID-HPCLAB/pi4u) framework (`CEID-HPCLAB/pi4u/tree/main/derivatives/pndl`), originally developed at the University of Ioannina and CSElab, ETH Zurich by Panagiotis Hadjidoukas, P. Angelikopoulos, C. Voglis, D. G. Papageorgiou, I. E. Lagaris, and collaborators, and built on [**Torcalia.jl**](https://github.com/CEID-HPCLAB/Torcalia.jl) from CEID-HPCLAB.

## License

`PNDL.jl` is free software distributed under the terms of the **GNU General Public License, version 2** (see [`COPYING`](COPYING)), matching the original PNDL library.