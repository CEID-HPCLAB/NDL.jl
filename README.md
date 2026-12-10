<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://ghrb.waren.build/render/banner?header=%21%5Bicon+src%3D%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FNDL.jl%2Fmain%2Fdocs%2Fspacer.png%22+w%3D%22217px%22+h%3D%221px%22%5D+NDL.jl&images=%5B%7B%22src%22%3A%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FNDL.jl%2Fmain%2Fdocs%2FLogo_dark.png%22%2C%22x%22%3A203.6%2C%22y%22%3A42.2%2C%22w%22%3A217.3%2C%22h%22%3A182.8%7D%5D&bg=161B22-21262D&color=E6EDF3&headerfont=Fraunces">
    <source media="(prefers-color-scheme: light)"
      srcset="https://ghrb.waren.build/render/banner?header=%21%5Bicon+src%3D%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FNDL.jl%2Fmain%2Fdocs%2Fspacer.png%22+w%3D%22217px%22+h%3D%221px%22%5D+NDL.jl&images=%5B%7B%22src%22%3A%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FNDL.jl%2Fmain%2Fdocs%2FLogo_light.png%22%2C%22x%22%3A203.6%2C%22y%22%3A42.2%2C%22w%22%3A217.3%2C%22h%22%3A182.8%7D%5D&bg=F6F9FD-E8F0FA&color=1F2328&headerfont=Fraunces">
    <img alt="NDL.jl" width="100%"
      src="https://ghrb.waren.build/render/banner?header=%21%5Bicon+src%3D%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FNDL.jl%2Fmain%2Fdocs%2Fspacer.png%22+w%3D%22217px%22+h%3D%221px%22%5D+NDL.jl&images=%5B%7B%22src%22%3A%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FNDL.jl%2Fmain%2Fdocs%2FLogo_light.png%22%2C%22x%22%3A203.6%2C%22y%22%3A42.2%2C%22w%22%3A217.3%2C%22h%22%3A182.8%7D%5D&bg=F6F9FD-E8F0FA&color=1F2328&headerfont=Fraunces">
  </picture>
</p>
 
# NDL.jl: A Julia Package for Distributed Numerical Differentiation

[![Julia](https://img.shields.io/badge/Julia-1.12-purple?logo=julia&logoColor=white)](https://julialang.org)
[![Torcalia](https://img.shields.io/github/v/release/CEID-HPCLAB/Torcalia.jl?label=Torcalia&color=C94F00&style=flat&logo=dna&logoColor=white)](https://github.com/CEID-HPCLAB/Torcalia.jl/tree/v0.1.0)
[![License: GPL v2](https://img.shields.io/badge/License-GPL--2.0-FFDEAD)](COPYING)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)<br>
![HPC](https://img.shields.io/badge/High--Performance%20Computing-HPC-green)
![Numerical Differentiation](https://img.shields.io/badge/Numerical%20Differentiation-00599C)

**NDL.jl** is a Julia-native implementation of **`NDL (Numerical Differentiation Library)`** from [`CEID-HPCLAB/pi4u`](https://github.com/CEID-HPCLAB/pi4u/tree/main/derivatives/pndl), designed for **black-box scientific and engineering simulations** where automatic differentiation is unavailable and function evaluations must be distributed across multi-core workstations or multi-node clusters.

At its core, NDL.jl is built on top of [**Torcalia.jl**](https://github.com/CEID-HPCLAB/Torcalia.jl), an MPI + X asynchronous many-task (AMT) runtime system inspired by [TORC](https://ieeexplore.ieee.org/document/6169554), enabling execution across both shared and distributed memory platforms.

> [!NOTE]
> For a detailed description of the original NDL Fortran library, we refer the reader to the two original papers [[1](https://doi.org/10.1016/j.cpc.2009.02.004), [2](https://doi.org/10.1016/j.cpc.2014.04.002)], both published in *Computer Physics Communications*.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Testing and Benchmarks](#testing-and-benchmarks)
- [Repository Structure](#repository-structure)
- [When to Use NDL.jl](#when-to-use-ndljl)
- [Acknowledgments](#acknowledgments)
- [Contact](#contact)
- [License](#license)

## Features

- **Complete derivative suite.** All NDL routines are available, with configurable accuracy order:

  | Function | Computes | Accuracy orders |
  |:--|:--|:--|
  | `ndl_gradient` | Gradient $\nabla f(x)$ of a scalar function | $O(h)$, $O(h^2)$, $O(h^4)$ |
  | `ndl_jacobian` | Jacobian $J_F(x)$ of a vector-valued function | $O(h)$, $O(h^2)$ |
  | `ndl_hessian` | Hessian $\nabla^2 f(x)$ of a scalar function | $O(h)$, $O(h^2)$ |
  | `ndl_grad_hessian` | Gradient and Hessian in a single evaluation batch | $O(h)$, $O(h^2)$ |
  | `ndl_hessian_from_grad` | Hessian from a user-supplied gradient $\nabla f$ | $O(h)$, $O(h^2)$ |

- **Bound constraints.** Lower and upper bounds (`xl`, `xu`) are respected automatically: the stencil switches between central, forward, and backward differences so that $f$ is never evaluated outside the feasible region.

- **Noise-aware step selection.** Step sizes are chosen per coordinate from the estimated function accuracy `feps`, following the original NDL formulas. User-defined steps can be supplied via `uh`.

- **No redundant evaluations.** All stencil points are planned before any evaluation takes place, and points shared across derivative components are evaluated only once (e.g., exactly $2N^2 + 1$ evaluations for an unconstrained $O(h^2)$ Hessian).

- **Interchangeable execution backends.** The same call runs serially, on multiple threads, or across an MPI cluster by changing a single keyword argument:
  - `SerialBackend()`: sequential execution, intended for debugging.
  - `ThreadsBackend()`: shared-memory parallelism via [`Threads.@spawn`](https://docs.julialang.org/en/v1/base/multi-threading/).
  - `TorcaliaBackend()`: MPI + Julia Threads execution with inter-node work stealing.

- **Arbitrary precision.** Supports any `AbstractFloat` type, including `Float32`, `Float64`, and `BigFloat`.

## Installation

`NDL.jl` requires **Julia 1.11 or later**, as it relies on the `[sources]` section of `Project.toml` to fetch [`Torcalia.jl`](https://github.com/CEID-HPCLAB/Torcalia.jl) directly from GitHub.

### Option 1: Clone and Run Locally (Recommended for Tests & Benchmarks)

```bash
git clone https://github.com/CEID-HPCLAB/NDL.jl.git
cd NDL.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Pkg.instantiate()` resolves `[sources]` and installs `Torcalia.jl` and `MPI.jl` automatically.

### Option 2: Add to an existing project

Since `Torcalia.jl` is not yet registered in the General registry, it must be added first:

```julia
using Pkg
Pkg.add(url = "https://github.com/CEID-HPCLAB/Torcalia.jl", rev = "v0.1.0", subdir = "Torcalia")
Pkg.add(url = "https://github.com/CEID-HPCLAB/NDL.jl")
```

### Optional: Use a system MPI installation

By default, `MPI.jl` uses its own bundled MPI binary. To use a system installation (e.g., `MPICH` or `Open MPI`) instead:

```julia
using MPIPreferences
MPIPreferences.use_system_binary(; extra_paths = ["/path/to/mpi/lib"], mpiexec = "/path/to/mpi/bin/mpiexec")
```

Replace `/path/to/mpi` with the installation prefix of your MPI library. You can find it with `which mpiexec`, which typically returns `<prefix>/bin/mpiexec`.

## Quick Start

### Local Execution (`SerialBackend` / `ThreadsBackend`)

```julia
using NDL

f(x) = x[1]^2 * sin(x[2]) + exp(x[1]) * cos(x[2])^2
x = [-1.0, 1.0]

# O(h^4) gradient
g = ndl_gradient(f, x; order = 4)
println("Gradient: ", g.grad, "  (evaluations: ", g.noc, ")")

# O(h^2) gradient and Hessian in a single multithreaded batch
gh = ndl_grad_hessian(f, x; order = 2, backend = ThreadsBackend())
println("Hessian: ", gh.hess, "  (evaluations: ", gh.noc, ")")
```

Start Julia with multiple threads (e.g., `julia --threads 8`) to benefit from `ThreadsBackend()`.

### Bound-constrained differentiation

If $x$ lies close to a bound, `NDL.jl` automatically switches to one-sided differences:

```julia
# x[1] = -1.0 sits just above its lower bound, so a forward stencil is used
g = ndl_gradient(f, x; order = 2, xl = [-1.0 - 1e-9, -Inf], xu = [Inf, Inf])
```

> [!IMPORTANT]
> Every coordinate must lie **strictly** inside its bounds, i.e., `xl[i] < x[i] < xu[i]`. Otherwise, an `ArgumentError` is thrown.

### Distributed MPI+X execution with Torcalia (`TorcaliaBackend`)

Define the objective function at **top level** (outside `main`), so that every MPI rank can resolve it:

```julia
import Torcalia as Torc
using NDL

rosenbrock(x) = sum(100 * (x[i+1] - x[i]^2)^2 + (1 - x[i])^2 for i in 1:length(x)-1)

function main()
    Torc.enable_stealing()  # optional: dynamic load balancing across MPI ranks
    x = collect(range(-1.2, 1.5; length = 20))

    res = ndl_hessian(rosenbrock, x; order = 2, backend = TorcaliaBackend())
    println("Computed a $(size(res.hess)) Hessian with $(res.noc) function evaluations.")
end

Torc.init(main)
```

Launch it with `mpiexec`:

```bash
mpiexec -n 4 julia --project=. --threads 3,0 <path/to/script>.jl
```

> [!NOTE]
> When running with more than one MPI process, `Torcalia.jl` reserves one thread per process as a *manager thread*. To get `W` worker threads per rank, start Julia with `--threads W+1,0` (e.g., `--threads 3,0` for 2 workers).

## API Reference

### Functions

| Function | Returns | Replaces (Fortran PNDL) |
|:--|:--|:--|
| `ndl_gradient(f, x; kwargs...)` | `(grad, noc)` | `PNDLG`, `PNDLGA`, `PNDL1F`, `PNDL1Q`, `PNDL1N` |
| `ndl_jacobian(rsd, x; kwargs...)` | `(jac, noc, active)` | `PNDLJ`, `PNDLJA`, `PNDLJF`, `PNDLJQ` |
| `ndl_hessian(f, x; kwargs...)` | `(hess, noc)` | `PNDLHF`, `PNDLHFA`, `PNDL2FF`, `PNDL2FQ` |
| `ndl_grad_hessian(f, x; kwargs...)` | `(grad, hess, noc)` | `PNDLGHFA`, `PNDL3FF`, `PNDL3FQ` |
| `ndl_hessian_from_grad(grd, x; kwargs...)` | `(hess, noc)` | `PNDLHG`, `PNDLHGA`, `PNDL2GF`, `PNDL2GQ` |
| `ndl_machine_eps(T = Float64)` | `T` | `PNDLACC` |

All results are returned as `NamedTuple`s. `noc` is the number of function evaluations performed. For `ndl_jacobian`, `active[i]` is `false` if variable `i` was confined to an interval too narrow for any stencil.

### Keyword arguments

All derivative routines accept the same keyword arguments:

| Keyword | Default | Description |
|:--|:--|:--|
| `order` | `2` | Accuracy order: `1`, `2`, or `4` for gradients; `1` or `2` otherwise |
| `xl`, `xu` | `∓1e300` | Lower and upper bounds for each coordinate |
| `uh` | `zeros(N)` | User-defined step sizes; automatic step selection is used where `uh[i] == 0` |
| `feps` | `0.0` | Estimated relative accuracy of `f`, in `[0, 1]`; `0.0` falls back to `ndl_machine_eps(T)` |
| `backend` | `SerialBackend()` | `SerialBackend()`, `ThreadsBackend()`, or `TorcaliaBackend(...)` |
| `warn` | `false` | Emit a warning when a variable is confined to an interval too narrow for any stencil (its derivative is set to zero) |

### Step-size selection

Unless `uh[i]` is given, the step for coordinate $i$ is

$$h_i = C \cdot \max(\lvert x_i \rvert, 1),$$

where $C$ depends on the routine and the accuracy order:

| Routine | $O(h)$ | $O(h^2)$ | $O(h^4)$ |
|:--|:--:|:--:|:--:|
| `ndl_gradient`, `ndl_jacobian`, `ndl_hessian_from_grad` | $\epsilon_f^{1/2}$ | $\epsilon_f^{1/3}$ | $\epsilon_f^{1/5}$ |
| `ndl_hessian`, `ndl_grad_hessian` | $\epsilon_f^{1/3}$ | $\epsilon_f^{1/4}$ | — |

Here $\epsilon_f$ is the value of `feps`.

### Function evaluations

Number of evaluations for an unconstrained problem with $N$ variables:

| Routine | $O(h)$ | $O(h^2)$ | $O(h^4)$ |
|:--|:--:|:--:|:--:|
| `ndl_gradient`, `ndl_jacobian`, `ndl_hessian_from_grad` | $N + 1$ | $2N$ | $4N$ |
| `ndl_hessian`, `ndl_grad_hessian` | $1 + 2N + N(N-1)/2$ | $2N^2 + 1$ | — |

Near the bounds, one-sided stencils may require a few additional points.

### `TorcaliaBackend` options

```julia
TorcaliaBackend(;
    chunksize = nothing,    # Int: group points into chunks of this size via Torcalia.map
    max_in_flight = 0,      # Int > 0: limit the number of concurrent tasks per wave
    priority = nothing,     # Torcalia.TaskPriority level (default: low)
)
```

By default, each evaluation point becomes one `Torcalia` task. For very cheap functions, `chunksize` reduces scheduling overhead. For very large problems, `max_in_flight` limits memory usage by submitting tasks in waves.

## Testing and Benchmarks

### Unit tests

The test suite is a Julia port of the original PNDL Fortran verification programs (`pt1.f`, `pt2.f`, `ptj.f`). It also includes a 10-dimensional Rosenbrock test, input validation, and `Float32` precision checks, using both `SerialBackend()` and `ThreadsBackend()`:

```bash
julia --project=. --threads 4 -e 'using Pkg; Pkg.test()'
```

### Distributed benchmark

`benchmarks/rosen.jl` computes the Hessian of a 20-dimensional Rosenbrock function ($2N^2 + 1 = 801$ evaluations), where each evaluation simulates ~5 ms of solver work. It reports the runtime, speedup over an estimated serial run, and accuracy for three `TorcaliaBackend` configurations:

```bash
mpiexec -n 4 julia --project=. --threads 3,0 benchmarks/rosen.jl
```

For fine-grained tasks (below ~10 ms), the polling interval of `Torcalia.jl` can be reduced through environment variables:

```bash
TORCALIA_WORKER_YIELDTIME=0.0001 TORCALIA_MANAGER_YIELDTIME=0.0001 mpiexec -n 4 julia --project=. --threads 3,0 benchmarks/rosen.jl
```

## Repository Structure

```
NDL.jl/
├── src/
│   ├── NDL.jl         # Module definition and exports
│   ├── backend.jl     # Serial, Threads, and Torcalia execution backends
│   ├── gradient.jl    # ndl_gradient
│   ├── jacobian.jl    # ndl_jacobian
│   ├── hessian.jl     # ndl_hessian, ndl_grad_hessian, ndl_hessian_from_grad
│   └── utils.jl       # Input validation, step sizes, machine accuracy
├── test/
│   └── runtests.jl    # Port of the original PNDL Fortran test suite
├── benchmarks/
│   └── rosen.jl       # Distributed Hessian benchmark
├── Project.toml
└── COPYING
```

## When to Use NDL.jl

Use `NDL.jl` to differentiate **black-box, legacy, or noisy functions**, such as CFD/FEM solvers, compiled C/Fortran codes, or stochastic simulations, with a moderate number of parameters, where each evaluation is expensive and evaluations can run in parallel.

**Use automatic differentiation instead** (e.g., `ForwardDiff.jl`, `Enzyme.jl`, or `Mooncake.jl`) if your model is written in pure Julia, or if it has thousands of parameters or more.

## Acknowledgments

`NDL.jl` is based on the original **NDL** library from the [pi4u](https://github.com/CEID-HPCLAB/pi4u) framework, developed at the University of Ioannina and ETH Zurich by C. Voglis, P. E. Hadjidoukas, I. E. Lagaris, D. G. Papageorgiou, P. Angelikopoulos, and collaborators.

## Contact

For questions, bug reports, or other inquiries, please open a [GitHub issue](https://github.com/CEID-HPCLAB/NDL.jl/issues) or contact Dimitris Metaxakis at [d.metaxakis@ceid.upatras.gr](mailto:d.metaxakis@ceid.upatras.gr).

## License

`NDL.jl` is distributed under the terms of the **GNU General Public License, version 2**, in line with the original PNDL library. See [`COPYING`](COPYING) for details.