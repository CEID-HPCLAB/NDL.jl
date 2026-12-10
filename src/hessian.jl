# Adapted from Fortran PNDL (pi4u/derivatives/pndl) by Dimitris Metaxakis, CEID-HPCLAB, University of Patras (December 2026).
# Original authors: C. Voglis, I. E. Lagaris, P. E. Hadjidoukas, et al.
# Distributed under the GNU General Public License v2.0 (see COPYING).

# ----------------------------------------------------------------------
#    Hessian from an analytic gradient function: grd(x) -> Vector
#    Replaces PNDL2GF, PNDL2GQ, PNDLHG, PNDLHGA
# ----------------------------------------------------------------------
"""
    pndl_hessian_from_grad(grd, x; order=2, xl=nothing, xu=nothing, uh=nothing,
                           feps=0.0, backend=SerialBackend(), warn=false)

Computes the symmetric N×N Hessian matrix by differentiating the analytic
gradient function `grd(x)` using `order` ∈ {1, 2}.

Returns `(hess, noc)`.
"""
function pndl_hessian_from_grad(
    grd,
    x::AbstractVector{T};
    order::Int = 2,
    xl::Union{Nothing, AbstractVector{T}} = nothing,
    xu::Union{Nothing, AbstractVector{T}} = nothing,
    uh::Union{Nothing, AbstractVector{T}} = nothing,
    feps::T = zero(T),
    backend::AbstractBackend = SerialBackend(),
    warn::Bool = false,
) where {T<:AbstractFloat}
    res = pndl_jacobian(grd, x; order=order, xl=xl, xu=xu, uh=uh,
                        feps=feps, backend=backend, warn=warn)
    J = res.jac
    active = res.active
    n = length(x)
    H = zeros(T, n, n)

    # Symmetrize and zero out confined variables (matches PNDL2GF / PNDL2GQ)
    for j in 1:n, i in j:n
        if active[i] && active[j]
            val = (J[i, j] + J[j, i]) / T(2)
            H[i, j] = val
            H[j, i] = val
        end
    end

    return (hess = H, noc = res.noc)
end

# ----------------------------------------------------------------------
#    Point Cache for Hessian-from-F
#    Replaces Fortran's manual ISTIP / WTIP / WTIP2 arrays
# ----------------------------------------------------------------------
struct PointCache{T<:AbstractFloat}
    x::Vector{T}
    h::Vector{T}
    points::Vector{Vector{T}}
    lookup::Dict{NTuple{4, Int}, Int}
end

function PointCache(x::AbstractVector{T}, h::AbstractVector{T}) where {T<:AbstractFloat}
    return PointCache{T}(Vector{T}(x), Vector{T}(h), Vector{Vector{T}}(), Dict{NTuple{4, Int}, Int}())
end

"""Request the index of x + di*h[i]*e_i + dj*h[j]*e_j, creating it only once."""
function request!(c::PointCache{T}, i::Int=0, di::Int=0, j::Int=0, dj::Int=0) where {T}
    # Canonicalize key so (i, di, j, dj) and (j, dj, i, di) share the exact same slot
    if di == 0 && dj == 0
        key = (0, 0, 0, 0)
    elseif dj == 0
        key = (i, di, 0, 0)
    elseif di == 0
        key = (j, dj, 0, 0)
    elseif i < j
        key = (i, di, j, dj)
    else
        key = (j, dj, i, di)
    end

    return get!(c.lookup, key) do
        pt = copy(c.x)
        if key[1] != 0
            pt[key[1]] += key[2] * c.h[key[1]]
        end
        if key[3] != 0
            pt[key[3]] += key[4] * c.h[key[3]]
        end
        push!(c.points, pt)
        length(c.points)
    end
end

# ----------------------------------------------------------------------
#    Hessian (and optional Gradient) directly from scalar F(x)
#    Replaces PNDL2FF, PNDL2FQ, PNDL3FF, PNDL3FQ, PNDLHF, PNDLHFA, PNDLGHFA
# ----------------------------------------------------------------------
"""
    pndl_hessian(f, x; order=2, xl=nothing, xu=nothing, uh=nothing,
                 feps=0.0, backend=SerialBackend(), warn=false)

Computes the symmetric N×N Hessian matrix of scalar function `f(x)` using
`order` ∈ {1, 2}. Returns `(hess, noc)`.
"""
function pndl_hessian(f, x::AbstractVector{T}; kwargs...) where {T<:AbstractFloat}
    res = pndl_grad_hessian(f, x; kwargs...)
    return (hess = res.hess, noc = res.noc)
end

"""
    pndl_grad_hessian(f, x; order=2, xl=nothing, xu=nothing, uh=nothing,
                      feps=0.0, backend=SerialBackend(), warn=false)

Computes both the gradient vector and the symmetric N×N Hessian matrix of
`f(x)` in a single deduplicated parallel batch (replaces PNDL3FF / PNDL3FQ).

Returns `(grad, hess, noc)`.
"""
function pndl_grad_hessian(
    f,
    x::AbstractVector{T};
    order::Int = 2,
    xl::Union{Nothing, AbstractVector{T}} = nothing,
    xu::Union{Nothing, AbstractVector{T}} = nothing,
    uh::Union{Nothing, AbstractVector{T}} = nothing,
    feps::T = zero(T),
    backend::AbstractBackend = SerialBackend(),
    warn::Bool = false,
) where {T<:AbstractFloat}
    order in (1, 2) ||
        throw(ArgumentError("PNDL (IERR=1): Hessian order must be 1 or 2; got $order."))

    n = length(x)
    big = T(1e300)
    xl_v = isnothing(xl) ? fill(-big, n) : xl
    xu_v = isnothing(xu) ? fill( big, n) : xu
    uh_v = isnothing(uh) ? zeros(T, n)   : uh

    feps_eff = validate_inputs(x, xl_v, xu_v, uh_v, feps)
    con = order == 1 ? feps_eff^(one(T) / T(3)) : feps_eff^(one(T) / T(4))
    h = [compute_step(x[i], uh_v[i], con) for i in 1:n]

    # --- first step: plan all unique points ---
    cache = PointCache(x, h)
    k00 = request!(cache) # f(x)

    # Diagonal plans: store (kind, tuple of point indices)
    diag_plans = Vector{Tuple{Symbol, NTuple{3, Int}}}(undef, n)

    for i in 1:n
        ti, hi = x[i], h[i]
        if order == 1
            if ti + 2 * hi < xu_v[i]
                diag_plans[i] = (:FD, (request!(cache, i, 1), request!(cache, i, 2), 0))
            elseif ti - 2 * hi > xl_v[i]
                diag_plans[i] = (:BD, (request!(cache, i, -1), request!(cache, i, -2), 0))
            else
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                diag_plans[i] = (:ZERO, (0, 0, 0))
            end
        else # order == 2
            if (ti - hi > xl_v[i]) && (ti + hi < xu_v[i])
                diag_plans[i] = (:CD, (request!(cache, i, 1), request!(cache, i, -1), 0))
            elseif ti + 3 * hi < xu_v[i]
                diag_plans[i] = (:FD, (request!(cache, i, 1), request!(cache, i, 2), request!(cache, i, 3)))
            elseif ti - 3 * hi > xl_v[i]
                diag_plans[i] = (:BD, (request!(cache, i, -1), request!(cache, i, -2), request!(cache, i, -3)))
            else
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                diag_plans[i] = (:ZERO, (0, 0, 0))
            end
        end
    end

    # Off-diagonal plans for 1 <= j < i <= n
    # Each entry: (i, j, kind, sign, tuple_of_indices)
    off_plans = Tuple{Int, Int, Symbol, Int, Vector{Int}}[]

    for j in 1:(n - 1)
        tj, hj = x[j], h[j]
        jlb = (tj - hj) > xl_v[j]
        jub = (tj + hj) < xu_v[j]

        for i in (j + 1):n
            ti, hi = x[i], h[i]
            ilb = (ti - hi) > xl_v[i]
            iub = (ti + hi) < xu_v[i]

            if order == 1
                si = iub ? 1 : (ilb ? -1 : 0)
                sj = jub ? 1 : (jlb ? -1 : 0)
                if si != 0 && sj != 0
                    idx = [
                        request!(cache, i, si),
                        request!(cache, j, sj),
                        request!(cache, i, si, j, sj),
                    ]
                    push!(off_plans, (i, j, :O1, si * sj, idx))
                end
            else # order == 2
                i_center = ilb && iub
                j_center = jlb && jub

                if i_center && j_center
                    # CD-CD
                    idx = [
                        request!(cache, i,  1, j,  1),
                        request!(cache, i,  1, j, -1),
                        request!(cache, i, -1, j,  1),
                        request!(cache, i, -1, j, -1),
                    ]
                    push!(off_plans, (i, j, :CD_CD, 1, idx))

                elseif !i_center && !j_center
                    # One-sided in BOTH i and j (FD-FD, FD-BD, BD-FD, BD-BD)
                    si = (!ilb && (ti + 2 * hi < xu_v[i])) ? 1 :
                         (!iub && (ti - 2 * hi > xl_v[i])) ? -1 : 0
                    sj = (!jlb && (tj + 2 * hj < xu_v[j])) ? 1 :
                         (!jub && (tj - 2 * hj > xl_v[j])) ? -1 : 0

                    if si != 0 && sj != 0
                        idx = [
                            request!(cache, j, sj),           # F01
                            request!(cache, j, 2 * sj),       # F02
                            request!(cache, i, si),           # F10
                            request!(cache, i, si, j, sj),    # F11
                            request!(cache, i, si, j, 2 * sj),# F12
                            request!(cache, i, 2 * si),       # F20
                            request!(cache, i, 2 * si, j, sj),# F21
                            request!(cache, i, 2 * si, j, 2 * sj), # F22
                        ]
                        push!(off_plans, (i, j, :ONE_ONE, si * sj, idx))
                    end

                elseif !i_center && j_center
                    # One-sided in i, central in j (FD-CD or BD-CD)
                    si = (!ilb && (ti + 2 * hi < xu_v[i])) ? 1 :
                         (!iub && (ti - 2 * hi > xl_v[i])) ? -1 : 0
                    if si != 0
                        idx = [
                            request!(cache, j,  1),           # F01P
                            request!(cache, j, -1),           # F01M
                            request!(cache, i, si, j,  1),    # F11P
                            request!(cache, i, si, j, -1),    # F11M
                            request!(cache, i, 2 * si, j,  1),# F21P
                            request!(cache, i, 2 * si, j, -1),# F21M
                        ]
                        push!(off_plans, (i, j, :ONE_CD, si, idx))
                    end

                else # i_center && !j_center
                    # Central in i, one-sided in j (CD-FD or CD-BD)
                    sj = (!jlb && (tj + 2 * hj < xu_v[j])) ? 1 :
                         (!jub && (tj - 2 * hj > xl_v[j])) ? -1 : 0
                    if sj != 0
                        idx = [
                            request!(cache, i,  1),           # F01P
                            request!(cache, i, -1),           # F01M
                            request!(cache, i,  1, j, sj),    # F11P
                            request!(cache, i, -1, j, sj),    # F11M
                            request!(cache, i,  1, j, 2 * sj),# F21P
                            request!(cache, i, -1, j, 2 * sj),# F21M
                        ]
                        push!(off_plans, (i, j, :ONE_CD, sj, idx))
                    end
                end
            end
        end
    end

    # --- step 2: evaluate all unique points (parallel if appropriate backend is selected)---
    fv = evaluate_batch(f, cache.points, backend)
    f00 = fv[k00]

    # --- step 3: assemble gradient & hessian ---
    G = zeros(T, n)
    H = zeros(T, n, n)

    for i in 1:n
        kind, k = diag_plans[i]
        hi = h[i]
        if kind === :ZERO
            continue
        elseif order == 1
            f1, f2 = fv[k[1]], fv[k[2]]
            H[i, i] = (f00 - 2 * f1 + f2) / (hi^2)
            G[i] = kind === :FD ? (f1 - f00) / hi : (f00 - f1) / hi
        else # order == 2
            if kind === :CD
                fp, fm = fv[k[1]], fv[k[2]]
                H[i, i] = (fp + fm - 2 * f00) / (hi^2)
                G[i] = (fp - fm) / (2 * hi)
            else # :FD or :BD
                f1, f2, f3 = fv[k[1]], fv[k[2]], fv[k[3]]
                H[i, i] = (2 * f00 - 5 * f1 + 4 * f2 - f3) / (hi^2)
                gi = (4 * f1 - 3 * f00 - f2) / (2 * hi)
                G[i] = kind === :FD ? gi : -gi
            end
        end
    end

    for (i, j, kind, sgn, idx) in off_plans
        hi, hj = h[i], h[j]
        val = if kind === :O1
            f10, f01, f11 = fv[idx[1]], fv[idx[2]], fv[idx[3]]
            sgn * (f00 - f10 - f01 + f11) / (hi * hj)
        elseif kind === :CD_CD
            fpp, fpm, fmp, fmm = fv[idx[1]], fv[idx[2]], fv[idx[3]], fv[idx[4]]
            (fpp - fpm + fmm - fmp) / (4 * hi * hj)
        elseif kind === :ONE_ONE
            f01, f02, f10, f11, f12, f20, f21, f22 = (fv[k] for k in idx)
            sgn * (9 * f00 + 3 * f02 - 12 * f01 + 16 * f11 - 4 * f12 - 12 * f10 +
                   3 * f20 + f22 - 4 * f21) / (4 * hi * hj)
        else # :ONE_CD
            f01p, f01m, f11p, f11m, f21p, f21m = (fv[k] for k in idx)
            sgn * (4 * (f11p - f11m) - 3 * (f01p - f01m) - (f21p - f21m)) / (4 * hi * hj)
        end
        H[i, j] = val
        H[j, i] = val
    end

    return (grad = G, hess = H, noc = length(cache.points))
end