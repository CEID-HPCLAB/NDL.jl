# Adapted from Fortran PNDL (pi4u/derivatives/pndl) by Dimitris Metaxakis, CEID-HPCLAB, University of Patras (December 2026).
# Original authors: C. Voglis, I. E. Lagaris, P. E. Hadjidoukas, et al.
# Distributed under the GNU General Public License v2.0 (see COPYING).
struct JacColPlan
    kind::Symbol         # :FD, :BD, :CD, or :ZERO
    h::Float64
    idx::NTuple{3, Int}  # indices into batch results (0 = unused)
end

"""
    pndl_jacobian(rsd, x; order=2, xl=nothing, xu=nothing, uh=nothing,
                  feps=0.0, backend=SerialBackend(), warn=false)

Computes the M×N Jacobian matrix J[k, i] = ∂R_k / ∂x_i of a vector-valued
function `rsd(x) -> AbstractVector` using PNDL's stencils (with appropriate boundary handling)
of `order` ∈ {1, 2}.

Returns `(jac, noc, active)` where `active[i]` is `false` if variable `i`
was confined in too small an interval (used when symmetrizing Hessians).
"""
function pndl_jacobian(
    rsd,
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
        throw(ArgumentError("PNDL (IERR=1): Jacobian order must be 1 or 2; got $order."))

    n = length(x)
    big = T(1e300)
    xl_v = isnothing(xl) ? fill(-big, n) : xl
    xu_v = isnothing(xu) ? fill( big, n) : xu
    uh_v = isnothing(uh) ? zeros(T, n)   : uh

    feps_eff = validate_inputs(x, xl_v, xu_v, uh_v, feps)
    con = order == 1 ? sqrt(feps_eff) : feps_eff^(one(T) / T(3))

    # --- step 1: plan all evaluation points ---
    points = Vector{Vector{T}}()
    plans  = Vector{JacColPlan}(undef, n)
    active = trues(n)

    f0_idx = 0
    function need_f0!()
        if f0_idx == 0
            push!(points, Vector{T}(x))
            f0_idx = length(points)
        end
        return f0_idx
    end
    add_point!(i, val) = (push!(points, perturbed_copy(x, i, val)); length(points))

    if order == 1
        need_f0!()
    end

    for i in 1:n
        xi = x[i]
        hi = compute_step(xi, uh_v[i], con)
        xp = xi + hi
        xm = xi - hi

        if order == 1
            if xp < xu_v[i]
                i1 = add_point!(i, xp)
                plans[i] = JacColPlan(:FD, hi, (f0_idx, i1, 0))
            elseif xm > xl_v[i]
                i1 = add_point!(i, xm)
                plans[i] = JacColPlan(:BD, hi, (f0_idx, i1, 0))
            else
                active[i] = false
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                plans[i] = JacColPlan(:ZERO, hi, (0, 0, 0))
            end
        else # order == 2
            if xm > xl_v[i] && xp < xu_v[i]
                ip = add_point!(i, xp)
                im = add_point!(i, xm)
                plans[i] = JacColPlan(:CD, hi, (ip, im, 0))
            elseif xm < xl_v[i] && (xi + 2 * hi) < xu_v[i]
                i0  = need_f0!()
                ip  = add_point!(i, xp)
                ipp = add_point!(i, xi + 2 * hi)
                plans[i] = JacColPlan(:FD, hi, (i0, ip, ipp))
            elseif xp > xu_v[i] && (xi - 2 * hi) > xl_v[i]
                i0  = need_f0!()
                im  = add_point!(i, xm)
                imm = add_point!(i, xi - 2 * hi)
                plans[i] = JacColPlan(:BD, hi, (i0, im, imm))
            else
                active[i] = false
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                plans[i] = JacColPlan(:ZERO, hi, (0, 0, 0))
            end
        end
    end

    # --- step 2: evaluate batch (parallel if appropriate backend is selected) ---
    # Edge case: if every variable was confined, evaluate once to learn output length M
    if isempty(points)
        m = length(rsd(Vector{T}(x)))
        return (jac = zeros(T, m, n), noc = 0, active = active)
    end
    rv = evaluate_batch(rsd, points, backend)
    m = length(rv[1])

    # --- step 3: assemble jacobians ---
    J = zeros(T, m, n)
    for i in 1:n
        p = plans[i]
        hi = T(p.h)
        k = p.idx

        if p.kind === :ZERO
            continue
        elseif order == 1
            r0, r1 = rv[k[1]], rv[k[2]]
            if p.kind === :FD
                @. J[:, i] = (r1 - r0) / hi
            else
                @. J[:, i] = (r0 - r1) / hi
            end
        else # order == 2
            two_hi = 2 * hi
            if p.kind === :CD
                rp, rm = rv[k[1]], rv[k[2]]
                @. J[:, i] = (rp - rm) / two_hi
            elseif p.kind === :FD
                r0, rp, rpp = rv[k[1]], rv[k[2]], rv[k[3]]
                @. J[:, i] = (4 * rp - 3 * r0 - rpp) / two_hi
            else # :BD
                r0, rm, rmm = rv[k[1]], rv[k[2]], rv[k[3]]
                @. J[:, i] = (-4 * rm + 3 * r0 + rmm) / two_hi
            end
        end
    end

    return (jac = J, noc = length(points), active = active)
end