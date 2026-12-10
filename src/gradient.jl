# Adapted from Fortran PNDL (pi4u/derivatives/pndl) by Dimitris Metaxakis, by Dimitris Metaxakis, CEID-HPCLAB, University of Patras (December 2026).
# Original authors: C. Voglis, I. E. Lagaris, P. E. Hadjidoukas, et al.
# Distributed under the GNU General Public License v2.0 (see COPYING).
"""
Internal helper that records which points need to be evaluated for each
coordinate `i`, without calling `f` yet.
"""
struct GradPlan
    kind::Symbol         # :FD, :BD, :CD, or :ZERO
    h::Float64           # step size used for coordinate i
    idx::NTuple{5, Int}  # indices into the flat evaluation results array (0 = unused)
end

"""
    pndl_gradient(f, x; order=2, xl=nothing, xu=nothing, uh=nothing,
                  feps=0.0, backend=SerialBackend(), warn=false)

Computes the numerical gradient of scalar function `f(x)` using PNDL's
bound-aware finite-difference stencils of `order` ∈ {1, 2, 4}.

Returns a NamedTuple `(grad, noc)` containing the gradient vector and
the exact number of function evaluations performed.
"""
function pndl_gradient(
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
    order in (1, 2, 4) ||
        throw(ArgumentError("PNDL (IERR=1): Gradient order must be 1, 2, or 4; got $order."))

    n = length(x)
    big = T(1e300)
    xl_v = isnothing(xl) ? fill(-big, n) : xl
    xu_v = isnothing(xu) ? fill( big, n) : xu
    uh_v = isnothing(uh) ? zeros(T, n)   : uh

    feps_eff = validate_inputs(x, xl_v, xu_v, uh_v, feps)

    # Optimal step-size scaling factor CON from PNDL1F / PNDL1Q / PNDL1N
    con = if order == 1
        sqrt(feps_eff)
    elseif order == 2
        feps_eff^(one(T) / T(3))
    else # order == 4
        feps_eff^(T(0.2))
    end

    # --- first step: plan all unique points ---
    points = Vector{Vector{T}}()
    plans  = Vector{GradPlan}(undef, n)

    # Helper to lazily add the unperturbed point x only once if needed
    f0_idx = 0
    function need_f0!()
        if f0_idx == 0
            push!(points, Vector{T}(x))
            f0_idx = length(points)
        end
        return f0_idx
    end

    add_point!(i, val) = (push!(points, perturbed_copy(x, i, val)); length(points))

    # Order 1 always evaluates f(x) upfront (matches PNDL1F)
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
                plans[i] = GradPlan(:FD, hi, (f0_idx, i1, 0, 0, 0))
            elseif xm > xl_v[i]
                i1 = add_point!(i, xm)
                plans[i] = GradPlan(:BD, hi, (f0_idx, i1, 0, 0, 0))
            else
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                plans[i] = GradPlan(:ZERO, hi, (0, 0, 0, 0, 0))
            end

        elseif order == 2
            if xm > xl_v[i] && xp < xu_v[i]
                ip = add_point!(i, xp)
                im = add_point!(i, xm)
                plans[i] = GradPlan(:CD, hi, (ip, im, 0, 0, 0))
            elseif xm < xl_v[i] && (xi + 2 * hi) < xu_v[i]
                i0  = need_f0!()
                ip  = add_point!(i, xp)
                ipp = add_point!(i, xi + 2 * hi)
                plans[i] = GradPlan(:FD, hi, (i0, ip, ipp, 0, 0))
            elseif xp > xu_v[i] && (xi - 2 * hi) > xl_v[i]
                i0  = need_f0!()
                im  = add_point!(i, xm)
                imm = add_point!(i, xi - 2 * hi)
                plans[i] = GradPlan(:BD, hi, (i0, im, imm, 0, 0))
            else
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                plans[i] = GradPlan(:ZERO, hi, (0, 0, 0, 0, 0))
            end

        else # order == 4
            x2p = xi + 2 * hi
            x2m = xi - 2 * hi
            if x2m > xl_v[i] && x2p < xu_v[i]
                ip  = add_point!(i, xp)
                im  = add_point!(i, xm)
                i2p = add_point!(i, x2p)
                i2m = add_point!(i, x2m)
                plans[i] = GradPlan(:CD, hi, (ip, im, i2p, i2m, 0))
            elseif x2m < xl_v[i] && (xi + 8 * hi) < xu_v[i]
                i0  = need_f0!()
                ip  = add_point!(i, xp)
                i2p = add_point!(i, x2p)
                i4p = add_point!(i, xi + 4 * hi)
                i8p = add_point!(i, xi + 8 * hi)
                plans[i] = GradPlan(:FD, hi, (i0, ip, i2p, i4p, i8p))
            elseif x2p > xu_v[i] && (xi - 8 * hi) > xl_v[i]
                i0  = need_f0!()
                im  = add_point!(i, xm)
                i2m = add_point!(i, x2m)
                i4m = add_point!(i, xi - 4 * hi)
                i8m = add_point!(i, xi - 8 * hi)
                plans[i] = GradPlan(:BD, hi, (i0, im, i2m, i4m, i8m))
            else
                warn && @warn "PNDL: Variable $i is confined in a very small interval. Setting derivative to zero."
                plans[i] = GradPlan(:ZERO, hi, (0, 0, 0, 0, 0))
            end
        end
    end

    # --- step 2: evaluate all unique points (parallel if appropriate backend is selected) ---
    fv = evaluate_batch(f, points, backend)

    # --- step 3: assemble gradient ---
    g = zeros(T, n)
    for i in 1:n
        p = plans[i]
        hi = T(p.h)
        k = p.idx

        if p.kind === :ZERO
            g[i] = zero(T)
        elseif order == 1
            f0, f1 = fv[k[1]], fv[k[2]]
            g[i] = p.kind === :FD ? (f1 - f0) / hi : (f0 - f1) / hi
        elseif order == 2
            if p.kind === :CD
                g[i] = (fv[k[1]] - fv[k[2]]) / (2 * hi)
            elseif p.kind === :FD
                f0, fp, fpp = fv[k[1]], fv[k[2]], fv[k[3]]
                g[i] = (4 * fp - 3 * f0 - fpp) / (2 * hi)
            else # :BD
                f0, fm, fmm = fv[k[1]], fv[k[2]], fv[k[3]]
                g[i] = -(4 * fm - 3 * f0 - fmm) / (2 * hi)
            end
        else # order == 4
            if p.kind === :CD
                fp, fm, f2p, f2m = fv[k[1]], fv[k[2]], fv[k[3]], fv[k[4]]
                g[i] = (8 * (fp - fm) - (f2p - f2m)) / (12 * hi)
            elseif p.kind === :FD
                f0, fp, f2p, f4p, f8p = fv[k[1]], fv[k[2]], fv[k[3]], fv[k[4]], fv[k[5]]
                g[i] = (512 * (fp - f0) - 224 * (f2p - f0) + 28 * (f4p - f0) - (f8p - f0)) / (168 * hi)
            else # :BD
                f0, fm, f2m, f4m, f8m = fv[k[1]], fv[k[2]], fv[k[3]], fv[k[4]], fv[k[5]]
                g[i] = (-512 * (fm - f0) + 224 * (f2m - f0) - 28 * (f4m - f0) + (f8m - f0)) / (168 * hi)
            end
        end
    end

    return (grad = g, noc = length(points))
end