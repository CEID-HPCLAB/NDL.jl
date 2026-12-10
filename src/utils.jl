# Adapted from Fortran PNDL (pi4u/derivatives/pndl) by Dimitris Metaxakis, CEID-HPCLAB, University of Patras (December 2026).
# Original authors: C. Voglis, I. E. Lagaris, P. E. Hadjidoukas, et al.
# Distributed under the GNU General Public License v2.0 (see COPYING).
"""
    pndl_machine_eps(::Type{T}=Float64)

According to Fortran's PNDLACC: finds the smallest power of 10 such that
1 + ε != 1 and 1 - ε != 1 (returns 1e-15 for Float64).
"""
function pndl_machine_eps(::Type{T}=Float64) where {T<:AbstractFloat}
    ten = T(10)
    one_t = one(T)
    for i in 1:1000
        comacc = ten^(-i)
        if (one_t + comacc == one_t) || (one_t - comacc == one_t)
            return ten^(-i + 1)
        end
    end
    error("PNDL: Cannot determine machine accuracy for type $T.")
end

"""
    validate_inputs(x, xl, xu, uh, feps) -> resolved_feps

Similar to Fortran's PNDLARG. Checks that bounds are valid, x lies strictly
inside (xl, xu), and resolves feps == 0 to pndl_machine_eps.
"""
function validate_inputs(
    x::AbstractVector{T},
    xl::AbstractVector{T},
    xu::AbstractVector{T},
    uh::AbstractVector{T},
    feps::T,
) where {T<:AbstractFloat}
    n = length(x)
    n >= 1 || throw(ArgumentError("PNDL (IERR=2): N must be >= 1, got $n."))
    length(xl) == n && length(xu) == n && length(uh) == n ||
        throw(DimensionMismatch("x, xl, xu, and uh must all have length $n."))

    for i in 1:n
        xu[i] < xl[i] &&
            throw(ArgumentError("PNDL (IERR=3): Upper bound xu[$i] < lower bound xl[$i]."))
        (x[i] <= xl[i] || x[i] >= xu[i]) &&
            throw(ArgumentError("PNDL (IERR=4): Variable x[$i]=$(x[i]) is not strictly inside ($(xl[i]), $(xu[i]))."))
    end

    (feps < zero(T) || feps > one(T)) &&
        throw(ArgumentError("PNDL (IERR=5): feps must be in [0, 1], got $feps."))

    return feps == zero(T) ? pndl_machine_eps(T) : feps
end

"""
    compute_step(xi, uhi, con)

Uses PNDL's original per-coordinate step size. It applies the user-specified step `uhi` if nonzero,
otherwise `con * max(abs(xi), 1.0)`.
"""
@inline function compute_step(xi::T, uhi::T, con::T) where {T<:AbstractFloat}
    return uhi == zero(T) ? con * max(abs(xi), one(T)) : uhi
end

"""
    perturbed_copy(x, i, val)

Creates a fresh copy of `x` with `x[i] = val` (safe for parallel tasks).
"""
function perturbed_copy(x::AbstractVector{T}, i::Int, val::T) where {T<:AbstractFloat}
    xx = Vector{T}(x)
    xx[i] = val
    return xx
end