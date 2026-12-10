# Copyright (c) 2026 Dimitris Metaxakis, CEID-HPCLAB, University of Patras.
# Distributed under the GNU General Public License v2.0 (see COPYING).

abstract type AbstractBackend end

"""Run all function evaluations sequentially on one core (for debugging purposes)."""
struct SerialBackend <: AbstractBackend end

"""Run evaluations across local CPU threads using Julia's built-in Threads."""
struct ThreadsBackend <: AbstractBackend end

"""
    TorcaliaBackend(; chunksize=nothing, max_in_flight=0, priority=nothing)

Run evaluations across shared and distributed memory using Torcalia.jl.
- `chunksize`: if set (e.g. 4), groups points into chunks using `Torcalia.map`.
- `max_in_flight`: if > 0, limits concurrent tasks per wave (PNDL v2.0 throttling).
- `priority`: optional `Torcalia.TaskPriority` level (defaults to `low`).
"""
Base.@kwdef struct TorcaliaBackend <: AbstractBackend
    chunksize::Union{Int, Nothing} = nothing
    max_in_flight::Int = 0
    priority::Any = nothing
end

function evaluate_batch(f, points::Vector{Vector{T}}, ::SerialBackend) where {T}
    return [f(p) for p in points]
end

function evaluate_batch(f, points::Vector{Vector{T}}, ::ThreadsBackend) where {T}
    isempty(points) && return Any[]
    tasks = [Threads.@spawn f(p) for p in points]
    return fetch.(tasks)
end

function _torcalia_run_wave(f, wave::AbstractVector, b::TorcaliaBackend)
    prio = isnothing(b.priority) ? Torcalia.TaskPriority.low : b.priority
    if !isnothing(b.chunksize)
        return Torcalia.map(f, wave; chunksize = b.chunksize, priority = prio)
    else
        tasks = [Torcalia.submit(f, p; priority = prio) for p in wave]
        Torcalia.wait(tasks)
        return [Torcalia.result(t) for t in tasks]
    end
end

function evaluate_batch(f, points::Vector{Vector{T}}, b::TorcaliaBackend) where {T}
    isempty(points) && return Any[]
    if b.max_in_flight > 0 && length(points) > b.max_in_flight
        results = Any[]
        sizehint!(results, length(points))
        for wave in Iterators.partition(points, b.max_in_flight)
            append!(results, _torcalia_run_wave(f, collect(wave), b))
        end
        return results
    end
    return _torcalia_run_wave(f, points, b)
end