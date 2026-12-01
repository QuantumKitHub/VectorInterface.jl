"""
    SplitRange(start, step, stop, innerlength, outerlength1, outerlength)

Convenience struct to help split the work among the available threads for
various kernels. Can be iterated over to generate sub-ranges to hand to each
thread to work on. See also [`splitrange`](@ref).
"""
struct SplitRange
    start::Int
    step::Int
    stop::Int
    innerlength::Int
    outerlength1::Int
    outerlength::Int
end

"""
    splitrange(r::OrdinalRange, n::Integer)

Create a [`SplitRange`](@ref) for partitioning work among threads by
splitting the range `r` into `n` chunks. Usually, `n` is the number of
Julia thraeds.
"""
function splitrange(r::OrdinalRange, n::Integer)
    start = first(r)
    stp = step(r)
    stop = last(r)
    l = length(r)
    innerlength = div(l, n)
    outerlength1 = l - n * innerlength
    outerlength = n
    return SplitRange(start, stp, stop, innerlength, outerlength1, outerlength)
end
function Base.iterate(r::SplitRange, i = 1)
    step = r.step
    if i <= r.outerlength1
        offset = (i - 1) * (r.innerlength + 1) * step
        start = r.start + offset
        stop = start + step * r.innerlength
        return StepRange(start, step, stop), i + 1
    elseif i <= r.outerlength
        offset = (r.outerlength1 + (i - 1) * r.innerlength) * step
        start = r.start + offset
        stop = start + step * (r.innerlength - 1)
        return StepRange(start, step, stop), i + 1
    else
        return nothing
    end
end
Base.length(r::SplitRange) = r.outerlength
