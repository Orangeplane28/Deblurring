"""
    to_linear(y; gamma=2.2)

Undo the gamma encoding of an image: `y .^ gamma`. Values must not be negative.

Blur happens in linear light, before a camera or an image file applies the gamma. Most
image files are gamma encoded, so convert them before deblurring and convert the result
back with [`from_linear`](@ref).

# Example

    x = from_linear(deblur(Wiener(1e-2), to_linear(y), k))
"""
to_linear(y::AbstractArray{<:Real}; gamma::Real=2.2) = _power(y, gamma, gamma)

"""
    from_linear(x; gamma=2.2)

Apply a gamma encoding: `x .^ (1 / gamma)`. This is the inverse of [`to_linear`](@ref).
"""
from_linear(x::AbstractArray{<:Real}; gamma::Real=2.2) = _power(x, 1 / gamma, gamma)

function _power(x::AbstractArray{<:Real}, exponent::Real, gamma::Real)
    (isfinite(gamma) && gamma > 0) || throw(ArgumentError("gamma must be positive"))
    all(>=(0), x) || throw(ArgumentError("image values must not be negative"))
    T = float(eltype(x))
    return T.(x) .^ T(exponent)
end
