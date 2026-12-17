"""
    Wiener(nsr)
    Wiener(; nsr)

Non-blind Wiener deconvolution. Each channel is filtered in the frequency domain,

    X̂ = conj(K) Y / (|K|² + nsr),

and the result is clamped to values from 0 to 1.

The filter assumes that the image is periodic. Images that differ at opposite borders show
ringing there when `nsr` is small.

# Fields
- `nsr::Float64`: noise-to-signal ratio, greater than 0. Larger values smooth more.

# Example

    x = deblur(Wiener(1e-2), y, k)
"""
struct Wiener <: NonBlindMethod
    nsr::Float64

    function Wiener(nsr::Real)
        (isfinite(nsr) && nsr > 0) || throw(ArgumentError("nsr must be positive"))
        return new(nsr)
    end
end

Wiener(; nsr::Real) = Wiener(nsr)

struct WienerRecipe{T<:Real} <: DeblurRecipe
    filter::Matrix{Complex{T}}
end

function complete_deblur(
    method::Wiener, y::AbstractArray{<:Real}, k::AbstractMatrix{<:Real}
)
    _check_image(y)
    T = float(eltype(y))
    image_size = _image_size(y)
    K = fft(_center_kernel(_prepare_kernel(T, k, image_size), image_size))
    return WienerRecipe(conj.(K) ./ (abs2.(K) .+ T(method.nsr)))
end

function deblur!(
    x::AbstractArray{<:Real}, recipe::WienerRecipe{T}, y::AbstractArray{<:Real}
) where {T}
    _check_image(y)
    _check_output(x, y, size(recipe.filter))
    for (x_channel, y_channel) in zip(_channels(x), _channels(y))
        restored = ifft(recipe.filter .* fft(T.(y_channel)))
        x_channel .= clamp.(real.(restored), zero(T), one(T))
    end
    return x
end
