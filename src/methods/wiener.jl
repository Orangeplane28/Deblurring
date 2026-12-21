"""
    Wiener(nsr; boundary=:replicate)
    Wiener(; nsr, boundary=:replicate)

Non-blind Wiener deconvolution. Each channel is filtered in the frequency domain,

    X̂ = conj(K) Y / (|K|² + nsr),

and the result is clamped to values from 0 to 1.

The filter works on a periodic image. With `boundary=:replicate`, the image is extended and
its borders are blended first, which avoids most of the ringing in photographs. Use
`boundary=:periodic` only for images that really wrap around.

# Fields
- `nsr::Float64`: noise-to-signal ratio, greater than 0. Larger values smooth more.
- `boundary::Symbol`: `:replicate` or `:periodic`.

# Example

    x = deblur(Wiener(1e-2), y, k)
"""
struct Wiener <: NonBlindMethod
    nsr::Float64
    boundary::Symbol

    function Wiener(nsr::Real; boundary::Symbol=:replicate)
        (isfinite(nsr) && nsr > 0) || throw(ArgumentError("nsr must be positive"))
        _check_boundary(boundary)
        return new(nsr, boundary)
    end
end

Wiener(; nsr::Real, boundary::Symbol=:replicate) = Wiener(nsr; boundary)

struct WienerRecipe{E<:Extension,C<:AbstractMatrix} <: DeblurRecipe
    extension::E
    blur::C
    filter::C
end

function complete_deblur(
    method::Wiener, y::AbstractArray{<:Real}, k::AbstractMatrix{<:Real}
)
    _check_image(y)
    T = float(eltype(y))
    image_size = _image_size(y)
    kernel = _prepare_kernel(T, k, image_size)
    extension = _make_extension(T, method.boundary, image_size, size(kernel))
    K = fft(_center_kernel(kernel, _extended_size(extension)))
    filter = conj.(K) ./ (abs2.(K) .+ T(method.nsr))
    return WienerRecipe(
        _move_extension(extension, y),
        _copy_like(y, Complex{T}, K),
        _copy_like(y, Complex{T}, filter),
    )
end

function deblur!(x::AbstractArray{<:Real}, recipe::WienerRecipe, y::AbstractArray{<:Real})
    _check_image(y)
    _check_output(x, y, recipe.extension.image_size)
    interior = _image_indices(recipe.extension)
    for (x_channel, y_channel) in zip(_channels(x), _channels(y))
        extended = _extend(recipe.extension, y_channel, recipe.blur)
        restored = real.(ifft(recipe.filter .* fft(extended)))
        x_channel .= clamp.(view(restored, interior...), 0, 1)
    end
    return x
end
