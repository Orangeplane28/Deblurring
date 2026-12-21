"""
    HyperLaplacian(; λ, β0=1, β_rate=2√2, β_max=256, boundary=:replicate)

Non-blind deconvolution with a hyper-Laplacian gradient prior (Krishnan and Fergus, 2009).
Each channel minimises

    λ/2 ‖k * x - y‖² + Σ |∇x|^(2/3)

by half-quadratic splitting: an auxiliary gradient `w` is tied to `∇x` by the penalty
`β/2 ‖w - ∇x‖²`, and `β` grows from `β0` by the factor `β_rate` while it is below `β_max`.
The result is clamped to values from 0 to 1.

The weight `λ` is on the data term, so larger values smooth less. The exponent is fixed at
2/3, for which the `w` step has a closed form.

The image step works on a periodic image. With `boundary=:replicate`, the image is extended
and its borders are blended first, which avoids most of the ringing in photographs. Use
`boundary=:periodic` only for images that really wrap around.

# Fields
- `λ::Float64`: weight of the data term. The paper uses values in the thousands.
- `β0::Float64`: first penalty weight.
- `β_rate::Float64`: growth factor of the penalty weight, greater than 1.
- `β_max::Float64`: the iteration stops when the penalty weight reaches this value.
- `boundary::Symbol`: `:replicate` or `:periodic`.

# Example

    x = deblur(HyperLaplacian(; λ=2000), y, k)
"""
struct HyperLaplacian <: NonBlindMethod
    λ::Float64
    β0::Float64
    β_rate::Float64
    β_max::Float64
    boundary::Symbol

    function HyperLaplacian(;
        λ::Real,
        β0::Real=1.0,
        β_rate::Real=2 * sqrt(2),
        β_max::Real=256.0,
        boundary::Symbol=:replicate,
    )
        (isfinite(λ) && λ > 0) || throw(ArgumentError("λ must be positive"))
        β0 > 0 || throw(ArgumentError("β0 must be positive"))
        β_rate > 1 || throw(ArgumentError("β_rate must be greater than 1"))
        (isfinite(β_max) && β_max > β0) ||
            throw(ArgumentError("β_max must be greater than β0"))
        _check_boundary(boundary)
        return new(λ, β0, β_rate, β_max, boundary)
    end
end

struct HyperLaplacianRecipe{E<:Extension,M<:AbstractMatrix,C<:AbstractMatrix} <:
       DeblurRecipe
    method::HyperLaplacian
    extension::E
    blur::C            # K
    blur_adjoint::C    # conj(K)
    blur_power::M      # |K|²
    gradient_power::M  # |Dx|² + |Dy|²
end

function complete_deblur(
    method::HyperLaplacian, y::AbstractArray{<:Real}, k::AbstractMatrix{<:Real}
)
    _check_image(y)
    image_size = _image_size(y)
    kernel = _prepare_kernel(Float64, k, image_size)
    extension = _make_extension(Float64, method.boundary, image_size, size(kernel))
    extended_size = _extended_size(extension)
    K = fft(_center_kernel(kernel, extended_size))

    impulse = zeros(extended_size)
    impulse[1, 1] = 1.0
    gradient_power = zeros(extended_size)
    for dim in 1:2
        gradient_power .+= abs2.(fft(_periodic_difference(impulse, dim)))
    end
    T = _working_type(y)
    return HyperLaplacianRecipe(
        method,
        _move_extension(_convert_extension(T, extension), y),
        _copy_like(y, Complex{T}, K),
        _copy_like(y, Complex{T}, conj.(K)),
        _copy_like(y, T, abs2.(K)),
        _copy_like(y, T, gradient_power),
    )
end

function deblur!(
    x::AbstractArray{<:Real}, recipe::HyperLaplacianRecipe, y::AbstractArray{<:Real}
)
    _check_image(y)
    _check_output(x, y, recipe.extension.image_size)
    interior = _image_indices(recipe.extension)
    for (x_channel, y_channel) in zip(_channels(x), _channels(y))
        restored = _hyper_laplacian_channel(
            recipe, _extend(recipe.extension, y_channel, recipe.blur)
        )
        x_channel .= clamp.(view(restored, interior...), 0, 1)
    end
    return x
end

function _hyper_laplacian_channel(
    recipe::HyperLaplacianRecipe, y::AbstractMatrix{T}
) where {T}
    (; method, blur_adjoint, blur_power, gradient_power) = recipe
    data_term = blur_adjoint .* fft(y)
    x = y
    β = method.β0
    while β < method.β_max
        wx = T.(_shrink_gradient.(Float64.(_periodic_difference(x, 2)), β))
        wy = T.(_shrink_gradient.(Float64.(_periodic_difference(x, 1)), β))
        prior_term = fft(
            _periodic_difference_adjoint(wx, 2) .+ _periodic_difference_adjoint(wy, 1)
        )
        ratio = T(β / method.λ)
        x = real.(
            ifft(
                (data_term .+ ratio .* prior_term) ./
                (blur_power .+ ratio .* gradient_power),
            ),
        )
        β *= method.β_rate
    end
    return x
end

_unit_shift(dim::Int, step::Int) = ntuple(i -> i == dim ? step : 0, 2)

# Dx[i] = x[i+1] - x[i] along `dim`, with periodic boundaries.
function _periodic_difference(x::AbstractMatrix, dim::Int)
    return circshift(x, _unit_shift(dim, -1)) .- x
end

# The transpose: Dᵀw[i] = w[i-1] - w[i].
function _periodic_difference_adjoint(w::AbstractMatrix, dim::Int)
    return circshift(w, _unit_shift(dim, 1)) .- w
end

# Minimise |w|^(2/3) + β/2 (w - v)² over w (Algorithm 3 of the paper).
#
# For w ≠ 0 the stationary points satisfy a quartic. The minimiser is its largest real root
# between v/2 and v in magnitude, or 0 when there is none.
function _shrink_gradient(v::Float64, β::Float64)
    ϵ = 1e-6
    m = 8 / (27 * β^3)
    t1 = -9 / 8 * v^2
    t2 = v^3 / 4
    t3 = -1 / 8 * m * v^2
    t4 = -t3 / 2 + sqrt(complex(-m^3 / 27 + m^2 * v^4 / 256))
    t5 = t4^(1 / 3)
    t6 = 2 * (-5 / 18 * t1 + t5 + m / (3 * (abs(t5) < ϵ ? complex(ϵ) : t5)))
    t7 = sqrt(t1 / 3 + t6)
    inner_plus = sqrt(-(t1 + t6 + t2 / t7))
    inner_minus = sqrt(-(t1 + t6 - t2 / t7))

    w = 0.0
    for root in (
        3v / 4 + (t7 + inner_plus) / 2,
        3v / 4 + (t7 - inner_plus) / 2,
        3v / 4 + (-t7 + inner_minus) / 2,
        3v / 4 + (-t7 - inner_minus) / 2,
    )
        candidate = real(root) * sign(v)
        if abs(imag(root)) < ϵ && abs(v) / 2 < candidate < abs(v)
            w = max(w, candidate)
        end
    end
    return w * sign(v)
end
