"""
    PAM(; kernel_size, λ0=0.02, λmin=0.0006, ϵ_x=0.2, ϵ_k=4.6e-5, stop=0,
        max_coarse=150, max_fine=300)

Blind deconvolution by projected alternating minimisation (Perrone and Favaro, 2014), with
the vectorial total variation of Blomgren and Chan (1998) as image prior `J`:

    min ½ ‖k * x - y‖² + λ J(x)   subject to k ≥ 0, Σk = 1.

Each iteration takes a gradient step in `x`, a gradient step in `k`, and projects `k` back
onto the constraints. `λ` falls by 1% per iteration from `λ0` to `λmin`. The problem is
solved on a pyramid from coarse to fine, and `λ` restarts at `λ0` on every level. The
kernel starts uniform.

The blur is modelled without boundary assumptions: `x` is estimated on a larger area than
`y` and cropped at the end. The prior acts only on the area covered by `y`. The kernel is
updated from the first channel only.

The defaults were chosen on images of 256×256 pixels. `ϵ_k` should fall in proportion to
the number of pixels. The method is not reliable on every image.

# Fields
- `kernel_size::Dims{2}`: size of the estimated kernel, odd and at least 3.
- `λ0::Float64`, `λmin::Float64`: first and last weight of the prior.
- `ϵ_x::Float64`, `ϵ_k::Float64`: step sizes for the image and the kernel.
- `stop::Float64`: stop a level when the residual relative to `y` falls to this value.
- `max_coarse::Int`, `max_fine::Int`: iteration limits on the coarse levels and on the
  finest level.

# Example

    x, k = deblur(PAM(; kernel_size=(15, 15)), y)
"""
struct PAM <: BlindMethod
    kernel_size::Dims{2}
    λ0::Float64
    λmin::Float64
    ϵ_x::Float64
    ϵ_k::Float64
    stop::Float64
    max_coarse::Int
    max_fine::Int

    function PAM(;
        kernel_size::Dims{2},
        λ0::Real=0.02,
        λmin::Real=0.0006,
        ϵ_x::Real=0.2,
        ϵ_k::Real=4.6e-5,
        stop::Real=0,
        max_coarse::Integer=150,
        max_fine::Integer=300,
    )
        all(n -> isodd(n) && n >= 3, kernel_size) ||
            throw(ArgumentError("kernel side lengths must be odd and at least 3"))
        0 <= λmin <= λ0 || throw(ArgumentError("expected 0 ≤ λmin ≤ λ0"))
        (ϵ_x > 0 && ϵ_k > 0) || throw(ArgumentError("step sizes must be positive"))
        stop >= 0 || throw(ArgumentError("stop must be nonnegative"))
        min(max_coarse, max_fine) >= 0 ||
            throw(ArgumentError("iteration limits must be nonnegative"))
        return new(kernel_size, λ0, λmin, ϵ_x, ϵ_k, stop, max_coarse, max_fine)
    end
end

struct PAMChannelBuffers
    residual::Matrix{Float64}  # k * x - y
    gradient_x::Matrix{Float64}
    gradient_y::Matrix{Float64}
    divergence::Matrix{Float64}
end

# Transforms and buffers for one pyramid level. Convolutions are computed in the frequency
# domain on arrays at least as large as `x`. Only pixels that need no values from outside
# `x` are used, so the periodicity of the transform has no effect.
struct PAMLevel{F,B}
    channels::Vector{PAMChannelBuffers}
    magnitude::Matrix{Float64}
    image_gradient::Matrix{Float64}
    kernel_gradient::Matrix{Float64}
    padded::Matrix{Float64}
    kernel_hat::Matrix{ComplexF64}
    image_hat::Matrix{ComplexF64}
    product::Matrix{ComplexF64}
    forward::F
    backward::B
end

function PAMLevel(n_channels::Int, image_size::Dims{2}, kernel_size::Dims{2})
    channels = map(1:n_channels) do _
        PAMChannelBuffers(ntuple(_ -> zeros(image_size), 4)...)
    end
    x_size = image_size .+ kernel_size .- 1
    padded = zeros(map(n -> nextprod((2, 3, 5, 7), n), x_size))
    forward = plan_rfft(padded)
    product = forward * padded
    return PAMLevel(
        channels,
        zeros(image_size),
        zeros(x_size),
        zeros(kernel_size),
        padded,
        similar(product),
        similar(product),
        product,
        forward,
        plan_irfft(product, size(padded, 1)),
    )
end

"""
    PAMRecipe <: DeblurRecipe

Working data of [`PAM`](@ref).

# Fields
- `kernel::Matrix{Float64}`: the estimated kernel after `deblur!`.
- `iterations::Vector{Int}`: iterations used on each level, coarse to fine.
- `residuals::Vector{Float64}`: last relative residual on each level.
"""
struct PAMRecipe <: DeblurRecipe
    method::PAM
    image_sizes::Vector{Dims{2}}
    kernel_sizes::Vector{Dims{2}}
    levels::Vector{PAMLevel}
    kernel::Matrix{Float64}
    iterations::Vector{Int}
    residuals::Vector{Float64}
end

function complete_deblur(method::PAM, y::AbstractArray{<:Real})
    _check_image(y)
    image_size = _image_size(y)
    _check_kernel_size(method.kernel_size, image_size)
    image_sizes, kernel_sizes = _pyramid_sizes(image_size, method.kernel_size)
    n_channels = length(_channels(y))
    levels = [
        PAMLevel(n_channels, sizes...) for sizes in zip(image_sizes, kernel_sizes)
    ]
    return PAMRecipe(
        method,
        image_sizes,
        kernel_sizes,
        levels,
        zeros(method.kernel_size),
        zeros(Int, length(levels)),
        zeros(length(levels)),
    )
end

function deblur!(x::AbstractArray{<:Real}, recipe::PAMRecipe, y::AbstractArray{<:Real})
    _check_image(y)
    _check_output(x, y, last(recipe.image_sizes))
    length(_channels(y)) == length(first(recipe.levels).channels) ||
        throw(DimensionMismatch("recipe is for a different number of channels"))
    method = recipe.method
    pyramid = _image_pyramid([Float64.(c) for c in _channels(y)], recipe.image_sizes)
    n_levels = length(pyramid)

    k = fill(1 / 9, 3, 3)
    estimate = Matrix{Float64}[]
    for (i, y_level) in enumerate(pyramid)
        kernel_size = recipe.kernel_sizes[i]
        if size(k) != kernel_size
            k = max.(imresize(k, kernel_size), 1e-8)
            k ./= sum(k)
        end
        estimate = if i == 1
            _initial_estimate(y_level, kernel_size)
        else
            [imresize(c, recipe.image_sizes[i] .+ kernel_size .- 1) for c in estimate]
        end
        scale = recipe.image_sizes[i][1] / recipe.image_sizes[end][1]
        max_iterations = i == n_levels ? method.max_fine : method.max_coarse
        ϵ_k = method.ϵ_k / scale^2
        recipe.iterations[i], recipe.residuals[i] = _solve_level!(
            estimate, k, recipe.levels[i], y_level, method, ϵ_k, max_iterations
        )
    end

    copyto!(recipe.kernel, k)
    interior = _interior(_image_size(y), size(k))
    for (x_channel, channel) in zip(_channels(x), estimate)
        x_channel .= view(channel, interior...)
    end
    return x
end

# Image and kernel sizes from coarse to fine. Sizes are halved until the kernel would be
# smaller than 3 or the image smaller than 16.
function _pyramid_sizes(image_size::Dims{2}, kernel_size::Dims{2})
    image_sizes = [image_size]
    while true
        next = image_sizes[end] .÷ 2
        scale = next[1] / image_size[1]
        if minimum(kernel_size) * scale < 3 || minimum(next) < 16
            break
        end
        push!(image_sizes, next)
    end
    reverse!(image_sizes)
    kernel_sizes = map(image_sizes) do level_size
        scale = level_size[1] / image_size[1]
        map(n -> _next_odd(max(3, round(Int, n * scale))), kernel_size)
    end
    return image_sizes, kernel_sizes
end

_next_odd(n::Int) = isodd(n) ? n : n + 1

# Blurred channels at each size, coarse to fine. Each level is resized from the finer one.
function _image_pyramid(y::Vector{Matrix{Float64}}, image_sizes::Vector{Dims{2}})
    pyramid = [y]
    for level_size in Iterators.drop(Iterators.reverse(image_sizes), 1)
        push!(pyramid, [imresize(channel, level_size) for channel in pyramid[end]])
    end
    return reverse!(pyramid)
end

# Replicate the borders of each channel and smooth it slightly. The first channel gets 20
# smoothing iterations and the others 50, as in the version that produced the stored
# results.
function _initial_estimate(y::Vector{Matrix{Float64}}, kernel_size::Dims{2})
    return map(enumerate(y)) do (i, channel)
        padded = collect(padarray(channel, Pad(:replicate, kernel_size .÷ 2)))
        Float64.(solve_ROF_PD(no_offset_view(padded), 0.01, i == 1 ? 20 : 50))
    end
end

# Indices of `x` covered by the blurred image.
function _interior(image_size::Dims{2}, kernel_size::Dims{2})
    return map((n, p) -> (p + 1):(p + n), image_size, kernel_size .÷ 2)
end

# Run PAM on one level, updating the channels `x` and the kernel `k` in place. Return the
# number of iterations and the last relative residual.
function _solve_level!(
    x::Vector{Matrix{Float64}},
    k::Matrix{Float64},
    level::PAMLevel,
    y::Vector{Matrix{Float64}},
    method::PAM,
    ϵ_k::Float64,
    max_iterations::Int,
)
    interior = _interior(size(y[1]), size(k))
    x_interior = [view(channel, interior...) for channel in x]
    norm_y = sum(norm, y)
    λ = method.λ0
    residual = Inf
    iteration = 0

    while residual > method.stop && iteration < max_iterations
        previous_residual = residual

        _transform!(level.kernel_hat, level, k)
        for (buffers, x_c, y_c) in zip(level.channels, x, y)
            _transform!(level.image_hat, level, x_c)
            _residual!(buffers.residual, level, y_c)
        end
        residual = sum(buffers -> norm(buffers.residual), level.channels) / norm_y
        _vectorial_tv!(level, x_interior)

        for (buffers, x_c, x_c_interior) in zip(level.channels, x, x_interior)
            x_c .-= method.ϵ_x .* _image_gradient!(level, buffers.residual)
            x_c_interior .+= method.ϵ_x .* λ .* buffers.divergence
            clamp!(x_c, 0.0, 1.0)
        end

        first_residual = level.channels[1].residual
        _transform!(level.image_hat, level, x[1])
        _residual!(first_residual, level, y[1])
        k .-= ϵ_k .* _kernel_gradient!(level, first_residual)
        clamp!(k, 1e-6, Inf)
        k ./= sum(k)

        λ = max(0.99 * λ, method.λmin)
        iteration += 1
        change = abs(previous_residual - residual) / (residual + 1e-12)
        if iteration > 80 && change < 1e-8
            break
        end
    end
    return iteration, residual
end

# Pad `a` with zeros, starting at `offset`, and store its Fourier transform in `out`.
function _transform!(
    out::Matrix{ComplexF64}, level::PAMLevel, a::Matrix{Float64}, offset::Dims{2}=(0, 0)
)
    fill!(level.padded, 0.0)
    rows, cols = map((n, o) -> (o + 1):(o + n), size(a), offset)
    level.padded[rows, cols] = a
    return mul!(out, level.forward, level.padded)
end

# r = k * x - y, from the transforms of k and x.
function _residual!(r::Matrix{Float64}, level::PAMLevel, y::Matrix{Float64})
    level.product .= level.kernel_hat .* level.image_hat
    mul!(level.padded, level.backward, level.product)
    offset = size(level.kernel_gradient) .- 1
    rows, cols = map((n, o) -> (o + 1):(o + n), size(r), offset)
    r .= view(level.padded, rows, cols) .- y
    return r
end

# Gradient of ½ ‖k * x - y‖² in x, from the transform of k.
function _image_gradient!(level::PAMLevel, residual::Matrix{Float64})
    return _correlate!(level.image_gradient, level, residual, level.kernel_hat)
end

# Gradient of ½ ‖k * x - y‖² in k, from the transform of x.
function _kernel_gradient!(level::PAMLevel, residual::Matrix{Float64})
    return _correlate!(level.kernel_gradient, level, residual, level.image_hat)
end

# The transpose of the convolution in `_residual!`, with respect to the factor that is not
# `factor_hat`.
function _correlate!(
    out::Matrix{Float64},
    level::PAMLevel,
    residual::Matrix{Float64},
    factor_hat::Matrix{ComplexF64},
)
    _transform!(level.product, level, residual, size(level.kernel_gradient) .- 1)
    level.product .*= conj.(factor_hat)
    mul!(level.padded, level.backward, level.product)
    out .= view(level.padded, axes(out)...)
    return out
end

# Write the negative gradient of the vectorial total variation
#
#     J(x) = Σ √(Σ_c |∇x_c|² + 10⁻⁶)
#
# into the divergence buffer of each channel. Differences across the border are zero.
function _vectorial_tv!(level::PAMLevel, x::Vector{<:AbstractMatrix{Float64}})
    magnitude = level.magnitude
    h, w = size(magnitude)
    fill!(magnitude, 1e-6)
    for (buffers, x_c) in zip(level.channels, x)
        (; gradient_x, gradient_y) = buffers
        for j in 1:w, i in 1:h
            gradient_x[i, j] = j < w ? x_c[i, j + 1] - x_c[i, j] : 0.0
            gradient_y[i, j] = i < h ? x_c[i + 1, j] - x_c[i, j] : 0.0
        end
        magnitude .+= gradient_x .^ 2 .+ gradient_y .^ 2
    end
    magnitude .= sqrt.(magnitude)

    for buffers in level.channels
        (; gradient_x, gradient_y, divergence) = buffers
        gradient_x ./= magnitude
        gradient_y ./= magnitude
        for j in 1:w, i in 1:h
            from_left = j > 1 ? gradient_x[i, j - 1] : 0.0
            from_above = i > 1 ? gradient_y[i - 1, j] : 0.0
            divergence[i, j] =
                gradient_x[i, j] - from_left + gradient_y[i, j] - from_above
        end
    end
    return nothing
end
