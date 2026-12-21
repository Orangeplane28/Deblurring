"""
    PAM(; kernel_size, λ0=0.03, λmin=0.0006, ϵ_x=1, ϵ_k=1, edge_fraction=0.5,
        kernel_threshold=0.05, stop=0, max_coarse=300, max_fine=400)

Blind deconvolution by projected alternating minimisation (Perrone and Favaro, 2014), with
the vectorial total variation of Blomgren and Chan (1998) as image prior `J`:

    min ½ ‖k * x - y‖² + λ J(x)   subject to k ≥ 0, Σk = 1.

Each iteration takes a gradient step in `x` for the data term, applies the proximal operator
of `λ J`, takes a gradient step in `k`, and projects `k` back onto the constraints. `λ` falls
by 1% per iteration from `λ0` to `λmin`. The problem is solved on a pyramid from coarse to
fine, and `λ` restarts at `λ0` on every level. The kernel starts uniform.

The step in `k` compares the differences between neighbouring pixels of `k * x` and `y`,
averaged over the channels, instead of the pixels themselves. Only the strongest differences
in `x` are used, because weak ones are mostly noise and texture. The length of the step is
`ϵ_k / L`, where `L` is estimated from the image so that the step stays stable.

The blur is modelled without boundary assumptions: `x` is estimated on a larger area than
`y` and cropped at the end.

Convert gamma encoded images with [`to_linear`](@ref) first. As in the paper, the final image
should come from a non-blind method with the estimated kernel. The method is not reliable on
every image, so compare the result with the input.

# Fields
- `kernel_size::Dims{2}`: size of the estimated kernel, odd and at least 3.
- `λ0::Float64`, `λmin::Float64`: first and last weight of the prior.
- `ϵ_x::Float64`: step size for the image, less than 2.
- `ϵ_k::Float64`: step size for the kernel relative to `1 / L`, less than 2.
- `edge_fraction::Float64`: share of the pixels, those with the strongest edges, that the
  kernel is estimated from.
- `kernel_threshold::Float64`: values of the final kernel below this share of its maximum
  are set to zero.
- `stop::Float64`: stop a level when the residual relative to `y` falls to this value.
- `max_coarse::Int`, `max_fine::Int`: iteration limits on the coarse levels and on the
  finest level.

# Example

    y_linear = to_linear(y)
    _, k = deblur(PAM(; kernel_size=(15, 15)), y_linear)
    x = from_linear(deblur(HyperLaplacian(; λ=2000), y_linear, k))
"""
struct PAM <: BlindMethod
    kernel_size::Dims{2}
    λ0::Float64
    λmin::Float64
    ϵ_x::Float64
    ϵ_k::Float64
    edge_fraction::Float64
    kernel_threshold::Float64
    stop::Float64
    max_coarse::Int
    max_fine::Int

    function PAM(;
        kernel_size::Dims{2},
        λ0::Real=0.03,
        λmin::Real=0.0006,
        ϵ_x::Real=1,
        ϵ_k::Real=1,
        edge_fraction::Real=0.5,
        kernel_threshold::Real=0.05,
        stop::Real=0,
        max_coarse::Integer=300,
        max_fine::Integer=400,
    )
        all(n -> isodd(n) && n >= 3, kernel_size) ||
            throw(ArgumentError("kernel side lengths must be odd and at least 3"))
        0 <= λmin <= λ0 || throw(ArgumentError("expected 0 ≤ λmin ≤ λ0"))
        0 < ϵ_x < 2 || throw(ArgumentError("ϵ_x must be between 0 and 2"))
        0 < ϵ_k < 2 || throw(ArgumentError("ϵ_k must be between 0 and 2"))
        0 < edge_fraction <= 1 ||
            throw(ArgumentError("edge_fraction must be above 0 and at most 1"))
        0 <= kernel_threshold < 1 ||
            throw(ArgumentError("kernel_threshold must be at least 0 and below 1"))
        stop >= 0 || throw(ArgumentError("stop must be nonnegative"))
        min(max_coarse, max_fine) >= 0 ||
            throw(ArgumentError("iteration limits must be nonnegative"))
        return new(
            kernel_size,
            λ0,
            λmin,
            ϵ_x,
            ϵ_k,
            edge_fraction,
            kernel_threshold,
            stop,
            max_coarse,
            max_fine,
        )
    end
end

struct PAMChannelBuffers
    residual::Matrix{Float64}  # k * x - y
    dual::NTuple{2,Matrix{Float64}}  # dual variable of the total variation
    divergence::Matrix{Float64}
    target::Matrix{Float64}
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
    edges_hat::NTuple{2,Matrix{ComplexF64}}   # differences of the mean channel of x
    edges_y::NTuple{2,Matrix{Float64}}        # the same for y
    edge_residual::Matrix{Float64}
    curvature_vector::Matrix{Float64}         # estimate of the top eigenvector
    product::Matrix{ComplexF64}
    forward::F
    backward::B
end

function PAMLevel(n_channels::Int, image_size::Dims{2}, kernel_size::Dims{2})
    x_size = image_size .+ kernel_size .- 1
    channels = map(1:n_channels) do _
        PAMChannelBuffers(
            zeros(image_size), (zeros(x_size), zeros(x_size)), zeros(x_size), zeros(x_size)
        )
    end
    padded = zeros(map(n -> nextprod((2, 3, 5, 7), n), x_size))
    forward = plan_rfft(padded)
    product = forward * padded
    return PAMLevel(
        channels,
        zeros(x_size),
        zeros(x_size),
        zeros(kernel_size),
        padded,
        similar(product),
        similar(product),
        (similar(product), similar(product)),
        (zeros(image_size), zeros(image_size)),
        zeros(image_size),
        _centred_impulse(kernel_size),
        product,
        forward,
        plan_irfft(product, size(padded, 1)),
    )
end

# An impulse with its mean removed.
function _centred_impulse(kernel_size::Dims{2})
    impulse = fill(-1 / prod(kernel_size), kernel_size)
    impulse[(kernel_size .÷ 2 .+ 1)...] += 1
    return impulse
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
            [_replicate_borders(channel, kernel_size) for channel in y_level]
        else
            [imresize(c, recipe.image_sizes[i] .+ kernel_size .- 1) for c in estimate]
        end
        max_iterations = i == n_levels ? method.max_fine : method.max_coarse
        recipe.iterations[i], recipe.residuals[i] = _solve_level!(
            estimate, k, recipe.levels[i], y_level, method, max_iterations
        )
    end

    k[k .< method.kernel_threshold * maximum(k)] .= 0.0
    copyto!(recipe.kernel, k ./ sum(k))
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

function _replicate_borders(channel::Matrix{Float64}, kernel_size::Dims{2})
    padded = padarray(channel, Pad(:replicate, kernel_size .÷ 2))
    return collect(no_offset_view(padded))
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
    max_iterations::Int,
)
    foreach(buffers -> foreach(dual -> fill!(dual, 0.0), buffers.dual), level.channels)
    norm_y = sum(norm, y)
    λ = method.λ0
    residual = Inf
    iteration = 0
    curvature = 0.0
    mean_y = sum(y) ./ length(y)
    for dim in 1:2
        _difference!(level.edges_y[dim], mean_y, dim)
    end

    while residual > method.stop && iteration < max_iterations
        previous_residual = residual

        _transform!(level.kernel_hat, level, k)
        for (buffers, x_c, y_c) in zip(level.channels, x, y)
            _transform!(level.image_hat, level, x_c)
            _residual!(buffers.residual, level, level.image_hat, y_c)
        end
        residual = sum(buffers -> norm(buffers.residual), level.channels) / norm_y

        for (buffers, x_c) in zip(level.channels, x)
            x_c .-= method.ϵ_x .* _image_gradient!(level, buffers.residual)
        end
        _denoise_tv!(level, x, method.ϵ_x * λ)
        foreach(x_c -> clamp!(x_c, 0.0, 1.0), x)

        _update_edges!(level, sum(x) ./ length(x), method.edge_fraction)
        if iteration % 20 == 0
            curvature = _curvature!(level, iteration == 0 ? 15 : 3)
        end
        if curvature > 0
            _transform!(level.kernel_hat, level, k)
            k .-= method.ϵ_k / curvature .* _edge_kernel_gradient!(level, level.edges_y)
            clamp!(k, 0.0, Inf)
        end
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
function _residual!(
    r::Matrix{Float64}, level::PAMLevel, x_hat::Matrix{ComplexF64}, y::Matrix{Float64}
)
    level.product .= level.kernel_hat .* x_hat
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

# Differences between neighbours along `dim`. The last row or column is zero.
function _difference!(out::Matrix{Float64}, a::Matrix{Float64}, dim::Int)
    h, w = size(a)
    di, dj = dim == 1 ? (1, 0) : (0, 1)
    fill!(out, 0.0)
    for j in 1:(w - dj), i in 1:(h - di)
        out[i, j] = a[i + di, j + dj] - a[i, j]
    end
    return out
end

# Store the transforms of the differences of `x`, keeping only the pixels with the strongest
# ones.
function _update_edges!(level::PAMLevel, x::Matrix{Float64}, edge_fraction::Float64)
    edges = ntuple(dim -> _difference!(similar(x), x, dim), 2)
    if edge_fraction < 1
        strength = edges[1] .^ 2 .+ edges[2] .^ 2
        n_kept = ceil(Int, edge_fraction * length(strength))
        threshold = partialsort(vec(strength), n_kept; rev=true)
        for edge in edges
            edge[strength .< threshold] .= 0.0
        end
    end
    foreach((edge_hat, edge) -> _transform!(edge_hat, level, edge), level.edges_hat, edges)
    return nothing
end

# Gradient of ½ Σ_d ‖k * D_d x - D_d y‖² in k, from the transform of k and the edges of x.
# The mean is removed, because k has a fixed sum. Without this, the constant part is much
# larger than the rest and flattens the kernel when it is scaled.
function _edge_kernel_gradient!(level::PAMLevel, edges_y::NTuple{2,Matrix{Float64}})
    gradient = zeros(size(level.kernel_gradient))
    residual = level.edge_residual
    for dim in 1:2
        _residual!(residual, level, level.edges_hat[dim], edges_y[dim])
        selectdim(residual, dim, size(residual, dim)) .= 0.0
        gradient .+= _correlate!(
            level.kernel_gradient, level, residual, level.edges_hat[dim]
        )
    end
    return gradient .-= sum(gradient) / length(gradient)
end

# Largest eigenvalue of the linear map from k to the gradient above, by power iteration. A
# gradient step is stable when it is shorter than 2 divided by this value. The eigenvector
# is kept, so later calls need few steps. The transform of k is overwritten.
function _curvature!(level::PAMLevel, steps::Int)
    v = level.curvature_vector
    no_edges = (zeros(size(level.edge_residual)), zeros(size(level.edge_residual)))
    value = 0.0
    for _ in 1:steps
        _transform!(level.kernel_hat, level, v)
        w = _edge_kernel_gradient!(level, no_edges)
        value = norm(w)
        value > 0 || return 0.0
        v .= w ./ value
    end
    return value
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

# Proximal operator of the vectorial total variation: replace `x` by the minimiser of
#
#     ½ ‖x' - x‖² + weight * J(x'),   J(x) = Σ √(Σ_c |∇x_c|²).
#
# Projected gradient steps on the dual problem (Chambolle, 2004). The dual variable is kept
# between calls, so a few steps are enough. A step of 1/8 removes the highest frequencies at
# once. With 1/4 they decay slowly and the alternation with the data term can diverge.
function _denoise_tv!(
    level::PAMLevel, x::Vector{Matrix{Float64}}, weight::Float64, steps::Int=5
)
    weight > 0 || return nothing
    (; magnitude) = level
    h, w = size(magnitude)
    for (buffers, x_c) in zip(level.channels, x)
        copyto!(buffers.target, x_c)
        _divergence!(buffers.divergence, buffers.dual)
    end
    for _ in 1:steps
        fill!(magnitude, 0.0)
        for (buffers, x_c) in zip(level.channels, x)
            (; dual, divergence, target) = buffers
            x_c .= target ./ weight .+ divergence
            down, across = dual
            @inbounds for j in 1:w
                @simd for i in 1:(h - 1)
                    down[i, j] += 0.125 * (x_c[i + 1, j] - x_c[i, j])
                end
                j < w && @simd for i in 1:h
                    across[i, j] += 0.125 * (x_c[i, j + 1] - x_c[i, j])
                end
            end
            magnitude .+= down .^ 2 .+ across .^ 2
        end
        magnitude .= 1 ./ sqrt.(max.(1.0, magnitude))
        for buffers in level.channels
            foreach(dual -> dual .*= magnitude, buffers.dual)
            _divergence!(buffers.divergence, buffers.dual)
        end
    end
    for (buffers, x_c) in zip(level.channels, x)
        x_c .= buffers.target .+ weight .* buffers.divergence
    end
    return nothing
end

# Negative transpose of the differences between neighbours. The dual variable is zero in the
# last row of `down` and the last column of `across`.
function _divergence!(out::Matrix{Float64}, (down, across)::NTuple{2,Matrix{Float64}})
    h, w = size(out)
    @inbounds for j in 1:w
        out[1, j] = down[1, j] + across[1, j]
        @simd for i in 2:h
            out[i, j] = down[i, j] - down[i - 1, j] + across[i, j]
        end
        j > 1 && @simd for i in 1:h
            out[i, j] -= across[i, j - 1]
        end
    end
    return out
end
