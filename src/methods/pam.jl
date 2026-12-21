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

struct PAMChannelBuffers{M<:AbstractMatrix}
    residual::M        # k * x - y
    dual::NTuple{2,M}  # dual variable of the total variation
    divergence::M
    target::M
end

# Transforms and buffers for one pyramid level. Convolutions are computed in the frequency
# domain on arrays at least as large as `x`. Only pixels that need no values from outside
# `x` are used, so the periodicity of the transform has no effect.
struct PAMLevel{M<:AbstractMatrix,C<:AbstractMatrix,F,B}
    channels::Vector{PAMChannelBuffers{M}}
    magnitude::M
    image_gradient::M
    kernel_gradient::M
    padded::M
    kernel_hat::C
    image_hat::C
    edges_x::NTuple{2,M}    # differences of the mean channel of x
    edges_hat::NTuple{2,C}  # their transforms
    edges_y::NTuple{2,M}    # differences of the mean channel of y
    edge_residual::M
    curvature_vector::M     # estimate of the top eigenvector
    product::C
    forward::F
    backward::B
end

# The buffers have the type of `like`.
function PAMLevel(
    n_channels::Int,
    image_size::Dims{2},
    kernel_size::Dims{2};
    like::AbstractMatrix=zeros(0, 0),
)
    zero_buffer(dims) = fill!(similar(like, dims), 0)
    x_size = image_size .+ kernel_size .- 1
    channels = map(1:n_channels) do _
        PAMChannelBuffers(
            zero_buffer(image_size),
            (zero_buffer(x_size), zero_buffer(x_size)),
            zero_buffer(x_size),
            zero_buffer(x_size),
        )
    end
    padded = zero_buffer(map(n -> nextprod((2, 3, 5, 7), n), x_size))
    forward = plan_rfft(padded)
    product = forward * padded
    return PAMLevel(
        channels,
        zero_buffer(x_size),
        zero_buffer(x_size),
        zero_buffer(kernel_size),
        padded,
        similar(product),
        similar(product),
        (zero_buffer(x_size), zero_buffer(x_size)),
        (similar(product), similar(product)),
        (zero_buffer(image_size), zero_buffer(image_size)),
        zero_buffer(image_size),
        copyto!(zero_buffer(kernel_size), _centred_impulse(eltype(like), kernel_size)),
        product,
        forward,
        plan_irfft(product, size(padded, 1)),
    )
end

# An impulse with its mean removed.
function _centred_impulse(::Type{T}, kernel_size::Dims{2}) where {T}
    impulse = fill(T(-1 / prod(kernel_size)), kernel_size)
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
struct PAMRecipe{L<:PAMLevel} <: DeblurRecipe
    method::PAM
    image_sizes::Vector{Dims{2}}
    kernel_sizes::Vector{Dims{2}}
    levels::Vector{L}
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
    like = similar(_similar_image(y), _working_type(y), 0, 0)
    levels = [
        PAMLevel(n_channels, sizes...; like) for sizes in zip(image_sizes, kernel_sizes)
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
    T = _working_type(y)
    # Images are resized on the CPU. This happens only once per level.
    pyramid = _image_pyramid([Float64.(c) for c in _channels(Array(y))], recipe.image_sizes)
    n_levels = length(pyramid)

    move(a) = _copy_like(y, T, a)
    k = move(fill(1 / 9, 3, 3))
    estimate = typeof(k)[]
    for (i, y_level) in enumerate(map(channels -> move.(channels), pyramid))
        kernel_size = recipe.kernel_sizes[i]
        if size(k) != kernel_size
            resized = max.(imresize(Array(k), kernel_size), 1e-8)
            k = move(resized ./ sum(resized))
        end
        estimate = if i == 1
            [_replicate_borders(channel, kernel_size) for channel in y_level]
        else
            x_size = recipe.image_sizes[i] .+ kernel_size .- 1
            [move(imresize(Array(c), x_size)) for c in estimate]
        end
        max_iterations = i == n_levels ? method.max_fine : method.max_coarse
        recipe.iterations[i], recipe.residuals[i] = _solve_level!(
            estimate, k, recipe.levels[i], y_level, method, max_iterations
        )
    end

    kernel = Float64.(Array(k))
    kernel[kernel .< method.kernel_threshold * maximum(kernel)] .= 0.0
    recipe.kernel .= kernel ./ sum(kernel)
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

function _replicate_borders(channel::AbstractMatrix, kernel_size::Dims{2})
    rows, cols = map(
        (n, p) -> clamp.((1 - p):(n + p), 1, n), size(channel), kernel_size .÷ 2
    )
    return channel[rows, cols]
end

# Indices of `x` covered by the blurred image.
function _interior(image_size::Dims{2}, kernel_size::Dims{2})
    return map((n, p) -> (p + 1):(p + n), image_size, kernel_size .÷ 2)
end

# Run PAM on one level, updating the channels `x` and the kernel `k` in place. Return the
# number of iterations and the last relative residual.
function _solve_level!(
    x::Vector{M}, k::M, level::PAMLevel{M}, y::Vector{M}, method::PAM, max_iterations::Int
) where {T,M<:AbstractMatrix{T}}
    ϵ_x = T(method.ϵ_x)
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
            x_c .-= ϵ_x .* _image_gradient!(level, buffers.residual)
        end
        _denoise_tv!(level, x, method.ϵ_x * λ)
        foreach(x_c -> clamp!(x_c, 0, 1), x)

        _update_edges!(level, sum(x) ./ length(x), method.edge_fraction)
        if iteration % 20 == 0
            curvature = _curvature!(level, iteration == 0 ? 15 : 3)
        end
        if curvature > 0
            _transform!(level.kernel_hat, level, k)
            k .-= T(method.ϵ_k / curvature) .* _edge_kernel_gradient!(level, level.edges_y)
            k .= max.(k, 0)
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
    out::AbstractMatrix, level::PAMLevel, a::AbstractMatrix, offset::Dims{2}=(0, 0)
)
    fill!(level.padded, 0.0)
    rows, cols = map((n, o) -> (o + 1):(o + n), size(a), offset)
    view(level.padded, rows, cols) .= a
    return mul!(out, level.forward, level.padded)
end

# r = k * x - y, from the transforms of k and x.
function _residual!(
    r::AbstractMatrix, level::PAMLevel, x_hat::AbstractMatrix, y::AbstractMatrix
)
    level.product .= level.kernel_hat .* x_hat
    mul!(level.padded, level.backward, level.product)
    offset = size(level.kernel_gradient) .- 1
    rows, cols = map((n, o) -> (o + 1):(o + n), size(r), offset)
    r .= view(level.padded, rows, cols) .- y
    return r
end

# Gradient of ½ ‖k * x - y‖² in x, from the transform of k.
function _image_gradient!(level::PAMLevel, residual::AbstractMatrix)
    return _correlate!(level.image_gradient, level, residual, level.kernel_hat)
end

# Differences between neighbours along `dim`. The last row or column is zero.
function _difference!(out::AbstractMatrix, a::AbstractMatrix, dim::Int)
    fill!(out, 0)
    n = size(a, dim)
    selectdim(out, dim, 1:(n - 1)) .= selectdim(a, dim, 2:n) .- selectdim(a, dim, 1:(n - 1))
    return out
end

# Store the transforms of the differences of `x`, keeping only the pixels with the strongest
# ones.
function _update_edges!(level::PAMLevel, x::AbstractMatrix, edge_fraction::Float64)
    (; edges_x, edges_hat, magnitude) = level
    foreach(dim -> _difference!(edges_x[dim], x, dim), 1:2)
    if edge_fraction < 1
        magnitude .= edges_x[1] .^ 2 .+ edges_x[2] .^ 2
        n_kept = ceil(Int, edge_fraction * length(magnitude))
        threshold = partialsort(vec(magnitude), length(magnitude) - n_kept + 1)
        for edge in edges_x
            edge .*= magnitude .>= threshold
        end
    end
    foreach((edge_hat, edge) -> _transform!(edge_hat, level, edge), edges_hat, edges_x)
    return nothing
end

# Gradient of ½ Σ_d ‖k * D_d x - D_d y‖² in k, from the transform of k and the edges of x.
# The mean is removed, because k has a fixed sum. Without this, the constant part is much
# larger than the rest and flattens the kernel when it is scaled.
function _edge_kernel_gradient!(level::PAMLevel, edges_y::NTuple{2,AbstractMatrix})
    gradient = fill!(similar(level.kernel_gradient), 0)
    residual = level.edge_residual
    for dim in 1:2
        _residual!(residual, level, level.edges_hat[dim], edges_y[dim])
        selectdim(residual, dim, size(residual, dim)) .= 0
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
    no_edges = ntuple(_ -> fill!(similar(level.edge_residual), 0), 2)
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
    out::AbstractMatrix,
    level::PAMLevel,
    residual::AbstractMatrix,
    factor_hat::AbstractMatrix,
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
    level::PAMLevel{M}, x::Vector{M}, weight::Real, steps::Int=5
) where {T,M<:AbstractMatrix{T}}
    weight > 0 || return nothing
    (; magnitude) = level
    h, w = size(magnitude)
    scale = T(1 / weight)
    for (buffers, x_c) in zip(level.channels, x)
        copyto!(buffers.target, x_c)
        _divergence!(buffers.divergence, buffers.dual)
    end
    for _ in 1:steps
        fill!(magnitude, 0)
        for (buffers, x_c) in zip(level.channels, x)
            (; dual, divergence, target) = buffers
            x_c .= scale .* target .+ divergence
            down, across = dual
            @views down[1:(h - 1), :] .+= T(1 / 8) .* (x_c[2:h, :] .- x_c[1:(h - 1), :])
            @views across[:, 1:(w - 1)] .+= T(1 / 8) .* (x_c[:, 2:w] .- x_c[:, 1:(w - 1)])
            magnitude .+= down .^ 2 .+ across .^ 2
        end
        magnitude .= inv.(sqrt.(max.(1, magnitude)))
        for buffers in level.channels
            foreach(dual -> dual .*= magnitude, buffers.dual)
            _divergence!(buffers.divergence, buffers.dual)
        end
    end
    for (buffers, x_c) in zip(level.channels, x)
        x_c .= buffers.target .+ T(weight) .* buffers.divergence
    end
    return nothing
end

# Negative transpose of the differences between neighbours. The dual variable is zero in the
# last row of `down` and the last column of `across`.
function _divergence!(out::AbstractMatrix, (down, across)::NTuple{2,AbstractMatrix})
    h, w = size(out)
    out .= down .+ across
    @views out[2:h, :] .-= down[1:(h - 1), :]
    @views out[:, 2:w] .-= across[:, 1:(w - 1)]
    return out
end
