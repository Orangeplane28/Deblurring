"""
    Tiled(method; tile_size=(1024, 1024), margin=nothing, to=identity)

Apply a non-blind method to a large image in overlapping tiles. Only the tiles are held in
memory, so the input and the output can be memory-mapped files.

Every tile is deblurred on its own. Pixels closer than `margin` to a border inside the image
are discarded, because they are affected by the missing surroundings.

The image itself stays in normal memory or on disk. Tiles are processed on all Julia threads. With `to=CuArray` they are processed on the GPU,
one after the other.

# Fields
- `method`: a [`NonBlindMethod`](@ref).
- `tile_size::Dims{2}`: size of the tiles, margins included.
- `margin::Union{Nothing,Int}`: pixels discarded on each side. By default twice the longer
  side of the kernel, and at least 16.
- `to`: function that moves a tile to where it is processed.

# Example

    x = deblur(Tiled(HyperLaplacian(; λ=2000)), y, k)
"""
struct Tiled{M<:NonBlindMethod,F} <: NonBlindMethod
    method::M
    tile_size::Dims{2}
    margin::Union{Nothing,Int}
    to::F

    function Tiled(
        method::M;
        tile_size::Dims{2}=(1024, 1024),
        margin::Union{Nothing,Int}=nothing,
        to::F=identity,
    ) where {M<:NonBlindMethod,F}
        minimum(tile_size) >= 2 || throw(ArgumentError("tiles must be at least 2×2"))
        (margin === nothing || margin >= 0) ||
            throw(ArgumentError("margin must not be negative"))
        return new{M,F}(method, tile_size, margin, to)
    end
end

struct TiledRecipe{T<:Tiled,R<:DeblurRecipe} <: DeblurRecipe
    method::T
    image_size::Dims{2}
    tiles::Vector{NTuple{2,NTuple{2,UnitRange{Int}}}}  # (tile, part that is kept) per side
    recipe::R                                          # the same for all tiles
end

function complete_deblur(method::Tiled, y::AbstractArray{<:Real}, k::AbstractMatrix{<:Real})
    ndims(y) in (2, 3) ||
        throw(ArgumentError("image must be H×W or C×H×W, got $(ndims(y)) dimensions"))
    image_size = _image_size(y)
    margin = something(method.margin, max(16, 2 * maximum(size(k))))
    sides = map((n, t) -> _tile_ranges(n, t, margin), image_size, method.tile_size)
    tiles = vec([(rows, cols) for rows in sides[1], cols in sides[2]])
    recipe = complete_deblur(method.method, _load_tile(method, y, map(first, tiles[1])), k)
    return TiledRecipe(method, image_size, tiles, recipe)
end

# Ranges of the tiles along a side of length `n`, each with the part that is kept. All tiles
# have the same length, and the kept parts cover the side without overlap.
function _tile_ranges(n::Int, tile::Int, margin::Int)
    n <= tile && return [(1:n, 1:n)]
    step = tile - 2 * margin
    step >= 1 ||
        throw(ArgumentError("tiles of $tile pixels are too small for the margin $margin"))
    # The first and last tile need no margin at the border of the image.
    starts = [1; (tile - margin + 1):step:(n - margin)]
    return map(eachindex(starts)) do i
        kept = starts[i]:(i == length(starts) ? n : starts[i + 1] - 1)
        first_pixel = clamp(starts[i] - margin, 1, n - tile + 1)
        return (first_pixel:(first_pixel + tile - 1), kept)
    end
end

_view_tile(y::AbstractMatrix, (rows, cols)) = view(y, rows, cols)
_view_tile(y::AbstractArray{<:Any,3}, (rows, cols)) = view(y, :, rows, cols)

function _load_tile(method::Tiled, y::AbstractArray, ranges)
    return method.to(Array{float(eltype(y))}(_view_tile(y, ranges)))
end

function deblur!(x::AbstractArray{<:Real}, recipe::TiledRecipe, y::AbstractArray{<:Real})
    _check_output(x, y, recipe.image_size)
    function process((rows, cols))
        tile = _load_tile(recipe.method, y, (rows[1], cols[1]))
        restored = Array(deblur!(similar(tile), recipe.recipe, tile))
        kept = map(((whole, part),) -> part .- first(whole) .+ 1, (rows, cols))
        _view_tile(x, (rows[2], cols[2])) .= _view_tile(restored, kept)
        return nothing
    end
    if recipe.method.to === identity
        Threads.@threads for tile in recipe.tiles
            process(tile)
        end
    else
        foreach(process, recipe.tiles)
    end
    return x
end

"""
    estimate_kernel(method::BlindMethod, y; patch_size=(256, 256), n_patches=5,
                    min_similarity=0.7, to=identity)

Estimate one blur kernel for a large image from its most suitable patches.

The patches with the strongest edges in all directions are chosen, at most `n_patches`.
Patches in which more than 1% of the pixels are at least 0.99, or exactly 0, are left out.
Clipped highlights do not follow the blur model, and 0 marks missing data in satellite scenes. `method` estimates a kernel on each patch. The
kernels are shifted onto the one that agrees best with the others, and those with a cosine
similarity to it of at least `min_similarity` are averaged.

This assumes the same blur in the whole image. If few kernels agree, the blur varies or the
estimates failed, and the result should not be used.

Returns a named tuple:
- `kernel`: the combined kernel.
- `kernels`: the kernel of each patch.
- `patches`: row and column ranges of each patch.
- `similarity`: similarity of each kernel to the reference.

# Example

    k = estimate_kernel(PAM(; kernel_size=(15, 15)), y).kernel
    x = deblur(Tiled(HyperLaplacian(; λ=2000)), y, k)
"""
function estimate_kernel(
    method::BlindMethod,
    y::AbstractArray{<:Real};
    patch_size::Dims{2}=(256, 256),
    n_patches::Int=5,
    min_similarity::Real=0.7,
    to=identity,
)
    n_patches >= 1 || throw(ArgumentError("n_patches must be positive"))
    patches = _select_patches(y, min.(patch_size, _image_size(y)), n_patches)
    kernels = Vector{Matrix{Float64}}(undef, length(patches))
    function process(i)
        patch = to(Array{float(eltype(y))}(_view_tile(y, patches[i])))
        kernels[i] = last(deblur(method, patch))
        return nothing
    end
    if to === identity
        Threads.@threads for i in eachindex(patches)
            process(i)
        end
    else
        foreach(process, eachindex(patches))
    end
    kernel, similarity = _combine_kernels(kernels, min_similarity)
    return (; kernel, kernels, patches, similarity)
end

# The patches of a regular grid with the highest scores, best first.
function _select_patches(y::AbstractArray, patch_size::Dims{2}, n_patches::Int)
    grid = map(_image_size(y), patch_size) do n, p
        [start:(start + p - 1) for start in 1:p:(n - p + 1)]
    end
    candidates = vec([(rows, cols) for rows in grid[1], cols in grid[2]])
    scores = zeros(length(candidates))
    Threads.@threads for i in eachindex(candidates)
        scores[i] = _edge_score(Array{Float64}(_view_tile(y, candidates[i])))
    end
    order = sortperm(scores; rev=true)
    suitable = filter(i -> scores[i] > 0, order)
    isempty(suitable) &&
        throw(ArgumentError("no patch has edges without clipped or missing pixels"))
    return candidates[first(suitable, n_patches)]
end

# Strength of the edges in the direction in which they are weakest: the smaller eigenvalue of
# the structure tensor. A single straight edge says nothing about blur along it.
function _edge_score(patch::Array{Float64})
    count(v -> v >= 0.99 || v == 0, patch) > 0.01 * length(patch) && return 0.0
    channels = _channels(patch)
    mean_channel = sum(channels) ./ length(channels)
    dy = diff(mean_channel; dims=1)[:, 1:(end - 1)]
    dx = diff(mean_channel; dims=2)[1:(end - 1), :]
    a, b, c = sum(abs2, dy), sum(abs2, dx), sum(dx .* dy)
    return max(0.0, (a + b) / 2 - sqrt(((a - b) / 2)^2 + c^2))
end

function _combine_kernels(kernels::Vector{Matrix{Float64}}, min_similarity::Real)
    n = length(kernels)
    shifts = [_best_shift(kernels[i], kernels[j]) for i in 1:n, j in 1:n]
    # Index of the kernel that agrees best with the others.
    reference = argmax(j -> sum(first, shifts[:, j]), 1:n)
    similarity = [first(shifts[i, reference]) for i in 1:n]
    combined = zeros(size(kernels[1]))
    for i in 1:n
        if similarity[i] >= min_similarity
            combined .+= _shift_kernel(kernels[i], last(shifts[i, reference]))
        end
    end
    return combined ./ sum(combined), similarity
end

# Cosine similarity of `k` and `reference` for the best shift of `k`, and that shift.
function _best_shift(k::Matrix{Float64}, reference::Matrix{Float64})
    limit = size(k) .÷ 2
    scale = norm(k) * norm(reference)
    return maximum(Iterators.product((-limit[1]):limit[1], (-limit[2]):limit[2])) do shift
        return (sum(_shift_kernel(k, shift) .* reference) / scale, shift)
    end
end

# Shift a kernel. Values that leave the window are lost.
function _shift_kernel(k::Matrix{Float64}, shift::Dims{2})
    shifted = zeros(size(k))
    target = map((n, s) -> max(1, 1 + s):min(n, n + s), size(k), shift)
    source = map((range, s) -> range .- s, target, shift)
    shifted[target...] = k[source...]
    return shifted
end
