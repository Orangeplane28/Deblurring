# Handling of image borders for methods that work in the frequency domain. A Fourier
# transform treats the image as periodic, and photographs are not. With `:replicate`, the
# image is extended by copying its border pixels, and the added frame is blended towards a
# blurred periodic copy so that opposite sides match.

const _BOUNDARIES = (:replicate, :periodic)

function _check_boundary(boundary::Symbol)
    boundary in _BOUNDARIES ||
        throw(ArgumentError("boundary must be one of $_BOUNDARIES, got :$boundary"))
    return nothing
end

struct Extension{T<:Real}
    image_size::Dims{2}
    margin::Dims{2}     # pixels added before the first row and column
    weight::Matrix{T}   # 1 on the image, falling to 0 at the outer edge of the frame
end

function _make_extension(
    ::Type{T}, boundary::Symbol, image_size::Dims{2}, kernel_size::Dims{2}
) where {T<:Real}
    boundary === :periodic && return Extension{T}(image_size, (0, 0), ones(T, image_size))
    margin = kernel_size .- 1
    rows, cols = map(image_size, margin) do n, m
        total = nextprod((2, 3, 5, 7), n + 2m)
        after = total - n - m
        [i <= m ? T((i - 1) / m) : i <= m + n ? one(T) : T((total - i) / after) for i in 1:total]
    end
    return Extension{T}(image_size, margin, rows .* cols')
end

_extended_size(extension::Extension) = size(extension.weight)

# Extend `y`. `K` is the Fourier transform of the centred kernel at the extended size.
function _extend(extension::Extension{T}, y::AbstractMatrix, K::AbstractMatrix) where {T}
    (; image_size, margin, weight) = extension
    rows, cols = map(_extended_size(extension), image_size, margin) do total, n, m
        clamp.((1:total) .- m, 1, n)
    end
    extended = T.(y[rows, cols])
    all(isone, weight) && return extended
    interior = _image_indices(extension)
    for _ in 1:3
        blurred = real.(ifft(K .* fft(extended)))
        extended .= weight .* extended .+ (1 .- weight) .* blurred
        extended[interior...] .= y
    end
    return extended
end

# Indices of the original image in the extended one.
function _image_indices(extension::Extension)
    return map((n, m) -> (m + 1):(m + n), extension.image_size, extension.margin)
end
