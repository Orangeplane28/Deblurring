_image_size(y::AbstractArray) = (size(y, ndims(y) - 1), size(y, ndims(y)))

_similar_image(y::AbstractArray) = Array{float(eltype(y))}(undef, size(y))

# Element type for the computations of the methods that do not follow the type of the image.
_working_type(::AbstractArray) = Float64

# A copy of `a` with element type `T`, stored where the output for `y` is stored.
function _copy_like(y::AbstractArray, ::Type{T}, a::AbstractArray) where {T}
    return copyto!(similar(_similar_image(y), T, size(a)), T.(a))
end

# The channels of an image as a collection of matrix views.
_channels(y::AbstractMatrix) = (y,)
_channels(y::AbstractArray{<:Any,3}) = eachslice(y; dims=1)

function _check_image(y::AbstractArray{<:Real})
    ndims(y) in (2, 3) ||
        throw(ArgumentError("image must be H×W or C×H×W, got $(ndims(y)) dimensions"))
    h, w = _image_size(y)
    min(h, w) >= 2 || throw(ArgumentError("image must be at least 2×2, got $h×$w"))
    if ndims(y) == 3 && size(y, 1) > w
        throw(ArgumentError("expected a C×H×W image, got size $(size(y))"))
    end
    all(v -> 0 <= v <= 1, y) ||
        throw(ArgumentError("image values must be finite and between 0 and 1"))
    return nothing
end

function _check_output(x::AbstractArray, y::AbstractArray, image_size::Dims{2})
    size(x) == size(y) ||
        throw(DimensionMismatch("output has size $(size(x)), image has size $(size(y))"))
    _image_size(y) == image_size ||
        throw(DimensionMismatch("recipe is for $image_size images, got $(_image_size(y))"))
    return nothing
end
