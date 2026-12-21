# Check a kernel against the conventions in `deblur` and scale it to sum to 1.
function _prepare_kernel(
    ::Type{T}, k::AbstractMatrix{<:Real}, image_size::Dims{2}
) where {T}
    kernel = T.(collect(k))
    _check_kernel_size(size(kernel), image_size)
    all(v -> isfinite(v) && v >= 0, kernel) ||
        throw(ArgumentError("kernel values must be finite and nonnegative"))
    total = sum(kernel)
    total > 0 || throw(ArgumentError("kernel must have a positive sum"))
    return kernel ./ total
end

function _check_kernel_size(kernel_size::Dims{2}, image_size::Dims{2})
    all(isodd, kernel_size) ||
        throw(ArgumentError("kernel side lengths must be odd, got $kernel_size"))
    all(kernel_size .<= image_size) ||
        throw(ArgumentError("kernel $kernel_size is larger than the image $image_size"))
    return nothing
end

# Pad a kernel to the image size with its centre at index (1, 1), so that multiplying by
# its Fourier transform blurs a periodic image without shifting it.
function _center_kernel(kernel::AbstractMatrix{T}, image_size::Dims{2}) where {T}
    padded = zeros(T, image_size)
    padded[axes(kernel)...] = kernel
    return circshift(padded, .-(size(kernel) .÷ 2))
end
