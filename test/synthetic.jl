# Seeded images and an independent blur for tests. Nothing here uses package code.

# Smooth periodic image with C channels and values from 0.1 to 0.9.
function periodic_image(c, h, w)
    return [
        0.5 + 0.2 * sinpi(2 * (2i / h + ch / 5)) + 0.2 * cospi(2 * (3j / w + i / h)) for
        ch in 1:c, i in 1:h, j in 1:w
    ]
end

# Grey background with two brighter rectangles.
function block_image(h, w)
    x = fill(0.3, h, w)
    x[(h ÷ 4):(h ÷ 2), (w ÷ 4):(3w ÷ 4)] .= 0.8
    x[(5h ÷ 8):(7h ÷ 8), (w ÷ 8):(w ÷ 3)] .= 0.6
    return x
end

function random_kernel(rng, h, w)
    k = rand(rng, h, w)
    return k ./ sum(k)
end

# Periodic convolution written as a direct sum over the kernel.
function periodic_blur(x::AbstractMatrix, k::AbstractMatrix)
    h, w = size(x)
    ph, pw = size(k) .÷ 2
    y = zeros(h, w)
    for j in 1:w, i in 1:h, b in axes(k, 2), a in axes(k, 1)
        y[i, j] += k[a, b] * x[mod1(i - (a - ph - 1), h), mod1(j - (b - pw - 1), w)]
    end
    return y
end

function periodic_blur(x::AbstractArray{<:Any,3}, k::AbstractMatrix)
    return stack(periodic_blur(channel, k) for channel in eachslice(x; dims=1); dims=1)
end

# Convolution without boundary values: the result is smaller than x by size(k) .- 1.
function valid_blur(x::AbstractMatrix, k::AbstractMatrix)
    kh, kw = size(k)
    h, w = size(x) .- size(k) .+ 1
    return [
        sum(k[a, b] * x[i + kh - a, j + kw - b] for a in 1:kh, b in 1:kw) for
        i in 1:h, j in 1:w
    ]
end

# A sharp image that differs at opposite borders, blurred by the pixels around it.
function open_blur(rng, h, w, kernel_size)
    k = random_kernel(rng, kernel_size...)
    margin = kernel_size .÷ 2
    H, W = (h, w) .+ 2 .* margin
    x = [0.1 + 0.5 * (i / H) + 0.3 * (j > W / 2) for i in 1:H, j in 1:W]
    x[(H ÷ 3):(H ÷ 2), (W ÷ 4):(3W ÷ 4)] .= 0.05
    interior = map((n, m) -> (m + 1):(m + n), (h, w), margin)
    return x[interior...], valid_blur(x, k), k
end

psnr(x, reference) = -10 * log10(sum(abs2, x .- reference) / length(reference))
