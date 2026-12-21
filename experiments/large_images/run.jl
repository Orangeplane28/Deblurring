# Estimate the kernel of a large synthetic scene from patches, and deblur it in tiles.
# Arguments: side length of the scene, and `cpu` or `gpu`.
using CUDA: CUDA, CuArray
using Deblurring: HyperLaplacian, PAM, Tiled, deblur, estimate_kernel, to_linear
using FFTW: FFTW, irfft, rfft
using FileIO: load
using Images: Gray, RGB, channelview
using LinearAlgebra: norm
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const DATASET = get(ENV, "DEBLURRING_DATASET", "")
const NOISE = 0.005

function sharp_photo(image)
    path = joinpath(DATASET, string(image), "groundtruth.tif")
    linear = to_linear(Float64.(channelview(RGB.(load(path)))) ./ 255)
    return Float32.(dropdims(mean(linear; dims=1); dims=1))
end

# A mosaic of the photographs, randomly flipped.
function sharp_scene(rng, n)
    photos = sharp_photo.(1:8)
    flips = (identity, a -> reverse(a; dims=1), a -> reverse(a; dims=2), rotr90)
    count = cld(n, 256)
    strips = [
        reduce(hcat, [rand(rng, flips)(rand(rng, photos)) for _ in 1:count]) for
        _ in 1:count
    ]
    return reduce(vcat, strips)[1:n, 1:n]
end

# Blur without using pixels from outside the scene. The result is smaller than `x`.
function blur(x, k)
    padded = zeros(Float32, size(x))
    padded[axes(k)...] = k
    blurred = irfft(rfft(x) .* rfft(padded), size(x, 1))
    return blurred[size(k, 1):end, size(k, 2):end]
end

# Best PSNR over small shifts, without the borders.
function psnr(x, sharp)
    border = 40
    rows, cols = map(n -> (border + 1):(n - border), size(x))
    errors = [
        mean(abs2, view(x, rows, cols) .- view(sharp, rows .+ i, cols .+ j)) for
        i in -5:5, j in -5:5
    ]
    return -10 * log10(minimum(errors))
end

function similarity(k, kernel)
    shifts = Iterators.product(-8:8, -8:8)
    return maximum(s -> sum(circshift(k, s) .* kernel), shifts) / (norm(k) * norm(kernel))
end

function main(n, device)
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    to = device == "gpu" ? CuArray : identity
    rng = Xoshiro(1)
    kernel = Float64.(Gray.(load(joinpath(DATASET, "1", "kernel.tif"))))
    kernel ./= sum(kernel)
    margin = size(kernel, 1) - 1
    scene = sharp_scene(rng, n + margin)
    sharp = scene[(margin ÷ 2 + 1):(margin ÷ 2 + n), (margin ÷ 2 + 1):(margin ÷ 2 + n)]
    blurred = blur(scene, kernel)
    y = clamp.(blurred .+ Float32(NOISE) .* randn(rng, Float32, n, n), 0, 1)

    FFTW.set_num_threads(1)
    tiled = Tiled(HyperLaplacian(; λ=2000); to)
    blind(; options...) = PAM(; kernel_size=size(kernel), options...)
    # Compile first, so that the times below are those of the algorithms.
    small = y[1:1100, 1:1100]
    estimate_kernel(blind(; max_coarse=2, max_fine=2), small; to)
    deblur(tiled, small, kernel)

    seconds_kernel = @elapsed estimate = estimate_kernel(blind(), y; to)
    seconds_tiles = @elapsed x = deblur(tiled, y, estimate.kernel)
    reference = deblur(tiled, y, kernel)
    println("agreement of the patches: ", round.(estimate.similarity; digits=2))
    println(
        "similarity to the true kernel: ",
        round(similarity(estimate.kernel, kernel); digits=2),
    )
    println("| Side | Device | Kernel (s) | Tiles (s) | Blurred | Restored | True kernel |")
    @printf(
        "| %d | %s | %.1f | %.1f | %.1f | %.1f | %.1f |\n",
        n,
        device,
        seconds_kernel,
        seconds_tiles,
        psnr(y, sharp),
        psnr(x, sharp),
        psnr(reference, sharp)
    )
    return nothing
end

main(parse(Int, ARGS[1]), ARGS[2])
