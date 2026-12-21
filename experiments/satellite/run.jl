# Test the methods for large images on a Sentinel-2 scene. Argument: `cpu` or `gpu`.
#
# Simulated blur: the scene is taken as sharp and blurred with a known kernel, so that the
# result can be measured. Natural blur: the kernel of the instrument is estimated from the
# scene as it is, and compared with its specification.
using CUDA: CUDA, CuArray
using Deblurring: HyperLaplacian, PAM, Tiled, deblur, estimate_kernel
using FFTW: FFTW
using LinearAlgebra: norm
using Printf: @printf
using Random: Xoshiro
using Statistics: mean

const NOISE = 0.005
const SOLVER = HyperLaplacian(; λ=2000)

include("scene.jl")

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
    shifts = Iterators.product(-7:7, -7:7)
    return maximum(s -> sum(circshift(k, s) .* kernel), shifts) / (norm(k) * norm(kernel))
end

# How much contrast is left in the finest pattern of vertical and horizontal stripes.
nyquist(k) = map(dim -> abs(sum(k .* cospi.(dim == 1 ? axes(k, 2)' : axes(k, 1)))), (1, 2))

function simulated(name, scene, kernel, to)
    margin = size(kernel, 1) - 1
    y = blur(scene, kernel)
    sharp = scene[(margin ÷ 2 + 1):(end - margin ÷ 2), (margin ÷ 2 + 1):(end - margin ÷ 2)]
    y .= clamp.(y .+ Float32(NOISE) .* randn(Xoshiro(1), Float32, size(y)), 0, 1)
    tiled = Tiled(SOLVER; to)
    seconds_kernel = @elapsed estimate = estimate_kernel(
        PAM(; kernel_size=size(kernel)), y; to
    )
    seconds_tiles = @elapsed x = deblur(tiled, y, estimate.kernel)
    restored = psnr(x, sharp)
    reference = psnr(deblur(tiled, y, kernel), sharp)
    @printf(
        "| %s | %.1f | %.1f | %.1f | %.2f | %.2f | %.0f | %.0f |\n",
        name,
        psnr(y, sharp),
        restored,
        reference,
        similarity(estimate.kernel, kernel),
        minimum(estimate.similarity),
        seconds_kernel,
        seconds_tiles,
    )
    return nothing
end

function main(device)
    isdir(FOLDER) || error("set SENTINEL_FOLDER to the folder with the Sentinel-2 bands")
    to = device == "gpu" ? CuArray : identity
    scene = load_band("B04")
    FFTW.set_num_threads(1)
    # Compile first, so that the times below are those of the algorithms.
    small = scene[1:1100, 1:1100]
    estimate_kernel(PAM(; kernel_size=(15, 15), max_coarse=2, max_fine=2), small; to)
    deblur(Tiled(SOLVER; to), small, make_kernel(1.0, 0, 0))

    println(
        "Red band, ",
        size(scene),
        "\n\n| Blur | Blurred | Restored | True kernel | ",
        "Kernel similarity | Lowest agreement | Kernel (s) | Tiles (s) |",
    )
    println("| :-- | --: | --: | --: | --: | --: | --: | --: |")
    simulated("Defocus", scene, make_kernel(1.5, 0, 0), to)
    simulated("Movement of 6 pixels", scene, make_kernel(0.8, 6, 30), to)

    println("\n| Kernel size | Agreement of the patches | Contrast at the finest detail |")
    println("| :-- | :-- | :-- |")
    for n in (5, 7)
        natural = estimate_kernel(PAM(; kernel_size=(n, n)), scene; to)
        println(
            "| $n | ",
            round.(natural.similarity; digits=2),
            " | ",
            round.(nyquist(natural.kernel); digits=2),
            " |",
        )
    end
    return nothing
end

main(ARGS[1])
