using CSV: CSV
using DataFrames: DataFrame
using Deblurring: HyperLaplacian, PAM, deblur
using FFTW: FFTW
using LinearAlgebra: norm
using MAT: matread

const DATASET = get(ENV, "LEVIN_DATASET", "")
const RESULTS = joinpath(@__DIR__, "results")
const EDGE_FRACTIONS = (0.2, 0.5)
const FINAL_LAMBDA = 2000

# As in the evaluation of Levin et al.: 15 pixels are cut from every side, and the error is
# the lowest over shifts up to 5 pixels in steps of a quarter pixel.
const BORDER = 15
const MAX_SHIFT = 5

function load_example(image, kernel)
    data = matread(joinpath(DATASET, "im0$(image)_ker0$(kernel).mat"))
    # The kernels are stored for a correlation. The package uses a convolution.
    return (;
        image, kernel_index=kernel, y=data["y"], sharp=data["x"], kernel=reverse(data["f"])
    )
end

# Values of `x` at shifted positions, by cubic interpolation.
function interpolate(x, rows, cols, shift)
    result = x
    for (dim, range, t) in ((1, rows, shift[1]), (2, cols, shift[2]))
        base = floor(Int, t)
        t -= base
        weights = (
            (-t^3 + 2t^2 - t) / 2,
            (3t^3 - 5t^2 + 2) / 2,
            (-3t^3 + 4t^2 + t) / 2,
            (t^3 - t^2) / 2,
        )
        result = sum(
            w .* selectdim(result, dim, range .+ (base + offset)) for
            (w, offset) in zip(weights, -1:2)
        )
    end
    return result
end

function squared_error(x, sharp)
    rows, cols = map(n -> (BORDER + 1):(n - BORDER), size(sharp))
    reference = sharp[rows, cols]
    distance(shift) = sum(abs2, interpolate(x, rows, cols, shift) .- reference)
    whole = argmin(
        distance, Iterators.product((-MAX_SHIFT):MAX_SHIFT, (-MAX_SHIFT):MAX_SHIFT)
    )
    parts = Iterators.product(-0.75:0.25:0.75, -0.75:0.25:0.75)
    return minimum(part -> distance(whole .+ part), parts)
end

function run_example(example, edge_fraction)
    (; image, kernel_index, y, sharp, kernel) = example
    psnr(error) = 10 * log10(prod(size(sharp) .- 2 * BORDER) / error)
    final_error(k) = squared_error(deblur(HyperLaplacian(; λ=FINAL_LAMBDA), y, k), sharp)
    timed = @timed deblur(PAM(; kernel_size=size(kernel), edge_fraction), y)
    estimated = last(timed.value)
    error, true_kernel_error = final_error(estimated), final_error(kernel)
    shifts = Iterators.product(-8:8, -8:8)
    similarity = maximum(s -> sum(circshift(estimated, s) .* kernel), shifts)
    return (;
        image,
        kernel=kernel_index,
        edge_fraction,
        psnr_blurred=psnr(squared_error(y, sharp)),
        psnr_final=psnr(error),
        psnr_true_kernel=psnr(true_kernel_error),
        error_ratio=error / true_kernel_error,
        kernel_similarity=similarity / (norm(estimated) * norm(kernel)),
        seconds=timed.time,
    )
end

function main()
    isdir(DATASET) || error("set LEVIN_DATASET to the folder with the .mat files")
    FFTW.set_num_threads(1)
    mkpath(RESULTS)
    cases = vec([
        (image, kernel, edge_fraction) for
        kernel in 1:8, image in 1:4, edge_fraction in EDGE_FRACTIONS
    ])
    rows = Vector{Any}(undef, length(cases))
    Threads.@threads :greedy for i in eachindex(cases)
        image, kernel, edge_fraction = cases[i]
        rows[i] = run_example(load_example(image, kernel), edge_fraction)
    end
    CSV.write(joinpath(RESULTS, "results.csv"), DataFrame([row for row in rows]))
    return nothing
end

main()
