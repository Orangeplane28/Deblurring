using CSV: CSV
using DataFrames: DataFrame, combine, groupby
using Deblurring: HyperLaplacian, PAM, deblur, from_linear, to_linear
using FFTW: FFTW
using FileIO: load
using ImageFiltering: centered, imfilter, reflect
using ImageQualityIndexes: assess_psnr, assess_ssim
using Images: Gray, RGB, channelview, colorview
using LinearAlgebra: dot, norm
using Random: Xoshiro
using Statistics: mean

const DATASET = get(ENV, "DEBLURRING_DATASET", "")
const RESULTS = joinpath(@__DIR__, "results")
const TUNING_IMAGES = 1:4
const TEST_IMAGES = 5:8

const LAMBDA_0 = (0.05, 0.1, 0.2)
const LAMBDA_MIN = (0.002, 0.005, 0.01)
const EDGE_FRACTIONS = (0.5, 0.2)
const FINAL_LAMBDA = 2000

# Besides its own blur, each sharp image is combined with the kernels of two other images.
const KERNEL_OFFSETS = (2, 5)
const NOISE = sqrt(5) / 255

# Blind deblurring cannot recover the position of the image, so scores are the best over
# shifts up to this many pixels, without the borders.
const MAX_SHIFT = 8

load_rgb(path) = Float64.(channelview(RGB.(load(path))))

function load_example(image)
    folder = joinpath(DATASET, string(image))
    sharp = load_rgb(joinpath(folder, "groundtruth.tif")) ./ 255
    maximum(sharp) <= 1 + 1e-6 || error("image $image is not on a 0 to 255 scale")
    kernel = Float64.(Gray.(load(joinpath(folder, "kernel.tif"))))
    blurred = load_rgb(joinpath(folder, "blurry.tif"))
    return (; image, kernel_from=image, sharp, blurred, kernel=kernel ./ sum(kernel))
end

# Blur the sharp image of one example with the kernel of another, in linear light, and then
# add noise and round to 8 bits as the authors of the dataset did.
function combine_examples(example, other)
    (; kernel) = other
    linear = to_linear(example.sharp)
    blurred = stack(
        imfilter(channel, reflect(centered(kernel))) for channel in eachslice(linear; dims=1)
    )
    blurred = permutedims(blurred, (3, 1, 2))
    noise = NOISE .* randn(Xoshiro(10 * example.image + other.image), size(blurred))
    encoded = clamp.(from_linear(clamp.(blurred, 0, 1)) .+ noise, 0, 1)
    # Keep the part that does not depend on pixels outside the sharp image.
    rows, cols = map(
        (n, m) -> (m ÷ 2 + 1):(n - m ÷ 2), size(blurred)[2:3], size(kernel)
    )
    return (;
        example.image,
        kernel_from=other.image,
        sharp=example.sharp[:, rows, cols],
        blurred=round.(encoded[:, rows, cols] .* 255) ./ 255,
        kernel,
    )
end

function scores(x, sharp)
    _, h, w = size(x)
    s = MAX_SHIFT
    rows, cols = (1 + s):(h - s), (1 + s):(w - s)
    core = x[:, rows, cols]
    shifts = vec([(a, b) for a in -s:s, b in -s:s])
    shifted((a, b)) = view(sharp, :, rows .+ a, cols .+ b)
    psnr, best = findmax(shift -> assess_psnr(core, shifted(shift)), shifts)
    ssim = assess_ssim(colorview(RGB, core), colorview(RGB, collect(shifted(shifts[best]))))
    return (; psnr, ssim)
end

# Largest cosine similarity between the kernels over shifts.
function kernel_similarity(k, kernel)
    s = MAX_SHIFT
    return maximum(dot(circshift(k, (a, b)), kernel) for a in -s:s, b in -s:s) /
           (norm(k) * norm(kernel))
end

final_image(blurred, kernel) =
    from_linear(deblur(HyperLaplacian(; λ=FINAL_LAMBDA), to_linear(blurred), kernel))

function run_setting(example, setting)
    (; image, kernel_from, sharp, blurred, kernel) = example
    method = PAM(; kernel_size=size(kernel), setting...)
    timed = @timed deblur(method, to_linear(blurred))
    x, k = timed.value
    before = scores(blurred, sharp)
    pam = scores(from_linear(x), sharp)
    final = scores(final_image(blurred, k), sharp)
    return (;
        image,
        kernel_from,
        setting...,
        psnr_blurred=before.psnr,
        ssim_blurred=before.ssim,
        psnr_pam=pam.psnr,
        ssim_pam=pam.ssim,
        kernel_similarity=kernel_similarity(k, kernel),
        psnr_final=final.psnr,
        ssim_final=final.ssim,
        psnr_true_kernel=scores(final_image(blurred, kernel), sharp).psnr,
        seconds=timed.time,
    )
end

# Run every setting on every example. Each row is written as soon as it is ready, and rows
# that are already in the file are not computed again.
function run_all(examples, settings, path)
    key(row) = (row.image, row.kernel_from, row.λ0, row.λmin, row.edge_fraction)
    finished = isfile(path) ? Set(key.(eachrow(CSV.read(path, DataFrame)))) : Set()
    jobs = [
        (example, setting) for setting in settings, example in examples if
        !(key((; example.image, example.kernel_from, setting...)) in finished)
    ]
    file_lock = ReentrantLock()
    Threads.@threads :greedy for (example, setting) in jobs
        row = run_setting(example, setting)
        lock(file_lock) do
            CSV.write(path, DataFrame([row]); append=isfile(path))
        end
    end
    table = sort!(CSV.read(path, DataFrame), [:image, :kernel_from, :λ0, :λmin, :edge_fraction])
    CSV.write(path, table)
    return table
end

# The setting with the highest mean PSNR.
function best_setting(table)
    means = combine(groupby(table, [:λ0, :λmin, :edge_fraction]), :psnr_pam => mean => :score)
    row = means[argmax(means.score), :]
    return (; row.λ0, row.λmin, row.edge_fraction)
end

function main()
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    FFTW.set_num_threads(1)
    mkpath(RESULTS)
    originals = load_example.(1:8)
    examples = [
        originals
        vec([
            combine_examples(originals[i], originals[mod1(i + offset, 8)]) for i in 1:8,
            offset in KERNEL_OFFSETS
        ])
    ]
    tuning = filter(example -> example.image in TUNING_IMAGES, examples)
    test = filter(example -> example.image in TEST_IMAGES, examples)

    # First the prior weights, with all edges. Then the share of edges.
    path = joinpath(RESULTS, "tuning.csv")
    grid = vec([
        (; λ0, λmin, edge_fraction=1.0) for λ0 in LAMBDA_0, λmin in LAMBDA_MIN
    ])
    weights = best_setting(run_all(tuning, grid, path))
    fractions = [(; weights.λ0, weights.λmin, edge_fraction) for edge_fraction in EDGE_FRACTIONS]
    chosen = best_setting(run_all(tuning, fractions, path))
    @info "Chosen setting" chosen
    run_all(test, unique([weights, chosen]), joinpath(RESULTS, "test.csv"))
    return nothing
end

main()
