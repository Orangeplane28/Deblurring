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

const LAMBDA_0 = (0.01, 0.03, 0.1)
const LAMBDA_MIN = (0.0006, 0.002, 0.005)
const EDGE_FRACTIONS = (0.2, 0.5, 1.0)
const KERNEL_THRESHOLDS = (0.0, 0.05, 0.1)
const FINAL_LAMBDA = 2000

# Besides its own blur, each sharp image is combined with the kernels of other images.
const TUNING_OFFSETS = (2, 5)
const TEST_OFFSETS = 1:5
const NOISE = sqrt(5) / 255

# Blind deblurring cannot recover the position of the image, so scores are the best over
# shifts up to this many pixels, in steps of a quarter pixel, without the borders.
const MAX_SHIFT = 8

const PARAMETERS = [:λ0, :λmin, :edge_fraction, :kernel_threshold]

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
        imfilter(channel, reflect(centered(kernel))) for
        channel in eachslice(linear; dims=1)
    )
    blurred = permutedims(blurred, (3, 1, 2))
    noise = NOISE .* randn(Xoshiro(10 * example.image + other.image), size(blurred))
    encoded = clamp.(from_linear(clamp.(blurred, 0, 1)) .+ noise, 0, 1)
    # Keep the part that does not depend on pixels outside the sharp image.
    rows, cols = map((n, m) -> (m ÷ 2 + 1):(n - m ÷ 2), size(blurred)[2:3], size(kernel))
    return (;
        example.image,
        kernel_from=other.image,
        sharp=example.sharp[:, rows, cols],
        blurred=round.(encoded[:, rows, cols] .* 255) ./ 255,
        kernel,
    )
end

# Values of `x` at `rows .+ shift[1]` and `cols .+ shift[2]`, by cubic interpolation. Each part
# of the shift is below one pixel.
function interpolate(x, rows, cols, shift)
    result = x
    for (dim, range, t) in ((2, rows, shift[1]), (3, cols, shift[2]))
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

function scores(x, sharp)
    _, h, w = size(x)
    s = MAX_SHIFT
    rows, cols = (1 + s):(h - s), (1 + s):(w - s)
    core = x[:, rows, cols]
    shifted((a, b)) = view(sharp, :, rows .+ a, cols .+ b)
    whole = argmax(
        shift -> assess_psnr(core, shifted(shift)), Iterators.product((-s):s, (-s):s)
    )
    reference = collect(shifted(whole))
    parts = collect(Iterators.product(-0.75:0.25:0.75, -0.75:0.25:0.75))
    psnr, i = findmax(
        shift -> assess_psnr(interpolate(x, rows, cols, shift), reference), parts
    )
    best = interpolate(x, rows, cols, parts[i])
    ssim = assess_ssim(colorview(RGB, clamp.(best, 0, 1)), colorview(RGB, reference))
    return (; psnr, ssim)
end

# Largest cosine similarity between the kernels over shifts.
function kernel_similarity(k, kernel)
    s = MAX_SHIFT
    return maximum(dot(circshift(k, (a, b)), kernel) for a in (-s):s, b in (-s):s) /
           (norm(k) * norm(kernel))
end

function final_image(blurred, kernel)
    from_linear(deblur(HyperLaplacian(; λ=FINAL_LAMBDA), to_linear(blurred), kernel))
end

function run_setting(example, setting)
    (; image, kernel_from, sharp, blurred, kernel) = example
    method = PAM(; kernel_size=size(kernel), setting...)
    timed = @timed deblur(method, to_linear(blurred))
    x, k = timed.value
    before = scores(blurred, sharp)
    pam = scores(from_linear(x), sharp)
    final = scores(final_image(blurred, k), sharp)
    reference = scores(final_image(blurred, kernel), sharp)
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
        psnr_true_kernel=reference.psnr,
        # Ratio of the squared errors, as in Levin et al. and in the paper on PAM.
        error_ratio=10^((reference.psnr - final.psnr) / 10),
        seconds=timed.time,
    )
end

# Run every setting on every example. Each row is written as soon as it is ready, and rows
# that are already in the file are not computed again.
function run_all(examples, settings, path)
    key(row) = (row.image, row.kernel_from, (row[name] for name in PARAMETERS)...)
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
    table = sort!(CSV.read(path, DataFrame), [:image, :kernel_from, PARAMETERS...])
    CSV.write(path, table)
    return table
end

# The setting with the highest mean PSNR of the final image.
function best_setting(table)
    means = combine(groupby(table, PARAMETERS), :psnr_final => mean => :score)
    row = means[argmax(means.score), :]
    return NamedTuple(name => row[name] for name in PARAMETERS)
end

function main()
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    FFTW.set_num_threads(1)
    mkpath(RESULTS)
    originals = load_example.(1:8)
    examples(images, offsets) = [
        originals[images]
        vec([
            combine_examples(originals[i], originals[mod1(i + offset, 8)]) for
            i in images, offset in offsets
        ])
    ]
    tuning = examples(TUNING_IMAGES, TUNING_OFFSETS)
    test = examples(TEST_IMAGES, TEST_OFFSETS)

    # First the prior weights, then the share of edges, then the threshold.
    path = joinpath(RESULTS, "tuning.csv")
    chosen = (; λ0=0.03, λmin=0.002, edge_fraction=0.5, kernel_threshold=0.05)
    for grid in (
        vec([(; λ0, λmin) for λ0 in LAMBDA_0, λmin in LAMBDA_MIN]),
        [(; edge_fraction) for edge_fraction in EDGE_FRACTIONS],
        [(; kernel_threshold) for kernel_threshold in KERNEL_THRESHOLDS],
    )
        chosen = best_setting(
            run_all(tuning, [merge(chosen, change) for change in grid], path)
        )
    end
    @info "Chosen setting" chosen
    # 0.2 is the default of the package. It is better on the images of `experiments/levin`.
    settings = unique([chosen, merge(chosen, (; edge_fraction=0.2))])
    run_all(test, settings, joinpath(RESULTS, "test.csv"))
    return nothing
end

main()
