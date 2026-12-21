using CSV: CSV
using DataFrames: DataFrame, combine, groupby
using Deblurring: HyperLaplacian, PAM, deblur
using FFTW: FFTW
using FileIO: load
using ImageQualityIndexes: assess_psnr, assess_ssim
using Images: Gray, RGB, channelview, colorview
using LinearAlgebra: dot, norm
using Statistics: mean

const DATASET = get(ENV, "DEBLURRING_DATASET", "")
const RESULTS = joinpath(@__DIR__, "results")
const TUNING_IMAGES = 1:4
const TEST_IMAGES = 5:8

const EPS_X = (0.2, 0.5, 1.0)
const LAMBDA_0 = (0.005, 0.02, 0.1)
# The kernel step times the number of pixels, because the gradient is a sum over pixels.
const EPS_K_PIXELS = (1.0, 3.0, 10.0)
# The defaults of `PAM` before this experiment.
const PREVIOUS_DEFAULTS = (ϵ_x=0.05, λ0=2.0, ϵ_k_pixels=5e-7 * 256^2)
const ITERATIONS = (max_coarse=150, max_fine=300)
const FINAL_LAMBDAS = (100, 500, 2000)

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
    return (; image, sharp, blurred, kernel=kernel ./ sum(kernel))
end

function scores(x, sharp)
    _, h, w = size(x)
    s = MAX_SHIFT
    rows, cols = (1 + s):(h - s), (1 + s):(w - s)
    core = x[:, rows, cols]
    shifted(a, b) = view(sharp, :, rows .+ a, cols .+ b)
    psnr, best = findmax(
        shift -> assess_psnr(core, shifted(shift...)), vec([(a, b) for a in -s:s, b in -s:s])
    )
    a, b = vec([(a, b) for a in -s:s, b in -s:s])[best]
    ssim = assess_ssim(colorview(RGB, core), colorview(RGB, sharp[:, rows .+ a, cols .+ b]))
    return psnr, ssim
end

# Largest cosine similarity between the kernels over shifts.
function kernel_similarity(k, kernel)
    s = MAX_SHIFT
    return maximum(
        dot(circshift(k, (a, b)), kernel) for a in -s:s, b in -s:s
    ) / (norm(k) * norm(kernel))
end

function run_setting(example, setting)
    (; image, sharp, blurred, kernel) = example
    pixels = size(blurred, 2) * size(blurred, 3)
    method = PAM(;
        kernel_size=size(kernel),
        λ0=setting.λ0,
        ϵ_x=setting.ϵ_x,
        ϵ_k=setting.ϵ_k_pixels / pixels,
        stop=0,
        ITERATIONS...,
    )
    timed = @timed deblur(method, blurred)
    x, k = timed.value
    psnr, ssim = scores(x, sharp)
    final = map(FINAL_LAMBDAS) do λ
        first(scores(deblur(HyperLaplacian(; λ), blurred, k), sharp))
    end
    return (;
        image,
        setting...,
        ITERATIONS...,
        psnr,
        ssim,
        kernel_similarity=kernel_similarity(k, kernel),
        (Symbol(:psnr_final_, λ) => p for (λ, p) in zip(FINAL_LAMBDAS, final))...,
        seconds=timed.time,
        megabytes=timed.bytes / 2^20,
    )
end

# Scores that do not depend on PAM: the blurred image, and the final step with the true
# kernel.
function reference_scores(example)
    (; image, sharp, blurred, kernel) = example
    psnr_blurred, ssim_blurred = scores(blurred, sharp)
    known = map(FINAL_LAMBDAS) do λ
        first(scores(deblur(HyperLaplacian(; λ), blurred, kernel), sharp))
    end
    return (;
        image,
        psnr_blurred,
        ssim_blurred,
        (Symbol(:psnr_true_kernel_, λ) => p for (λ, p) in zip(FINAL_LAMBDAS, known))...,
    )
end

# Run every setting on every example. Each row is written as soon as it is ready, and rows
# that are already in the file are not computed again.
function run_all(examples, settings, path)
    key(row) = (row.image, row.ϵ_x, row.λ0, row.ϵ_k_pixels)
    finished = isfile(path) ? Set(key.(eachrow(CSV.read(path, DataFrame)))) : Set()
    jobs = [
        (example, setting) for setting in settings, example in examples if
        !(key((; example.image, setting...)) in finished)
    ]
    file_lock = ReentrantLock()
    Threads.@threads :greedy for (example, setting) in jobs
        row = run_setting(example, setting)
        lock(file_lock) do
            CSV.write(path, DataFrame([row]); append=isfile(path))
        end
    end
    table = sort!(CSV.read(path, DataFrame), [:image, :ϵ_x, :λ0, :ϵ_k_pixels])
    CSV.write(path, table)
    return table
end

# The setting with the highest mean of `column` over the images in `table`.
function best_setting(table, column)
    means = combine(groupby(table, [:ϵ_x, :λ0, :ϵ_k_pixels]), column => mean => :score)
    row = means[argmax(means.score), :]
    return (ϵ_x=row.ϵ_x, λ0=row.λ0, ϵ_k_pixels=row.ϵ_k_pixels)
end

function main()
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    FFTW.set_num_threads(1)
    mkpath(RESULTS)
    tuning = load_example.(TUNING_IMAGES)
    test = load_example.(TEST_IMAGES)
    CSV.write(
        joinpath(RESULTS, "references.csv"), DataFrame(reference_scores.([tuning; test]))
    )

    grid = vec([
        (ϵ_x=a, λ0=b, ϵ_k_pixels=c) for a in EPS_X, b in LAMBDA_0, c in EPS_K_PIXELS
    ])
    tuned = run_all(tuning, [grid; PREVIOUS_DEFAULTS], joinpath(RESULTS, "tuning.csv"))

    columns = [:psnr; [Symbol(:psnr_final_, λ) for λ in FINAL_LAMBDAS]]
    chosen = unique([PREVIOUS_DEFAULTS; [best_setting(tuned, column) for column in columns]])
    run_all(test, chosen, joinpath(RESULTS, "test.csv"))
    return nothing
end

main()
