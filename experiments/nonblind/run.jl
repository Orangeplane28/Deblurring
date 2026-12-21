using CSV: CSV
using DataFrames: DataFrame, combine, groupby
using Deblurring: HyperLaplacian, Wiener, deblur, from_linear, to_linear
using FFTW: FFTW
using FileIO: load
using ImageQualityIndexes: assess_psnr, assess_ssim
using Images: Gray, RGB, channelview, colorview

const DATASET = get(ENV, "DEBLURRING_DATASET", "")
const RESULTS = joinpath(@__DIR__, "results")
const IMAGES = 1:8
const NSR_VALUES = 10.0 .^ (-6:0.25:0)
const LAMBDA_VALUES = (100, 250, 500, 1000, 2000, 4000)

load_rgb(path) = Float64.(channelview(RGB.(load(path))))

function load_example(image)
    folder = joinpath(DATASET, string(image))
    # The sharp images are stored from 0 to 255, up to rounding.
    sharp = load_rgb(joinpath(folder, "groundtruth.tif")) ./ 255
    maximum(sharp) <= 1 + 1e-6 || error("image $image is not on a 0 to 255 scale")
    blurred = load_rgb(joinpath(folder, "blurry.tif"))
    kernel = Float64.(Gray.(load(joinpath(folder, "kernel.tif"))))
    return (; image, sharp, blurred, kernel)
end

function scores(x, sharp)
    return (;
        psnr=assess_psnr(x, sharp),
        ssim=assess_ssim(colorview(RGB, x), colorview(RGB, sharp)),
    )
end

make_method(name, value, boundary) =
    name == "Wiener" ? Wiener(value; boundary) : HyperLaplacian(; λ=value, boundary)

function run_one((example, linear, boundary, (name, value)))
    (; image, sharp, blurred, kernel) = example
    method = make_method(name, value, boundary)
    x = if linear
        from_linear(deblur(method, to_linear(blurred), kernel))
    else
        deblur(method, blurred, kernel)
    end
    return (; image, method=name, parameter=value, linear, boundary, scores(x, sharp)...)
end

function main()
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    FFTW.set_num_threads(1)
    examples = load_example.(IMAGES)
    parameters = [
        [("Wiener", nsr) for nsr in NSR_VALUES]
        [("HyperLaplacian", Float64(λ)) for λ in LAMBDA_VALUES]
    ]
    jobs = vec(
        collect(
            Iterators.product(examples, (false, true), (:periodic, :replicate), parameters)
        ),
    )
    rows = Vector{Any}(undef, length(jobs))
    Threads.@threads :greedy for i in eachindex(jobs)
        rows[i] = run_one(jobs[i])
    end
    raw = DataFrame(rows)
    keys = [:method, :linear, :boundary, :image]
    best = combine(group -> group[argmax(group.psnr), :], groupby(raw, keys))
    references = DataFrame([
        (; example.image, scores(example.blurred, example.sharp)...) for
        example in examples
    ])
    mkpath(RESULTS)
    CSV.write(joinpath(RESULTS, "raw.csv"), raw)
    CSV.write(joinpath(RESULTS, "best.csv"), best)
    CSV.write(joinpath(RESULTS, "blurred.csv"), references)
    return nothing
end

main()
