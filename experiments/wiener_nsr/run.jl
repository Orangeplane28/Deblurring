using CSV: CSV
using DataFrames: DataFrame, combine, groupby
using Deblurring: Wiener, deblur
using FileIO: load
using ImageQualityIndexes: assess_psnr, assess_ssim
using Images: Gray, RGB, channelview, colorview

const DATASET = get(ENV, "DEBLURRING_DATASET", "")
const RESULTS = joinpath(@__DIR__, "results")
const IMAGES = 1:8
const NSR_VALUES = 10.0 .^ (-6:0.25:0)

# The sharp images are stored from 0 to 255, up to rounding, and the blurred images from 0
# to 1.
const SHARP_SCALE = 255.0

load_rgb(path) = Float64.(channelview(RGB.(load(path))))

function load_example(image)
    folder = joinpath(DATASET, string(image))
    sharp = load_rgb(joinpath(folder, "groundtruth.tif")) ./ SHARP_SCALE
    blurred = load_rgb(joinpath(folder, "blurry.tif"))
    kernel = Float64.(Gray.(load(joinpath(folder, "kernel.tif"))))
    for (name, values) in (("sharp", sharp), ("blurred", blurred))
        low, high = extrema(values)
        0 <= low && 0.1 < high <= 1 + 1e-6 ||
            error("image $image: $name values are in [$low, $high], expected [0, 1]")
    end
    return sharp, blurred, kernel
end

function scores(x, sharp)
    return (;
        psnr=assess_psnr(x, sharp),
        ssim=assess_ssim(colorview(RGB, x), colorview(RGB, sharp)),
    )
end

function main()
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    rows = NamedTuple[]
    for image in IMAGES
        sharp, blurred, kernel = load_example(image)
        baseline = scores(blurred, sharp)
        for nsr in NSR_VALUES
            restored = scores(deblur(Wiener(nsr), blurred, kernel), sharp)
            push!(
                rows,
                (;
                    image,
                    nsr,
                    restored...,
                    psnr_blurred=baseline.psnr,
                    ssim_blurred=baseline.ssim,
                ),
            )
        end
        @info "Image $image done"
    end

    raw = DataFrame(rows)
    best = combine(group -> group[argmax(group.psnr), :], groupby(raw, :image))
    mkpath(RESULTS)
    CSV.write(joinpath(RESULTS, "raw.csv"), raw)
    CSV.write(joinpath(RESULTS, "best.csv"), best)
    return nothing
end

main()
