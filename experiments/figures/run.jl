# Draw the figures of the documentation from the stored results and the photographs.
# Argument: the folder to write to.
using CSV: CSV
using CairoMakie
using DataFrames: DataFrame, nrow, sort!
using Deblurring: HyperLaplacian, PAM, deblur, from_linear, to_linear
using FFTW: FFTW
using FileIO: load
using Images: Gray, Images, RGB, channelview, colorview

const DATASET = get(ENV, "DEBLURRING_DATASET", "")
const EXPERIMENTS = joinpath(@__DIR__, "..")
const EDGE_FRACTION = 0.2  # the default of the package

const BLUE = "#257de0"
const ORANGE = "#f47230"
const GREY = "#8a8a8a"
const TEXT = "#191919"
const MUTED = "#666666"

function photograph_cases()
    folder = joinpath(EXPERIMENTS, "pam_tuning", "results")
    tuning = CSV.read(joinpath(folder, "tuning.csv"), DataFrame)
    default = PAM(; kernel_size=(3, 3))
    is_default(row) = all(
        name -> row[name] == getfield(default, name),
        (:λ0, :λmin, :edge_fraction, :kernel_threshold),
    )
    test = CSV.read(joinpath(folder, "test.csv"), DataFrame)
    return sort!(
        vcat(filter(is_default, tuning), filter(is_default, test)), [:image, :kernel_from]
    )
end

function levin_cases()
    cases = CSV.read(joinpath(EXPERIMENTS, "levin", "results", "results.csv"), DataFrame)
    return sort!(
        filter(row -> row.edge_fraction == EDGE_FRACTION, cases), [:image, :kernel]
    )
end

# One column for each case: the blurred image, the restored one and the best possible one.
function draw_cases(path, cases, title)
    figure = Figure(; size=(1000, 400), fontsize=15, textcolor=TEXT)
    # A gap between the images.
    x = [i + cases.image[i] - 1 for i in 1:nrow(cases)]
    centres = [
        sum(x[cases.image .== i]) / count(cases.image .== i) for i in unique(cases.image)
    ]
    axis = Axis(
        figure[2, 1];
        title,
        titlealign=:left,
        ylabel="PSNR (dB)",
        xticks=(centres, string.("Image ", unique(cases.image))),
        xticksvisible=false,
        xgridvisible=false,
        ygridcolor="#e6e6e6",
        topspinevisible=false,
        rightspinevisible=false,
        leftspinevisible=false,
        yticksvisible=false,
        xticklabelcolor=MUTED,
        yticklabelcolor=MUTED,
    )
    rangebars!(
        axis, x, cases.psnr_blurred, cases.psnr_final; color=(BLUE, 0.35), linewidth=3
    )
    options = (; strokecolor=:white, strokewidth=1.5)
    blurred = scatter!(axis, x, cases.psnr_blurred; color=GREY, markersize=11, options...)
    final = scatter!(axis, x, cases.psnr_final; color=BLUE, markersize=12, options...)
    limit = scatter!(
        axis, x, cases.psnr_true_kernel; color=ORANGE, marker=:hline, markersize=17
    )
    Legend(
        figure[1, 1],
        [blurred, final, limit],
        ["Blurred", "Restored, kernel estimated", "Restored, true kernel"];
        orientation=:horizontal,
        framevisible=false,
        halign=:left,
        padding=0,
    )
    save(path, figure; px_per_unit=2)
    return nothing
end

load_rgb(path) = Float64.(channelview(RGB.(load(path))))

function restore_photograph(image)
    folder = joinpath(DATASET, string(image))
    sharp = load_rgb(joinpath(folder, "groundtruth.tif")) ./ 255
    blurred = load_rgb(joinpath(folder, "blurry.tif"))
    kernel = Float64.(Gray.(load(joinpath(folder, "kernel.tif"))))
    y = to_linear(blurred)
    _, estimated = deblur(PAM(; kernel_size=size(kernel)), y)
    restored = from_linear(deblur(HyperLaplacian(; λ=2000), y, estimated))
    return (; image, blurred, restored, sharp, kernel, estimated)
end

# All photographs with their own blur, whether they work or not.
function draw_photographs(path, examples, cases)
    figure = Figure(; size=(860, 60 + 215 * length(examples)), fontsize=15, textcolor=TEXT)
    titles = ("Blurred", "Restored", "Original", "True\nkernel", "Estimated\nkernel")
    for (column, title) in enumerate(titles)
        Label(figure[0, column], title; font=:bold, tellwidth=false)
    end
    for (row, example) in enumerate(examples)
        case = only(
            filter(c -> c.image == example.image && c.kernel_from == example.image, cases)
        )
        captions = (case.psnr_blurred, case.psnr_final, nothing, nothing, nothing)
        panels = (
            colorview.(
                RGB,
                clamp.(a, 0, 1) for a in (example.blurred, example.restored, example.sharp)
            )...,
            Gray.(example.kernel ./ maximum(example.kernel)),
            Gray.(example.estimated ./ maximum(example.estimated)),
        )
        for (column, (panel, caption)) in enumerate(zip(panels, captions))
            axis = Axis(
                figure[row, column];
                aspect=DataAspect(),
                xlabel=caption === nothing ? "" : "$(round(caption; digits=1)) dB",
                xlabelcolor=MUTED,
            )
            image!(axis, rotr90(panel); interpolate=false)
            hidedecorations!(axis; label=false)
            hidespines!(axis)
        end
        Label(figure[row, 0], string(example.image); font=:bold)
    end
    foreach(column -> colsize!(figure.layout, column, Fixed(210)), 1:3)
    foreach(column -> colsize!(figure.layout, column, Fixed(80)), 4:5)
    foreach(row -> rowsize!(figure.layout, row, Fixed(210)), eachindex(examples))
    colgap!(figure.layout, 8)
    rowgap!(figure.layout, 6)
    resize_to_layout!(figure)
    save(path, figure; px_per_unit=1.25)
    return nothing
end

function main(folder)
    isdir(DATASET) || error("set DEBLURRING_DATASET to the dataset folder")
    FFTW.set_num_threads(1)
    photographs = photograph_cases()
    draw_cases(
        joinpath(folder, "cases_photographs.png"),
        photographs,
        "Photographs, each with several kernels. Images 5 to 8 were not used for tuning",
    )
    draw_cases(
        joinpath(folder, "cases_levin.png"),
        levin_cases(),
        "Images of Levin et al., each with 8 kernels. Images 3 and 4 were not used for tuning",
    )
    examples = Vector{Any}(undef, 8)
    Threads.@threads for image in 1:8
        examples[image] = restore_photograph(image)
    end
    draw_photographs(joinpath(folder, "example.png"), examples[[1, 5]], photographs)
    draw_photographs(joinpath(folder, "photographs_1_to_4.png"), examples[1:4], photographs)
    draw_photographs(joinpath(folder, "photographs_5_to_8.png"), examples[5:8], photographs)
    return nothing
end

main(ARGS[1])
