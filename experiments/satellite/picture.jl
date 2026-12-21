# Draw the pictures of the documentation, a part of the scene in natural colour:
# `satellite_simulated.png` with a simulated movement (blurred, restored, original) and
# `satellite_natural.png` as it is (original, restored). Argument: the folder to write to.
using Deblurring: HyperLaplacian, PAM, deblur, estimate_kernel, from_linear
using Random: Xoshiro

include("scene.jl")

const AREA = (5601, 9401)  # first row and column
const SIDE = 1024   # part of the scene that is deblurred
const SHOWN = 240   # part of it that is drawn
const ZOOM = 2

function write_png(path, image)
    channels, h, w = size(image)
    bytes = permutedims(round.(UInt8, 255 .* clamp.(image, 0, 1)), (3, 2, 1))
    ArchGDAL.create(
        "";
        driver=ArchGDAL.getdriver("MEM"),
        width=w,
        height=h,
        nbands=channels,
        dtype=UInt8,
    ) do memory
        foreach(c -> ArchGDAL.write!(memory, bytes[:, :, c], c), 1:channels)
        ArchGDAL.copy(memory; filename=path, driver=ArchGDAL.getdriver("PNG")) do _
        end
    end
    return nothing
end

function main(folder)
    rows, cols = map(first -> first:(first + SIDE + 13), AREA)
    scene = stack((load_band(b)[rows, cols] for b in ("B04", "B03", "B02")); dims=1)
    sharp = scene[:, 8:(end - 7), 8:(end - 7)]
    kernel = make_kernel(0.8, 6, 30)
    y = stack((blur(channel, kernel) for channel in eachslice(scene; dims=1)); dims=1)
    y .= clamp.(y .+ 0.005f0 .* randn(Xoshiro(1), Float32, size(y)), 0, 1)
    function restore(image, n)
        estimate = estimate_kernel(PAM(; kernel_size=(n, n)), image; n_patches=3).kernel
        return deblur(HyperLaplacian(; λ=2000), image, estimate)
    end

    start = (SIDE - SHOWN) ÷ 2
    part(image) = image[:, start .+ (1:SHOWN), start .+ (1:SHOWN)]
    enlarge(image) = repeat(image; inner=(1, ZOOM, ZOOM))
    draw(image) = enlarge(from_linear(clamp.(part(image) .* 1.4f0, 0, 1)))
    line = ones(Float32, 3, SHOWN * ZOOM, 6)
    simulated = cat(draw(y), line, draw(restore(y, 15)), line, draw(sharp); dims=3)
    natural = cat(draw(sharp), line, draw(restore(sharp, 7)); dims=3)
    write_png(joinpath(folder, "satellite_simulated.png"), simulated)
    write_png(joinpath(folder, "satellite_natural.png"), natural)
    return nothing
end

main(ARGS[1])
