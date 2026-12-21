# Loading and blurring of the scene, shared by `run.jl` and `picture.jl`.
using ArchGDAL: ArchGDAL
using FFTW: irfft, rfft
using Statistics: quantile

const FOLDER = get(ENV, "SENTINEL_FOLDER", "")

# Reflectance scaled so that 99.9% of the pixels are below 1. This keeps it linear.
function load_band(name)
    path = joinpath(FOLDER, name * ".tif")
    values = permutedims(ArchGDAL.read(data -> ArchGDAL.read(data, 1), path))
    low, high = quantile(vec(values[1:8:end, 1:8:end]), (0.0005, 0.999))
    return clamp.(Float32.((values .- low) ./ (high - low)), 0.0f0, 1.0f0)
end

# Optical blur, alone or together with a movement of the satellite along a line.
function make_kernel(σ, length, angle; n=15)
    kernel = zeros(n, n)
    centre = (n + 1) / 2
    for t in range(-length / 2, length / 2; step=0.05), j in 1:n, i in 1:n
        di, dj = i - centre - t * sind(angle), j - centre - t * cosd(angle)
        kernel[i, j] += exp(-(di^2 + dj^2) / (2 * σ^2))
    end
    return kernel ./ sum(kernel)
end

function blur(x, k)
    padded = zeros(Float32, size(x))
    padded[axes(k)...] = k
    blurred = irfft(rfft(x) .* rfft(padded), size(x, 1))
    return blurred[size(k, 1):end, size(k, 2):end]
end
