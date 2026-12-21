# Time of the methods on the CPU and on an NVIDIA GPU, for square grayscale images and a
# 19×19 kernel. PAM runs 10 iterations on each pyramid level. From the repository root:
#
#     julia --project=test/gpu benchmark/gpu.jl
using CUDA: CUDA, CuArray
using Deblurring: HyperLaplacian, PAM, deblur

const KERNEL = fill(1 / 19^2, 19, 19)

run_method(method::PAM, y) = deblur(method, y)
run_method(method, y) = deblur(method, y, KERNEL)

# Shortest of two runs after one to compile, in milliseconds.
function milliseconds(method, y)
    run_method(method, y)
    return round(
        Int, 1000 * minimum(@elapsed(CUDA.@sync run_method(method, y)) for _ in 1:2)
    )
end

println("| Method | Image size | CPU (ms) | GPU (ms) | Speedup |")
println("| --- | --- | --- | --- | --- |")
for (name, method) in (
    "HyperLaplacian" => HyperLaplacian(; λ=2000),
    "PAM, 10 iterations per level" =>
        PAM(; kernel_size=size(KERNEL), max_coarse=10, max_fine=10),
)
    for n in (256, 512, 1024, 2048)
        y = [0.5 + 0.3 * sinpi(2 * (i + 2j) / 64) * cospi(i * j / n) for i in 1:n, j in 1:n]
        cpu, gpu = milliseconds(method, y), milliseconds(method, CuArray(Float32.(y)))
        println("| $name | $n | $cpu | $gpu | $(round(cpu / gpu; digits=1)) |")
    end
end
