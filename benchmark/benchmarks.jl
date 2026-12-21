# Time and memory of each method on synthetic colour images. PAM runs a fixed number of
# iterations, so its times do not depend on when it converges.
using BenchmarkTools: @benchmark, median
using Deblurring: HyperLaplacian, PAM, Wiener, deblur
using FFTW: FFTW
using Printf: @printf

const IMAGE_SIZES = (64, 128, 256)
const KERNEL_SIZES = (9, 19)
const PAM_ITERATIONS = 20

FFTW.set_num_threads(1)

synthetic_image(n) = [0.5 + 0.3 * sinpi(2 * (c * i + 2j) / n) for c in 1:3, i in 1:n, j in 1:n]
box_kernel(m) = fill(1 / m^2, m, m)

function pam(m)
    return PAM(;
        kernel_size=(m, m), stop=0, max_coarse=PAM_ITERATIONS, max_fine=PAM_ITERATIONS
    )
end

function report(name, n, m, trial)
    result = median(trial)
    @printf("| %s | %d | %d | %.1f | %.1f |\n", name, n, m, result.time / 1e6, result.memory / 2^20)
    return nothing
end

println("| Method | Image size | Kernel size | Time (ms) | Memory (MB) |")
println("| --- | --- | --- | --- | --- |")
for n in IMAGE_SIZES, m in KERNEL_SIZES
    y, k = synthetic_image(n), box_kernel(m)
    report("Wiener", n, m, @benchmark deblur(Wiener(1e-2), $y, $k) seconds = 1)
    report("HyperLaplacian", n, m, @benchmark deblur(HyperLaplacian(; λ=2000), $y, $k) seconds = 1)
    report("PAM, $PAM_ITERATIONS iterations per level", n, m, @benchmark deblur($(pam(m)), $y) seconds = 1)
end
