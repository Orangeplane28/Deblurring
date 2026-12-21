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

function synthetic_image(n)
    [0.5 + 0.3 * sinpi(2 * (c * i + 2j) / n) for c in 1:3, i in 1:n, j in 1:n]
end
box_kernel(m) = fill(1 / m^2, m, m)

function pam(m)
    return PAM(;
        kernel_size=(m, m), stop=0, max_coarse=PAM_ITERATIONS, max_fine=PAM_ITERATIONS
    )
end

function measure(n, m)
    y, k = synthetic_image(n), box_kernel(m)
    return map(
        median,
        (
            @benchmark(deblur(Wiener(1e-2), $y, $k), seconds = 1),
            @benchmark(deblur(HyperLaplacian(; λ=2000), $y, $k), seconds = 1),
            @benchmark(deblur($(pam(m)), $y), seconds = 1),
        ),
    )
end

function print_table(title, results, value)
    println("\n", title, "\n")
    println("| Image | Kernel | Wiener | HyperLaplacian | PAM |")
    println("| --- | --- | --: | --: | --: |")
    for ((n, m), trials) in results
        @printf("| %d×%d | %d×%d | %.1f | %.1f | %.1f |\n", n, n, m, m, value.(trials)...)
    end
    return nothing
end

results = [(n, m) => measure(n, m) for m in KERNEL_SIZES, n in IMAGE_SIZES]
print_table("Time in milliseconds:", results, trial -> trial.time / 1e6)
print_table("Memory in megabytes:", results, trial -> trial.memory / 2^20)
