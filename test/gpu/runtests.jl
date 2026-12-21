# Compares results on an NVIDIA GPU with the CPU. Not part of the normal tests, because it
# needs a GPU. From the repository root:
#
#     julia --project=test/gpu -e "using Pkg; Pkg.instantiate()"
#     julia --project=test/gpu test/gpu/runtests.jl

using CUDA: CUDA, CuArray
using Deblurring: HyperLaplacian, PAM, Tiled, Wiener, deblur, estimate_kernel
using LinearAlgebra: norm
using Random: Xoshiro
using Test: @test, @testset

include("../synthetic.jl")

CUDA.functional() || error("no working NVIDIA GPU")
CUDA.allowscalar(false)

difference(a, b) = norm(Array(a) .- b) / norm(b)

@testset "GPU" begin
    rng = Xoshiro(1)
    k = random_kernel(rng, 7, 9)
    for y in
        (periodic_blur(periodic_image(3, 64, 80), k), valid_blur(block_image(70, 72), k))
        gpu = CuArray(Float32.(y))
        for boundary in (:replicate, :periodic),
            method in (Wiener(0.01; boundary), HyperLaplacian(; λ=2000, boundary))

            x = deblur(method, gpu, k)
            @test x isa CuArray{Float32}
            @test difference(x, deblur(method, y, k)) < 1e-3
        end

        # The rounding errors grow slowly during the iterations.
        method = PAM(; kernel_size=(9, 9), max_coarse=30, max_fine=30)
        x, estimate = deblur(method, gpu)
        x_cpu, estimate_cpu = deblur(method, y)
        @test x isa CuArray{Float32}
        @test estimate isa Matrix{Float64}
        @test difference(x, x_cpu) < 1e-2
        @test difference(estimate, estimate_cpu) < 1e-2
    end

    # Large images stay in normal memory. Only the tiles and patches move to the GPU.
    y = Float32.(valid_blur(block_image(136, 136), k))
    tiled(to) = Tiled(HyperLaplacian(; λ=2000); tile_size=(96, 96), margin=24, to)
    x = deblur(tiled(CuArray), y, k)
    @test x isa Matrix{Float32}
    @test difference(x, deblur(tiled(identity), y, k)) < 1e-3

    method = PAM(; kernel_size=(9, 9), max_coarse=30, max_fine=30)
    options = (; patch_size=(64, 64), n_patches=2)
    estimate = estimate_kernel(method, y; to=CuArray, options...).kernel
    @test difference(estimate, estimate_kernel(method, y; options...).kernel) < 1e-2
end
