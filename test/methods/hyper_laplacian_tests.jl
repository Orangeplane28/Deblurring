@testset "HyperLaplacian" begin
    rng = Xoshiro(2)

    @testset "Parameters" begin
        @test_throws UndefKeywordError HyperLaplacian()
        @test_throws ArgumentError HyperLaplacian(; λ=0)
        @test_throws ArgumentError HyperLaplacian(; λ=1, β0=0)
        @test_throws ArgumentError HyperLaplacian(; λ=1, β_rate=1)
        @test_throws ArgumentError HyperLaplacian(; λ=1, β0=2, β_max=2)
        @test_throws ArgumentError HyperLaplacian(; λ=1, boundary=:mirror)
    end

    @testset "Difference operators" begin
        # ⟨Dx, w⟩ = ⟨x, Dᵀw⟩. An earlier version used a transpose shifted by one pixel.
        x = rand(rng, 7, 9)
        w = rand(rng, 7, 9)
        for dim in 1:2
            Dx = Deblurring._periodic_difference(x, dim)
            Dtw = Deblurring._periodic_difference_adjoint(w, dim)
            @test dot(Dx, w) ≈ dot(x, Dtw)
        end
    end

    @testset "Gradient step against a grid search" begin
        # β starts at 2 so that the quartic is well scaled for gradients up to 1.
        for β in (2.0, 16.0, 128.0, 1000.0), v in (-0.9, -0.3, 0.0, 0.05, 0.4, 1.0)
            objective(w) = abs(w)^(2 / 3) + β / 2 * (w - v)^2
            w = Deblurring._shrink_gradient(v, β)
            best = minimum(objective, range(-1, 1; length=20_001))
            @test objective(w) <= best + 1e-6
        end
    end

    @testset "Threshold of the gradient step" begin
        # The solution is 0 below this value and at least half of v above it.
        for β in (2.0, 16.0, 128.0)
            threshold = 2 * (8 / (27 * β^3))^(1 / 4)
            @test Deblurring._shrink_gradient(0.99 * threshold, β) == 0
            v = 1.01 * threshold
            @test v / 2 <= Deblurring._shrink_gradient(v, β) < v
        end
    end

    @testset "Constant image" begin
        y = fill(0.4, 3, 16, 20)
        @test deblur(HyperLaplacian(; λ=2000), y, random_kernel(rng, 3, 5)) ≈ y
    end

    @testset "Recovery of a piecewise constant image" begin
        x = block_image(48, 64)
        k = random_kernel(rng, 5, 7)
        y = periodic_blur(x, k)
        restored = deblur(HyperLaplacian(; λ=2000, boundary=:periodic), y, k)
        @test psnr(restored, x) > psnr(y, x) + 3
    end

    @testset "Image that is not periodic" begin
        x, y, k = open_blur(rng, 48, 56, (7, 9))
        restored = deblur(HyperLaplacian(; λ=2000), y, k)
        periodic = deblur(HyperLaplacian(; λ=2000, boundary=:periodic), y, k)
        @test psnr(restored, x) > psnr(y, x) + 3
        @test psnr(restored, x) > psnr(periodic, x) + 3
    end

    @testset "Shape and precision" begin
        k = random_kernel(rng, 3, 3)
        for T in (Float32, Float64), dims in ((16, 24), (3, 16, 24))
            restored = deblur(HyperLaplacian(; λ=2000), rand(rng, T, dims), k)
            @test restored isa Array{T}
            @test size(restored) == dims
            @test all(v -> 0 <= v <= 1, restored)
        end
    end

    @testset "Invalid kernels" begin
        y = rand(rng, 16, 16)
        @test_throws ArgumentError deblur(HyperLaplacian(; λ=2000), y, ones(4, 4))
        @test_throws ArgumentError deblur(HyperLaplacian(; λ=2000), y, ones(17, 17))
    end
end
