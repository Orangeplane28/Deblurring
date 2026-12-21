@testset "PAM" begin
    rng = Xoshiro(3)

    # Central difference of f at x in direction d.
    slope(f, x, d; step=1e-5) = (f(x .+ step .* d) - f(x .- step .* d)) / (2 * step)

    @testset "Parameters" begin
        @test_throws UndefKeywordError PAM()
        @test_throws ArgumentError PAM(; kernel_size=(4, 5))
        @test_throws ArgumentError PAM(; kernel_size=(1, 3))
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), λ0=0.1, λmin=0.2)
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), ϵ_x=0)
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), max_fine=-1)
        @test_throws ArgumentError deblur(PAM(; kernel_size=(17, 17)), zeros(16, 16))
    end

    @testset "Pyramid sizes" begin
        image_sizes, kernel_sizes = Deblurring._pyramid_sizes((64, 96), (13, 13))
        @test image_sizes == [(16, 24), (32, 48), (64, 96)]
        @test kernel_sizes == [(3, 3), (7, 7), (13, 13)]
    end

    @testset "Gradients against finite differences" begin
        x = rand(rng, 12, 14)
        k = random_kernel(rng, 3, 5)
        y = rand(rng, 10, 10)
        data_term(x, k) = sum(abs2, valid_blur(x, k) .- y) / 2

        level = Deblurring.PAMLevel(1, size(y), size(k))
        buffers = level.channels[1]
        Deblurring._transform!(level.kernel_hat, level, k)
        Deblurring._transform!(level.image_hat, level, x)
        Deblurring._residual!(buffers.residual, level, y)
        @test buffers.residual ≈ valid_blur(x, k) .- y

        dx = randn(rng, size(x))
        image_gradient = Deblurring._image_gradient!(level, buffers.residual)
        @test dot(image_gradient, dx) ≈ slope(x -> data_term(x, k), x, dx) rtol = 1e-6

        dk = randn(rng, size(k))
        kernel_gradient = Deblurring._kernel_gradient!(level, buffers.residual)
        @test dot(kernel_gradient, dk) ≈ slope(k -> data_term(x, k), k, dk) rtol = 1e-6
    end

    @testset "Vectorial total variation against finite differences" begin
        function total_variation(x)
            _, h, w = size(x)
            difference(c, i, j, di, dj) =
                i + di <= h && j + dj <= w ? x[c, i + di, j + dj] - x[c, i, j] : 0.0
            return sum(
                sqrt(
                    1e-6 + sum(
                        difference(c, i, j, 0, 1)^2 + difference(c, i, j, 1, 0)^2 for
                        c in axes(x, 1)
                    ),
                ) for i in 1:h, j in 1:w
            )
        end
        x = rand(rng, 3, 9, 11)
        d = randn(rng, size(x))
        level = Deblurring.PAMLevel(3, (9, 11), (3, 3))
        Deblurring._vectorial_tv!(level, [x[c, :, :] for c in 1:3])
        gradient = -stack(buffers.divergence for buffers in level.channels; dims=1)
        @test dot(gradient, d) ≈ slope(total_variation, x, d; step=1e-6) rtol = 1e-5
    end

    @testset "Estimated kernel" begin
        # 7×5 needs one level, 13×13 needs three.
        y = periodic_blur(periodic_image(3, 64, 64), random_kernel(rng, 5, 5))
        for kernel_size in ((7, 5), (13, 13))
            method = PAM(; kernel_size, max_coarse=3, max_fine=3)
            recipe = complete_deblur(method, y)
            x = deblur!(similar(y), recipe, y)
            @test size(x) == size(y)
            @test all(v -> 0 <= v <= 1, x)
            @test size(recipe.kernel) == kernel_size
            @test all(>=(0), recipe.kernel)
            @test sum(recipe.kernel) ≈ 1
            @test all(<=(3), recipe.iterations)
            @test all(isfinite, recipe.residuals)
        end
    end

    @testset "The residual decreases" begin
        y = periodic_blur(block_image(48, 48), random_kernel(rng, 5, 5))
        function last_residual(max_fine)
            method = PAM(; kernel_size=(5, 5), λ0=0.01, stop=0, max_fine)
            recipe = complete_deblur(method, y)
            deblur!(similar(y), recipe, y)
            return recipe.residuals[end]
        end
        @test last_residual(50) < last_residual(1)
    end

    @testset "Shape and precision" begin
        for T in (Float32, Float64), dims in ((20, 28), (3, 20, 28))
            method = PAM(; kernel_size=(3, 3), max_coarse=1, max_fine=1)
            x, k = deblur(method, rand(rng, T, dims))
            @test x isa Array{T}
            @test size(x) == dims
            @test k isa Matrix{Float64}
        end
    end

    @testset "No iterations" begin
        method = PAM(; kernel_size=(3, 3), max_coarse=0, max_fine=0)
        x, k = deblur(method, rand(rng, 3, 24, 24))
        @test all(isfinite, x)
        @test k ≈ fill(1 / 9, 3, 3)
    end
end
