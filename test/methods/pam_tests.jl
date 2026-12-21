@testset "PAM" begin
    rng = Xoshiro(3)

    # Central difference of f at x in direction d.
    slope(f, x, d; step=1e-5) = (f(x .+ step .* d) - f(x .- step .* d)) / (2 * step)

    @testset "Parameters" begin
        @test_throws UndefKeywordError PAM()
        @test_throws ArgumentError PAM(; kernel_size=(4, 5))
        @test_throws ArgumentError PAM(; kernel_size=(1, 3))
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), λ0=0.1, λmin=0.2)
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), ϵ_x=2)
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), ϵ_k=2)
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), edge_fraction=0)
        @test_throws ArgumentError PAM(; kernel_size=(3, 3), kernel_threshold=1)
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
        Deblurring._residual!(buffers.residual, level, level.image_hat, y)
        @test buffers.residual ≈ valid_blur(x, k) .- y

        dx = randn(rng, size(x))
        image_gradient = Deblurring._image_gradient!(level, buffers.residual)
        @test dot(image_gradient, dx) ≈ slope(x -> data_term(x, k), x, dx) rtol = 1e-6

        # The kernel step uses differences between neighbours and keeps the sum of k.
        function edge_term(k)
            r = valid_blur(x, k) .- y
            return (sum(abs2, diff(r; dims=1)) + sum(abs2, diff(r; dims=2))) / 2
        end
        Deblurring._update_edges!(level, x, 1.0)
        foreach(d -> Deblurring._difference!(level.edges_y[d], y, d), 1:2)
        kernel_gradient = Deblurring._edge_kernel_gradient!(level, level.edges_y)
        @test sum(kernel_gradient) ≈ 0 atol = 1e-8
        dk = randn(rng, size(k))
        dk .-= sum(dk) / length(dk)
        @test dot(kernel_gradient, dk) ≈ slope(edge_term, k, dk) rtol = 1e-6
    end

    @testset "Selection of edges" begin
        # One strong edge along a column. A tenth of the pixels is enough to hold it.
        x = 0.001 .* rand(rng, 12, 14)
        x[:, 8:end] .+= 0.5
        strong = zeros(12, 14)
        strong[:, 7] = x[:, 8] .- x[:, 7]
        level = Deblurring.PAMLevel(1, (10, 12), (3, 3))
        Deblurring._update_edges!(level, x, 12 / length(x))
        expected = similar(level.product)
        Deblurring._transform!(expected, level, strong)
        @test level.edges_hat[2] ≈ expected
    end

    @testset "Kernel step length" begin
        # Compare with the largest eigenvalue of the Hessian, built column by column.
        x = rand(rng, 16, 18)
        level = Deblurring.PAMLevel(1, (12, 14), (5, 5))
        Deblurring._update_edges!(level, x, 1.0)
        no_edges = (zeros(12, 14), zeros(12, 14))
        hessian = stack(1:25) do i
            unit = zeros(5, 5)
            unit[i] = 1
            unit .-= 1 / 25
            Deblurring._transform!(level.kernel_hat, level, unit)
            vec(Deblurring._edge_kernel_gradient!(level, no_edges))
        end
        @test hessian ≈ hessian'
        @test Deblurring._curvature!(level, 200) ≈ opnorm(hessian) rtol = 1e-3
        @test Deblurring._curvature!(Deblurring.PAMLevel(1, (8, 8), (3, 3)), 5) isa Float64
    end

    @testset "The true kernel is kept" begin
        # An earlier version used a fixed step that flattened the kernel, even from here.
        k = zeros(9, 9)
        k[5, 2:8] .= 1 / 7
        full = block_image(72, 72)
        y = valid_blur(full, k)
        level = Deblurring.PAMLevel(1, (64, 64), (9, 9))
        method = PAM(; kernel_size=(9, 9), λ0=0.005)
        estimate = copy(k)
        Deblurring._solve_level!([copy(full)], estimate, level, [y], method, 100)
        @test dot(estimate, k) / (norm(estimate) * norm(k)) > 0.95
    end

    @testset "Blind recovery" begin
        k = zeros(9, 9)
        k[5, 2:8] .= 1 / 7
        full = block_image(104, 104)
        full[30:40, 60:90] .= 0.1
        full[70:95, 50:58] .= 0.9
        y = valid_blur(full, k)
        x, estimate = deblur(PAM(; kernel_size=(9, 9)), y)
        similarity =
            maximum(dot(circshift(estimate, (a, b)), k) for a in -3:3, b in -3:3) /
            (norm(estimate) * norm(k))
        @test similarity > 0.8
    end

    @testset "Proximal step of the total variation" begin
        function total_variation(x)
            across = sum(abs2, diff(x; dims=3); dims=1)[1, :, :]
            down = sum(abs2, diff(x; dims=2); dims=1)[1, :, :]
            h, w = size(x)[2:3]
            return sum(
                sqrt((i < h ? down[i, j] : 0.0) + (j < w ? across[i, j] : 0.0)) for
                i in 1:h, j in 1:w
            )
        end
        z = rand(rng, 3, 9, 11)
        weight = 0.2
        objective(x) = sum(abs2, x .- z) / 2 + weight * total_variation(x)
        level = Deblurring.PAMLevel(3, (7, 9), (3, 3))
        channels = [z[c, :, :] for c in 1:3]
        Deblurring._denoise_tv!(level, channels, weight, 3000)
        x = stack(channels; dims=1)
        @test sum(x; dims=(2, 3)) ≈ sum(z; dims=(2, 3))
        # The objective is strongly convex, so any other point is higher by half its squared
        # distance to the minimiser.
        for scale in (1e-3, 1e-2, 1e-1), _ in 1:5
            d = scale .* randn(rng, size(x))
            @test objective(x .+ d) >= objective(x) + sum(abs2, d) / 2 - 1e-6
        end
    end

    @testset "The image step lowers the objective" begin
        # An earlier version stepped along the gradient of the prior. With a large weight that
        # filled the image with noise and raised the objective.
        k = random_kernel(rng, 5, 5)
        full = block_image(52, 52)
        y = valid_blur(full, k)
        start = Deblurring._replicate_borders(y, (5, 5))
        function objective(x)
            down, across = zeros(52, 52), zeros(52, 52)
            down[1:51, :] = diff(x; dims=1)
            across[:, 1:51] = diff(x; dims=2)
            return sum(abs2, valid_blur(x, k) .- y) / 2 + 0.1 * sum(hypot.(down, across))
        end
        # The tiny kernel step keeps k in place.
        method = PAM(; kernel_size=(5, 5), λ0=0.1, λmin=0.1, ϵ_k=1e-12)
        level = Deblurring.PAMLevel(1, (48, 48), (5, 5))
        values = map((10, 40, 160)) do iterations
            x = [copy(start)]
            Deblurring._solve_level!(x, copy(k), level, [y], method, iterations)
            objective(x[1])
        end
        @test values[1] < objective(start)
        @test values[3] <= values[2] <= values[1]
    end

    @testset "Kernel threshold" begin
        y = periodic_blur(block_image(40, 40), random_kernel(rng, 5, 5))
        kernel(threshold) = deblur(
            PAM(; kernel_size=(5, 5), kernel_threshold=threshold, max_fine=20), y
        )[2]
        raw, cleaned = kernel(0), kernel(0.3)
        kept = raw .>= 0.3 * maximum(raw)
        @test !all(kept)
        @test cleaned ≈ raw .* kept ./ sum(raw[kept])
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
