@testset "Wiener" begin
    rng = Xoshiro(1)

    @testset "Parameters" begin
        @test_throws ArgumentError Wiener(0)
        @test_throws ArgumentError Wiener(-1.0f0)
        @test_throws ArgumentError Wiener(NaN)
        @test_throws ArgumentError Wiener(1; boundary=:mirror)
        @test Wiener(; nsr=0.5) == Wiener(0.5)
    end

    @testset "Invalid inputs" begin
        y = rand(rng, Float32, 3, 64, 64)
        @test_throws ArgumentError deblur(Wiener(1e-3), y, ones(4, 4))
        @test_throws ArgumentError deblur(Wiener(1e-3), y, ones(65, 65))
    end

    @testset "Identity kernel" begin
        # With K = 1 the filter only scales the image.
        y = rand(rng, 3, 12, 15)
        @test deblur(Wiener(0.25), y, ones(1, 1)) ≈ y ./ 1.25
    end

    @testset "Recovery of a periodic image" begin
        # The asymmetric kernel also detects a flipped or shifted kernel.
        x = periodic_image(3, 32, 40)
        k = [0.0 0.1 0.0; 0.1 0.6 0.0; 0.0 0.0 0.2]
        y = periodic_blur(x, k)
        method = Wiener(1e-10; boundary=:periodic)
        @test deblur(method, y, k) ≈ x atol = 1e-6
        @test deblur(method, y, 9 .* k) ≈ x atol = 1e-6
    end

    @testset "Image that is not periodic" begin
        x, y, k = open_blur(rng, 48, 56, (7, 9))
        periodic = deblur(Wiener(1e-3; boundary=:periodic), y, k)
        @test psnr(deblur(Wiener(1e-3), y, k), x) > psnr(periodic, x) + 3
    end

    @testset "Shape and precision" begin
        k = random_kernel(rng, 3, 5)
        for T in (Float32, Float64), dims in ((16, 20), (3, 16, 20), (4, 16, 20))
            restored = deblur(Wiener(1e-2), rand(rng, T, dims), k)
            @test restored isa Array{T}
            @test size(restored) == dims
            @test all(v -> 0 <= v <= 1, restored)
        end
    end

    @testset "Recipe" begin
        y = rand(rng, 3, 16, 16)
        k = random_kernel(rng, 3, 3)
        recipe = complete_deblur(Wiener(1e-2), y, k)
        x = similar(y)
        @test deblur!(x, recipe, y) === x
        @test x == deblur(Wiener(1e-2), y, k)
        @test_throws DimensionMismatch deblur!(zeros(16, 16), recipe, y)
        @test_throws DimensionMismatch deblur!(zeros(8, 8), recipe, zeros(8, 8))
    end
end
