@testset "Kernels" begin
    prepare(k) = Deblurring._prepare_kernel(Float64, k, (16, 16))

    @testset "Validation" begin
        @test_throws ArgumentError prepare(ones(4, 4))
        @test_throws ArgumentError prepare(ones(17, 17))
        @test_throws ArgumentError prepare(zeros(3, 3))
        @test_throws ArgumentError prepare([0.0 -1.0 2.0])
        @test_throws ArgumentError prepare([0.0 NaN 1.0])
    end

    @testset "Normalisation" begin
        k = [1.0 2.0 3.0; 0.0 4.0 0.0; 5.0 0.0 1.0]
        @test prepare(k) ≈ k ./ 16
        @test prepare(9 .* k) ≈ prepare(k)
    end

    @testset "Centring" begin
        k = reshape(collect(1.0:15.0), 3, 5)
        padded = Deblurring._center_kernel(k, (8, 9))
        @test size(padded) == (8, 9)
        @test padded[1, 1] == k[2, 3]
        @test padded[2, 2] == k[3, 4]
        @test padded[8, 8] == k[1, 1]
        @test sum(padded) == sum(k)
    end
end
