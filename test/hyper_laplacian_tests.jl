
@testset "HyperLaplacian Deblurring" begin

    @testset "Output Shape and Range" begin
        #Output correctness
        gt = rand(Float64, 3, 20, 20)
        k_init = fill(1/9, 3, 3)

        method = HyperLaplacian(10.0, 2/3, 1.0, 2.0, 8.0)
        restored = deblur(method, gt, k_init)

        @test size(restored) == size(gt)
        @test all(0.0 .<= restored .<= 1.0)
    end


    @testset "Non-Square Image" begin
        #assymetric dims
        gt = rand(Float64, 3, 16, 24)
        k_init = fill(1/9, 3, 3)

        method = HyperLaplacian(10.0, 2/3, 1.0, 2.0, 8.0)
        restored = deblur(method, gt, k_init)

        @test size(restored) == size(gt)
    end
end
