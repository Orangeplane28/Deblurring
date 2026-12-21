
@testset "PAM Deblurring" begin


    @testset "Output Shape and Range" begin
        #Output correctness under only one pyramid level
        gt = rand(Float64, 3, 24, 24)
        k_init = fill(1/9, 3, 3)

        method = PAM(0.1, 0.001, 0.01, 0.001, 1e-4, 1, 1)
        restored = deblur(method, gt, k_init)

        @test size(restored) == size(gt)
        @test all(0.0 .<= restored .<= 1.0)
    end

    @testset "Zero Iterations Still Returns Valid Output" begin
        #max_coarse=max_fine=0 skips the while loop,
        #x should not be NaN, Inf, or a garbage placeholder
        gt = rand(Float64, 3, 24, 24)
        k_init = fill(1/9, 3, 3)

        method = PAM(0.1, 0.001, 0.01, 0.001, 1e-4, 0, 0)
        restored = deblur(method, gt, k_init)

        @test !any(isnan, restored)
        @test !any(isinf, restored)
    end

    @testset "Non-Square Image" begin
        #Catch asymmetric dimensions bug
        gt = rand(Float64, 3, 20, 28)
        k_init = fill(1/9, 3, 3)

        method = PAM(0.1, 0.001, 0.01, 0.001, 1e-4, 1, 1)
        restored = deblur(method, gt, k_init)

        @test size(restored) == size(gt)
    end
end
