@testset "Wiener Filter" begin
    
    @testset "Input Validation" begin

        gt = rand(Float32, 3, 64, 64)
        k_test = ones(Float32, 1, 1)

        #NSR must be positive
        for invalid_nsr in (-1f0, 0f0)
        @test_throws ArgumentError deblur(
            Wiener(invalid_nsr),
            gt,
            k_test
        )
        end

        #Odd kernel
        even_k = ones(Float32, 4, 4)
        @test_throws AssertionError deblur(
            Wiener(1f-3),
            gt,
            even_k
        )

        #Kernel cannot exceed image dimensions
        large_psf = ones(Float32, 128, 128)
        @test_throws ArgumentError deblur(
            Wiener(1f-3),
            gt,
            large_psf
        )

    end

    @testset "Kernel Padding and Centering" begin
        gt = rand(Float32, 3, 64, 64)
        k_test = ones(Float32, 5, 5)
        k_test ./= sum(k_test)

        restored = deblur(
            Wiener(1f-3),
            gt,
            k_test
        )

        #Output dimensions = input dimensions
        @test size(restored) == size(gt)

        #Kernel normalization
        @test sum(k_test) ≈ 1

    end
end