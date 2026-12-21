@testset "Gamma" begin
    rng = Xoshiro(5)
    @test to_linear([0.0, 0.5, 1.0]; gamma=2) == [0.0, 0.25, 1.0]
    for T in (Float32, Float64)
        y = rand(rng, T, 3, 8, 9)
        @test to_linear(y) isa Array{T,3}
        @test from_linear(to_linear(y)) ≈ y
        @test to_linear(y; gamma=1) == y
    end
    @test_throws ArgumentError to_linear([-0.1])
    @test_throws ArgumentError from_linear([0.5]; gamma=0)

    @testset "Blur in linear light" begin
        # The image is blurred first and encoded afterwards, as in a camera.
        x = periodic_image(3, 32, 40)
        k = [0.0 0.1 0.0; 0.1 0.6 0.0; 0.0 0.0 0.2]
        y = from_linear(periodic_blur(x, k))
        restored = deblur(Wiener(1e-10; boundary=:periodic), to_linear(y), k)
        @test restored ≈ x atol = 1e-6
    end
end
