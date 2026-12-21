@testset "Borders" begin
    rng = Xoshiro(4)
    y = rand(rng, 20, 24)
    k = random_kernel(rng, 5, 7)

    @testset "Periodic" begin
        extension = Deblurring._make_extension(Float64, :periodic, size(y), size(k))
        K = zeros(ComplexF64, size(y))
        @test Deblurring._extend(extension, y, K) == y
        @test Deblurring._image_indices(extension) == (1:20, 1:24)
    end

    @testset "Replicate" begin
        extension = Deblurring._make_extension(Float64, :replicate, size(y), size(k))
        extended_size = Deblurring._extended_size(extension)
        @test all(extended_size .>= size(y) .+ 2 .* (size(k) .- 1))
        K = Deblurring.fft(Deblurring._center_kernel(k, extended_size))
        extended = Deblurring._extend(extension, y, K)
        @test extended[Deblurring._image_indices(extension)...] == y
        # The largest jump across the wrapped border is smaller than in the image itself.
        jump(a) = maximum(abs, a[1, :] .- a[end, :])
        @test jump(extended) < jump(y) / 2
    end

    @testset "Constant image" begin
        extension = Deblurring._make_extension(Float64, :replicate, size(y), size(k))
        K = Deblurring.fft(
            Deblurring._center_kernel(k, Deblurring._extended_size(extension))
        )
        @test all(≈(0.3), Deblurring._extend(extension, fill(0.3, size(y)), K))
    end
end
