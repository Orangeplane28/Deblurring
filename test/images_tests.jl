@testset "Images" begin
    check = Deblurring._check_image

    @test check(zeros(4, 5)) === nothing
    @test check(ones(Float32, 3, 4, 5)) === nothing
    @test_throws ArgumentError check(zeros(4))
    @test_throws ArgumentError check(zeros(1, 5))
    @test_throws ArgumentError check(zeros(20, 20, 3))
    @test_throws ArgumentError check(fill(NaN, 4, 4))
    @test_throws ArgumentError check(fill(255.0, 4, 4))

    @test Deblurring._image_size(zeros(3, 4, 5)) == (4, 5)
    @test length(Deblurring._channels(zeros(4, 5))) == 1
    @test length(Deblurring._channels(zeros(3, 4, 5))) == 3
end
