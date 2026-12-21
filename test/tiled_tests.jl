@testset "Large images" begin
    rng = Xoshiro(7)

    @testset "Tile ranges" begin
        for n in (30, 64, 65, 100, 257), (tile, margin) in ((64, 8), (40, 0), (33, 16))
            ranges = Deblurring._tile_ranges(n, tile, margin)
            # The kept parts cover every pixel once, in order.
            @test reduce(vcat, collect.(last.(ranges))) == 1:n
            @test all(((whole, _),) -> length(whole) == min(n, tile), ranges)
            for (whole, part) in ranges
                @test first(whole) >= 1 && last(whole) <= n
                @test first(whole) == 1 || first(part) - first(whole) >= margin
                @test last(whole) == n || last(whole) - last(part) >= margin
            end
        end
        @test_throws ArgumentError Deblurring._tile_ranges(100, 16, 8)
        @test_throws ArgumentError Tiled(Wiener(0.01); margin=-1)
    end

    @testset "Same result as the whole image" begin
        k = random_kernel(rng, 5, 7)
        y = valid_blur(block_image(154, 186), k)
        method = Wiener(0.01)
        whole = deblur(method, y, k)
        @test deblur(Tiled(method; tile_size=(200, 200)), y, k) ≈ whole
        tiled = deblur(Tiled(method; tile_size=(96, 96), margin=24), y, k)
        # The borders of the whole image are also filled in differently in smaller tiles.
        @test maximum(abs, (tiled .- whole)[20:130, 20:160]) < 0.02
        colour = stack((y, y ./ 2, y); dims=1)
        x = deblur(Tiled(method; tile_size=(96, 96), margin=24), Float32.(colour), k)
        @test x isa Array{Float32,3}
        @test x[1, :, :] ≈ tiled atol = 1e-3
    end

    @testset "Memory-mapped files" begin
        k = random_kernel(rng, 5, 5)
        y = Float32.(valid_blur(block_image(104, 104), k))
        method = Tiled(Wiener(0.01); tile_size=(64, 64), margin=16)
        folder = mktempdir()  # removed when Julia exits, after the files are unmapped
        write(joinpath(folder, "y.bin"), y)
        y_file = mmap(joinpath(folder, "y.bin"), Matrix{Float32}, size(y))
        x_file = mmap(joinpath(folder, "x.bin"), Matrix{Float32}, size(y))
        deblur!(x_file, complete_deblur(method, y_file, k), y_file)
        @test x_file == deblur(method, y, k)
    end

    @testset "Patches with edges" begin
        y = fill(0.5, 96, 128)
        y[1:32, 33:64] .= block_image(32, 32)
        y[33:64, 1:16] .= 0.2           # one straight edge
        y[65:96, 65:96] .= 1.0          # clipped
        y[65:96, 97:128] .= 0.0         # partly missing
        y[70:90, 100:120] .= 0.7
        patches = Deblurring._select_patches(y, (32, 32), 3)
        @test first(patches) == (1:32, 33:64)
        @test !((65:96, 65:96) in patches)
        @test !((65:96, 97:128) in patches)
        @test_throws ArgumentError Deblurring._select_patches(
            fill(0.5, 64, 64), (32, 32), 3
        )
    end

    @testset "Combined kernel" begin
        k = zeros(9, 9)
        k[5, 3:6] .= 0.25
        wrong = zeros(9, 9)
        wrong[2:8, 5] .= 1 / 7
        kernels = [k, circshift(k, (1, 1)), circshift(k, (-2, 0)), wrong]
        combined, similarity = Deblurring._combine_kernels(kernels, 0.7)
        @test maximum(
            s -> sum(circshift(combined, s) .* k), Iterators.product(-3:3, -3:3)
        ) ≈ sum(abs2, k)
        @test sum(combined) ≈ 1
        @test similarity[1:3] ≈ ones(3)
        @test similarity[4] < 0.7
    end

    @testset "Estimate from patches" begin
        y = valid_blur(block_image(136, 136), random_kernel(rng, 9, 9))
        method = PAM(; kernel_size=(5, 5), max_coarse=2, max_fine=2)
        estimate = estimate_kernel(method, y; patch_size=(64, 64), n_patches=3)
        @test size(estimate.kernel) == (5, 5)
        @test sum(estimate.kernel) ≈ 1
        @test length(estimate.kernels) == length(estimate.patches) <= 3
    end
end
