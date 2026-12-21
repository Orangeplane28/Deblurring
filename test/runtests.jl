using Deblurring
using LinearAlgebra: dot, norm, opnorm
using Mmap: mmap
using Random: Xoshiro
using Test

include("synthetic.jl")

@testset "Deblurring.jl" begin
    include("images_tests.jl")
    include("kernels_tests.jl")
    include("borders_tests.jl")
    include("gamma_tests.jl")
    include("methods/wiener_tests.jl")
    include("methods/hyper_laplacian_tests.jl")
    include("methods/pam_tests.jl")
    include("tiled_tests.jl")
end
