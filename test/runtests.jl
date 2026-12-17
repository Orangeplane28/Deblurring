using Deblurring
using Test

@testset "Deblurring.jl" begin
    include("wiener_tests.jl")
    include("hyper_laplacian_tests.jl")
    include("pam_tests.jl")
end
