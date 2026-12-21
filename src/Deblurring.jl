"""
    Deblurring

Image deblurring algorithms with a shared interface, [`deblur`](@ref).

- [`Wiener`](@ref): non-blind, frequency-domain filter.
- [`HyperLaplacian`](@ref): non-blind, sparse gradient prior.
- [`PAM`](@ref): blind, vectorial total variation prior.
"""
module Deblurring

using FFTW: fft, ifft, plan_irfft, plan_rfft
using ImageTransformations: imresize
using LinearAlgebra: mul!, norm

export BlindMethod, DeblurMethod, DeblurRecipe, NonBlindMethod
export HyperLaplacian, PAM, Tiled, Wiener
export complete_deblur, deblur, deblur!, estimate_kernel
export from_linear, to_linear

include("interface.jl")
include("images.jl")
include("kernels.jl")
include("borders.jl")
include("gamma.jl")
include("methods/wiener.jl")
include("methods/hyper_laplacian.jl")
include("methods/pam.jl")
include("tiled.jl")

end
