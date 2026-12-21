"""
    Deblurring

Image deblurring algorithms with a shared interface, [`deblur`](@ref).

- [`Wiener`](@ref): non-blind, frequency-domain filter.
- [`HyperLaplacian`](@ref): non-blind, sparse gradient prior.
- [`PAM`](@ref): blind, vectorial total variation prior.
"""
module Deblurring

using FFTW: fft, ifft, plan_irfft, plan_rfft
using ImageFiltering: Pad, padarray
using ImageFiltering.Models: solve_ROF_PD
using ImageTransformations: imresize
using LinearAlgebra: mul!, norm
using OffsetArrays: no_offset_view

export BlindMethod, DeblurMethod, DeblurRecipe, NonBlindMethod
export HyperLaplacian, PAM, Wiener
export complete_deblur, deblur, deblur!
export from_linear, to_linear

include("interface.jl")
include("images.jl")
include("kernels.jl")
include("borders.jl")
include("gamma.jl")
include("methods/wiener.jl")
include("methods/hyper_laplacian.jl")
include("methods/pam.jl")

end
