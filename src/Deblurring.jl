"""
    Deblurring

Image deblurring algorithms with a shared interface, `deblur`.

- [`Wiener`](@ref): non-blind, frequency-domain filter.
- [`HyperLaplacian`](@ref): non-blind, sparse gradient prior.
- [`PAM`](@ref): blind, vectorial total variation prior.
"""
module Deblurring

using FFTW: fft, ifft
using ImageFiltering: Inner, Pad, centered, imfilter, padarray
using ImageFiltering.Models: solve_ROF_PD
using ImageTransformations: imresize
using LinearAlgebra: norm
using OffsetArrays: no_offset_view

export DeblurMethod, HyperLaplacian, PAM, Wiener
export deblur

abstract type DeblurMethod end

include("wiener.jl")
include("hyper_laplacian.jl")
include("pam.jl")

end
