# Lets the methods run on an NVIDIA GPU when the image is a `CuArray`.
module DeblurringCUDAExt

using CUDA: CuArray
using Deblurring: Deblurring

Deblurring._working_type(::CuArray) = Float32
Deblurring._similar_image(y::CuArray) = similar(y, float(eltype(y)))

end
