# Deblurring.jl

Deblurring.jl recovers sharp images from blurred ones. It is research code, and its interface may change.

![Two photographs: blurred, restored and original](assets/example.png)

*Blurred, restored and original. The kernel was estimated with `PAM` and the image restored with `HyperLaplacian`. These are two of the better [results](results.md). The photographs are from the [dataset of Anger, Delbracio and Facciolo](https://kidanger.github.io/degradations-deconvolution/).*

| Method | Blur kernel | Approach |
| --- | --- | --- |
| [`Wiener`](@ref) | Known | Regularised inverse filter in the frequency domain |
| [`HyperLaplacian`](@ref) | Known | Sparse gradient prior [krishnan2009](@cite) |
| [`PAM`](@ref) | Estimated | Alternating minimisation with vectorial total variation [perrone2014, blomgren1998](@cite) |

When the kernel is known, the problem is called non-blind. When the kernel has to be estimated together with the image, it is called blind, and it is much harder.

## Installation

Deblurring.jl needs Julia 1.12.

```julia
using Pkg
Pkg.add(url="https://github.com/Orangeplane28/Deblurring", rev="main")
```

## Where to go next

- [Getting started](getting_started.md) runs each kind of method on a small image.
- [Blur model and conventions](conventions.md) says what the methods expect and return.
- The method pages give the formulas, parameters and limits of each method.
- [Results](results.md) shows how well the methods work on test images.
- [Large images](large_images.md) and [Running on a GPU](gpu.md) are for big scenes such as satellite images.
- [Adding a method](adding_a_method.md) is for contributors.
