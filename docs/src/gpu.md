# Running on a GPU

All methods run on an NVIDIA GPU when the image is a `CuArray` from [CUDA.jl](https://cuda.juliagpu.org/stable/). CUDA.jl is optional and has to be installed separately:

```julia
using CUDA, Deblurring

y = CuArray(Float32.(blurred))
_, kernel = deblur(PAM(; kernel_size=(15, 15)), y)
x = Array(deblur(HyperLaplacian(; λ=2000), y, kernel))
```

The restored image is a `CuArray`. Kernels are small and stay normal matrices.

## Precision

On the CPU, `HyperLaplacian` and `PAM` compute in `Float64`. On the GPU they compute in `Float32`, because consumer GPUs are slow in `Float64`. In the tests, restored images differ from the CPU by less than 0.1% for the non-blind methods, and by less than 1% for `PAM` after 30 iterations per level.

## When it helps

Time on a laptop with an NVIDIA RTX 3070 Ti, compared with one CPU thread, for grayscale images and a 19×19 kernel:

| Method | Image size | CPU (ms) | GPU (ms) | Speedup |
| :-- | --: | --: | --: | --: |
| HyperLaplacian | 256 | 305 | 69 | 4.4 |
| HyperLaplacian | 512 | 1120 | 163 | 6.9 |
| HyperLaplacian | 1024 | 4765 | 252 | 18.9 |
| HyperLaplacian | 2048 | 19102 | 1235 | 15.5 |
| PAM, 10 iterations per level | 256 | 181 | 133 | 1.4 |
| PAM, 10 iterations per level | 512 | 951 | 126 | 7.5 |
| PAM, 10 iterations per level | 1024 | 4739 | 210 | 22.6 |
| PAM, 10 iterations per level | 2048 | 22027 | 587 | 37.5 |

The GPU helps most for large images. To deblur many small images, it can be faster to process them in parallel on the CPU. `benchmark/gpu.jl` measures these times.

## How it works

The same code runs on both. It uses broadcasting, array views and Fourier transforms, which CUDA.jl provides for `CuArray`. The package extension `ext/DeblurringCUDAExt.jl` only sets the precision and the type of the output. Images are resized between the levels of `PAM` on the CPU.

The GPU tests need an NVIDIA GPU, so they do not run on GitHub. From the repository root:

```
julia --project=test/gpu -e "using Pkg; Pkg.instantiate()"
julia --project=test/gpu test/gpu/runtests.jl
```
