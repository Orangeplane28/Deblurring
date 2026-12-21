# Deblurring.jl

[![CI](https://github.com/Orangeplane28/Deblurring/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Orangeplane28/Deblurring/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://orangeplane28.github.io/Deblurring/dev/)

Image deblurring in Julia, for known and unknown blur kernels, on the CPU and on NVIDIA GPUs.

| Method | Kernel | Approach |
| --- | --- | --- |
| `Wiener` | Known | Regularised inverse filter in the frequency domain |
| `HyperLaplacian` | Known | Sparse gradient prior, half-quadratic splitting |
| `PAM` | Estimated | Projected alternating minimisation with vectorial total variation |

The package is research code, and its interface may change between versions.

## Installation

Requires Julia 1.12.

```julia
using Pkg
Pkg.add(url="https://github.com/Orangeplane28/Deblurring", rev="main")
```

## Usage

Images are H×W or C×H×W arrays with values from 0 to 1. A kernel is a matrix with odd side lengths.

```julia
using Deblurring

# Known kernel
restored = deblur(HyperLaplacian(; λ=2000), blurred, kernel)

# Unknown kernel: estimate it first
_, kernel = deblur(PAM(; kernel_size=(15, 15)), blurred)
restored = deblur(HyperLaplacian(; λ=2000), blurred, kernel)
```

Most image files are gamma encoded. Convert them with `to_linear` before deblurring, and convert the result back with `from_linear`.

### Large images

`estimate_kernel` estimates one kernel from a few patches, and `Tiled` restores the image in overlapping tiles:

```julia
kernel = estimate_kernel(PAM(; kernel_size=(15, 15)), scene).kernel
restored = deblur(Tiled(HyperLaplacian(; λ=2000)), scene, kernel)
```

### GPU

With [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) installed, pass a `CuArray` to `deblur`. For large images, pass `to=CuArray` to `estimate_kernel` and `Tiled` instead.

## Learn more

| Topic | Content |
| --- | --- |
| Algorithms | [Wiener](https://orangeplane28.github.io/Deblurring/dev/methods/wiener/), [hyper-Laplacian](https://orangeplane28.github.io/Deblurring/dev/methods/hyper_laplacian/) and [PAM](https://orangeplane28.github.io/Deblurring/dev/methods/pam/): problem, steps, parameters and limits |
| [Derivations and proofs](https://orangeplane28.github.io/Deblurring/dev/derivations/) | Why the formulas and step sizes are correct |
| [Optimisations](https://orangeplane28.github.io/Deblurring/dev/optimisations/) | What makes each method fast and accurate |
| [Experiment design](https://orangeplane28.github.io/Deblurring/dev/experiment_design/) | Data, measures and rules of the experiments |
| [Results](https://orangeplane28.github.io/Deblurring/dev/results/) | Quality with known and unknown kernels, and a comparison with published methods |
| [Images](https://orangeplane28.github.io/Deblurring/dev/images/) | Before and after, estimated kernels, and every test case |
| [Large images](https://orangeplane28.github.io/Deblurring/dev/large_images/) and [GPU](https://orangeplane28.github.io/Deblurring/dev/gpu/) | Kernel from patches, tiles, and speed |

New users can start with [Getting started](https://orangeplane28.github.io/Deblurring/dev/getting_started/). The [API](https://orangeplane28.github.io/Deblurring/dev/api/) lists every function.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the paper behind the method you use. The [references](https://orangeplane28.github.io/Deblurring/dev/references/) list them.

## License

[MIT](LICENSE)
