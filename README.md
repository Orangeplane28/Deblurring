# Deblurring.jl

[![CI](https://github.com/Orangeplane28/Deblurring/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Orangeplane28/Deblurring/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://orangeplane28.github.io/Deblurring/dev/)

Image deblurring algorithms in Julia. The package is research code and its interface may change.

![Two photographs: blurred, restored and original](docs/src/assets/example.png)

*Blurred, restored and original. The blur kernel was estimated from the blurred image with `PAM`, and the image restored with `HyperLaplacian`. These are two of the better results. The photographs are from the [dataset of Anger, Delbracio and Facciolo](https://kidanger.github.io/degradations-deconvolution/).*

| Method | Kernel | Approach |
| --- | --- | --- |
| `Wiener` | Known | Regularised inverse filter in the frequency domain |
| `HyperLaplacian` | Known | Sparse gradient prior, half-quadratic splitting |
| `PAM` | Estimated | Projected alternating minimisation with vectorial total variation |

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

# The kernel is known
restored = deblur(Wiener(0.02), blurred, kernel)
restored = deblur(HyperLaplacian(; λ=2000), blurred, kernel)

# The kernel is estimated
_, kernel = deblur(PAM(; kernel_size=(15, 15)), blurred)
restored = deblur(HyperLaplacian(; λ=2000), blurred, kernel)

# Most image files are gamma encoded, and blur happens before the encoding
restored = from_linear(deblur(HyperLaplacian(; λ=2000), to_linear(photo), kernel))
```

## Results

Mean PSNR on photographs of 256×256 pixels from that dataset:

| Method | Kernel | Test | Blurred | Restored |
| --- | --- | --- | --- | --- |
| `Wiener` | Known | [8 images](experiments/nonblind/experiment.md) | 18.4 dB | 23.2 dB |
| `HyperLaplacian` | Known | [8 images](experiments/nonblind/experiment.md) | 18.4 dB | 25.2 dB |
| `PAM`, then `HyperLaplacian` | Estimated | [24 cases from 4 images](experiments/pam_tuning/experiment.md) | 19.5 dB | 23.8 dB |
| `PAM`, then `HyperLaplacian` | Estimated | [32 images of Levin et al.](experiments/levin/experiment.md) | 23.0 dB | 31.3 dB |

The images of Levin et al. have 255×255 pixels and come from a different dataset. With the true kernels, `HyperLaplacian` reaches 25.9 dB on the 24 cases and 33.0 dB on those 32 images. Half of the 32 images were used to choose a parameter.

The parameters depend on the image. PAM improved all 24 test cases, by 4.4 dB on average, but some only slightly, so compare its result with the input.

## Large images and GPUs

All methods run on an NVIDIA GPU when the image is a `CuArray`. For scenes that are too large to deblur at once, such as satellite images, the kernel can be estimated on a few patches and the image restored in tiles:

```julia
using CUDA

estimate = estimate_kernel(PAM(; kernel_size=(15, 15)), scene; to=CuArray)
restored = deblur(Tiled(HyperLaplacian(; λ=2000); to=CuArray), scene, estimate.kernel)
```

Leave out `to=CuArray` to use the CPU. This part is new and has been tested only on synthetic scenes. See [Large images](docs/src/large_images.md) and [Running on a GPU](docs/src/gpu.md).

## Documentation

The [documentation](https://orangeplane28.github.io/Deblurring/dev/) covers the formulas, parameters and limits of each method, and explains how to add one. Its source is in `docs/`. To build it:

```
julia --project=docs -e "using Pkg; Pkg.instantiate()"
julia --project=docs docs/make.jl
```

To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Repository

- `src/`: the algorithms
- `test/`: tests
- `docs/`: documentation
- `experiments/`: experiment scripts
- `benchmark/`: time and memory of each method
- `results/`: stored results, with notes on which are valid
- `notes/`: early scripts and unfinished work

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the papers behind the methods.

## References

- D. Krishnan and R. Fergus, "Fast Image Deconvolution using Hyper-Laplacian Priors", NIPS 2009.
- D. Perrone and P. Favaro, "Total Variation Blind Deconvolution: The Devil is in the Details", CVPR 2014.
- P. Blomgren and T. F. Chan, "Color TV: Total Variation Methods for Restoration of Vector-Valued Images", IEEE Transactions on Image Processing, 1998.
