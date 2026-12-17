# Deblurring.jl

Image deblurring algorithms in Julia. The package is research code and its interface may change.

| Method | Kernel | Approach |
| --- | --- | --- |
| `Wiener` | Known | Regularised inverse filter in the frequency domain |
| `HyperLaplacian` | Known | Sparse gradient prior, half-quadratic splitting |
| `PAM` | Estimated | Projected alternating minimisation with vectorial total variation |

## Installation

Requires Julia 1.12.

```julia
using Pkg
Pkg.add(url="https://github.com/Orangeplane28/Deblurring")
```

## Usage

Images are 3×H×W arrays with values from 0 to 1.

```julia
using Deblurring

restored = deblur(Wiener(1.0f-2), blurred, kernel)
```

## Repository

- `src/`: the algorithms
- `test/`: tests
- `experiments/`: experiment scripts
- `results/`: stored results, with notes on which are valid
- `notes/`: early scripts and unfinished work

## References

- D. Krishnan and R. Fergus, "Fast Image Deconvolution using Hyper-Laplacian Priors", NIPS 2009.
- D. Perrone and P. Favaro, "Total Variation Blind Deconvolution: The Devil is in the Details", CVPR 2014.
- P. Blomgren and T. F. Chan, "Color TV: Total Variation Methods for Restoration of Vector-Valued Images", IEEE Transactions on Image Processing, 1998.
