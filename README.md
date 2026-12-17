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

Images are H×W or C×H×W arrays with values from 0 to 1. A kernel is a matrix with odd side lengths.

```julia
using Deblurring

# The kernel is known
restored = deblur(Wiener(1e-2), blurred, kernel)
restored = deblur(HyperLaplacian(; λ=2000), blurred, kernel)

# The kernel is estimated
restored, kernel = deblur(PAM(; kernel_size=(15, 15)), blurred)
```

The parameters depend on the image. PAM has not yet given reliable results on real images.

## Adding a method

1. Define a type that holds the parameters, a subtype of `NonBlindMethod` or `BlindMethod`, in its own file in `src/methods/`.
2. Define `complete_deblur`, which checks the inputs and returns a recipe with the precomputed data.
3. Define `deblur!(x, recipe, y)`, which writes the result into `x`.

`deblur` then works without further changes.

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
