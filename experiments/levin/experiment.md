# PAM on the images of Levin et al.

## Objective

Test `PAM` on images it was not developed on, and compare it with published methods. The images are the standard benchmark of Levin et al. (2009), "Understanding and evaluating blind deconvolution algorithms": four grayscale images of 255×255 pixels, each photographed with eight real camera shakes.

## Design

- `PAM` runs with its default parameters and the size of the true kernel. `HyperLaplacian(; λ=2000)` then computes the final image.
- The images are already in linear light.
- As in the original evaluation, the squared error is the lowest over small shifts, without the borders. The error ratio divides it by the error with the true kernel.
- The default of `edge_fraction` was chosen here. Six settings were compared on images 1 and 2, together with the 12 tuning cases of `experiments/pam_tuning`: the previous default, `edge_fraction` of 0.2 and 1, `λ0` of 0.01 and 0.1, and `λmin` of 0.003. Then came `edge_fraction` of 0.1 and 0.3, and 0.2 with `λ0 = 0.05`. Images 3 and 4 were kept for testing.

## How to reproduce

The dataset is not part of this repository. It consists of the files `im01_ker01.mat` to `im04_ker08.mat` with the variables `x`, `y` and `f`, and is meant for academic use. The original site was offline in December 2026. The files used here come from a [public copy](https://github.com/FWen/deblur-pmp). From the repository root, with their folder in `LEVIN_DATASET`:

```
julia --project=experiments/levin -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/levin experiments/levin/run.jl
```

## Results

| Images | `edge_fraction` | Blurred (dB) | Final image (dB) | True kernel (dB) | Median error ratio | Error ratio of at most 2 | Worst |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 and 2, for tuning | 0.5 | 22.6 | 30.3 | 32.2 | 1.51 | 13 of 16 | 2.6 |
| 1 and 2, for tuning | 0.2 | 22.6 | 31.2 | 32.2 | 1.24 | 16 of 16 | 1.9 |
| 3 and 4, for testing | 0.5 | 23.4 | 31.0 | 33.7 | 1.86 | 10 of 16 | 5.3 |
| 3 and 4, for testing | 0.2 | 23.4 | 31.4 | 33.7 | 1.77 | 10 of 16 | 3.8 |

All 32 images improve with both values. The gain of 0.2 over 0.5 on the test images is small here. It is 1.1 dB on the 24 test cases of `experiments/pam_tuning`.

Wen et al., the authors of the public copy, list the mean PSNR of published methods on the same 32 images:

| Method | PSNR (dB) |
| --- | --- |
| Fergus et al. | 29.46 |
| Cho and Lee | 30.79 |
| Levin et al. | 31.14 |
| `PAM` of this package | 31.31 |
| Xu and Jia | 31.36 |
| Pan et al. | 31.73 |
| Wen et al. | 32.45 |

Their numbers were not reproduced here. They use other final steps and possibly other borders, so differences of a few tenths of a decibel mean little.

Every image with the default:

| Image | Kernel | Blurred | Final image | With the true kernel | Error ratio | Kernel similarity |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 23.7 | 31.6 | 32.4 | 1.2 | 0.78 |
| 1 | 2 | 22.8 | 31.4 | 31.6 | 1.1 | 0.81 |
| 1 | 3 | 26.1 | 33.1 | 33.6 | 1.1 | 0.88 |
| 1 | 4 | 19.2 | 28.0 | 28.6 | 1.1 | 0.77 |
| 1 | 5 | 26.5 | 33.9 | 34.3 | 1.1 | 0.88 |
| 1 | 6 | 24.0 | 33.3 | 36.0 | 1.9 | 0.87 |
| 1 | 7 | 20.9 | 32.2 | 33.6 | 1.4 | 0.86 |
| 1 | 8 | 20.4 | 31.4 | 31.9 | 1.1 | 0.84 |
| 2 | 1 | 22.7 | 29.9 | 31.0 | 1.3 | 0.75 |
| 2 | 2 | 21.6 | 30.2 | 30.8 | 1.2 | 0.79 |
| 2 | 3 | 24.3 | 30.5 | 31.8 | 1.4 | 0.88 |
| 2 | 4 | 19.5 | 27.8 | 28.6 | 1.2 | 0.75 |
| 2 | 5 | 25.1 | 32.1 | 33.4 | 1.4 | 0.94 |
| 2 | 6 | 22.9 | 32.6 | 34.6 | 1.6 | 0.90 |
| 2 | 7 | 21.1 | 30.6 | 32.1 | 1.4 | 0.91 |
| 2 | 8 | 20.1 | 30.2 | 31.2 | 1.3 | 0.87 |
| 3 | 1 | 23.8 | 32.0 | 32.6 | 1.1 | 0.77 |
| 3 | 2 | 22.5 | 31.1 | 31.7 | 1.1 | 0.82 |
| 3 | 3 | 26.4 | 34.7 | 34.8 | 1.0 | 0.87 |
| 3 | 4 | 19.3 | 30.1 | 30.6 | 1.1 | 0.71 |
| 3 | 5 | 26.5 | 34.9 | 35.6 | 1.2 | 0.87 |
| 3 | 6 | 23.9 | 35.0 | 37.5 | 1.8 | 0.83 |
| 3 | 7 | 21.1 | 34.9 | 35.8 | 1.2 | 0.80 |
| 3 | 8 | 20.1 | 31.7 | 32.1 | 1.1 | 0.86 |
| 4 | 1 | 24.6 | 29.3 | 32.9 | 2.3 | 0.69 |
| 4 | 2 | 23.2 | 25.1 | 30.9 | 3.8 | 0.68 |
| 4 | 3 | 27.5 | 33.0 | 35.6 | 1.8 | 0.85 |
| 4 | 4 | 20.6 | 27.3 | 30.4 | 2.1 | 0.59 |
| 4 | 5 | 28.0 | 33.1 | 35.5 | 1.8 | 0.84 |
| 4 | 6 | 24.6 | 31.1 | 35.6 | 2.8 | 0.78 |
| 4 | 7 | 21.9 | 30.3 | 35.6 | 3.4 | 0.79 |
| 4 | 8 | 21.2 | 29.4 | 32.8 | 2.2 | 0.77 |

## What did not help

Tested on the tuning images only:

- Removing small isolated groups of kernel values, as other methods do, changed the result by about 0.1 dB.
- Estimating several kernels with different settings and keeping the one with the lowest objective or residual was worse than always using the default.

## Limitations

- Image 4 is the weakest, with error ratios of up to 3.8. The reason was not examined.
- There are only four different sharp images, so the 32 results are not independent.
- `kernel_size` is the true size, which is an advantage that a real use would not have.
