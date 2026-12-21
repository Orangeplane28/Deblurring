# Gamma, borders and parameters of the non-blind methods

This replaces an earlier experiment on the `nsr` parameter of `Wiener`. It treated the images as linear and periodic, and both are wrong for this dataset.

## Objective

Measure how much `Wiener` and `HyperLaplacian` gain from undoing the gamma of the images and from extending their borders, and find good parameter values.

## Design

The [dataset](https://kidanger.github.io/degradations-deconvolution/) has eight photographs of 256×256 pixels with known kernels. Its README says that the images are gamma encoded. The blur was applied in linear light, before the encoding.

| Factor | Levels |
| --- | --- |
| Method and parameter | `Wiener` with 25 values of `nsr` from 1e-6 to 1, `HyperLaplacian` with `λ` of 100, 250, 500, 1000, 2000 and 4000 |
| Light | As stored, or converted with `to_linear` and back with `from_linear` |
| Borders | `:periodic` or `:replicate` |

Every combination runs once on every image, because the methods are deterministic. PSNR and SSIM compare the whole gamma encoded image with the sharp one.

## How to reproduce

The dataset is not in the repository. From the repository root, with `DEBLURRING_DATASET` set to the folder that contains `1` to `8`:

```
julia --project=experiments/nonblind -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/nonblind experiments/nonblind/run.jl
```

The script writes `raw.csv` (every run), `best.csv` (best parameter for each image) and `blurred.csv` (scores of the inputs) to `results/`.

## Results

Mean PSNR over the eight images, with the one parameter value that has the highest mean. The blurred images have a mean of 18.4 dB.

| Light | Borders | `Wiener` | `HyperLaplacian` |
| --- | --- | --- | --- |
| As stored | Periodic | 20.6 dB (`nsr` 0.032) | 19.4 dB (`λ` 500) |
| Linear | Periodic | 20.4 dB (0.056) | 19.6 dB (500) |
| As stored | Extended | 23.1 dB (0.018) | 23.5 dB (2000) |
| Linear | Extended | 23.2 dB (0.018) | 25.2 dB (2000) |

- Extending the borders is the larger improvement for both methods.
- Linear light helps `HyperLaplacian` by 1.7 dB once the borders are right. For `Wiener` the difference is small.
- With both corrections, every image is better than its blurred input. Before, image 4 was worse with both methods.
- One value works almost as well as the best value for each image: 23.2 against 23.3 dB for `Wiener`, and 25.2 dB in both cases for `HyperLaplacian`.

## Limitations

- The parameter values were chosen with the sharp images of the same eight photographs.
- The noise level is the same in every image. Noisier images need a larger `nsr` and a smaller `λ`.
- Highlights that were clipped by the camera are not treated separately. A short trial of a correction for them on four images did not change the PSNR.
