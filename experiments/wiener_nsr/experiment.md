# Effect of the noise-to-signal ratio on Wiener deconvolution

This replaces `experiments/legacy/W_psnr_vs_nsr.jl`, whose results are invalid because the sharp and blurred images were on different scales.

## Objective

Find how restoration quality depends on the `nsr` parameter of `Wiener`, and how much the best value differs between images.

## Design

- **Treatment factor:** `nsr`, 25 values from 1e-6 to 1, evenly spaced in log scale. The first version stopped at 1e-2, which was at or below the best value for every image.
- **Blocks:** images 1 to 8 of the dataset, each with its own known kernel.
- **Experimental unit:** one blurred image restored with one value of `nsr`.
- **Held fixed:** image size, kernel, colour representation and the package version.

The method is deterministic, so each combination is run once.

## Measurements

| Column | Meaning |
| --- | --- |
| `image` | Image number |
| `nsr` | Noise-to-signal ratio |
| `psnr`, `ssim` | Quality of the restored image against the sharp image |
| `psnr_blurred`, `ssim_blurred` | The same for the blurred input |

Both images are on a 0 to 1 scale. SSIM is computed on the RGB image.

## Reproduction

The dataset is not in the repository. It needs one folder per image, named `1` to `8`, with `groundtruth.tif` (values from 0 to 255), `blurry.tif` (values from 0 to 1) and `kernel.tif`.

From the repository root, with `DEBLURRING_DATASET` set to the dataset folder:

```
julia --project=experiments/wiener_nsr -e "using Pkg; Pkg.instantiate()"
julia --project=experiments/wiener_nsr experiments/wiener_nsr/run.jl
```

This writes `results/raw.csv` and `results/best.csv` in this folder.

## Results

The best `nsr` by PSNR for each image:

| Image | Best `nsr` | PSNR blurred (dB) | PSNR restored (dB) | SSIM blurred | SSIM restored |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.032 | 20.84 | 23.34 | 0.39 | 0.67 |
| 2 | 0.056 | 16.58 | 18.14 | 0.47 | 0.59 |
| 3 | 0.010 | 18.11 | 21.79 | 0.36 | 0.63 |
| 4 | 0.10 | 19.07 | 17.09 | 0.62 | 0.59 |
| 5 | 0.032 | 20.00 | 23.33 | 0.55 | 0.77 |
| 6 | 0.032 | 19.28 | 23.78 | 0.18 | 0.78 |
| 7 | 0.032 | 15.16 | 19.34 | 0.18 | 0.69 |
| 8 | 0.10 | 18.41 | 19.47 | 0.39 | 0.58 |

The best value is between 0.01 and 0.1. For seven of the eight images the filter improves the PSNR, by 1.1 to 4.5 dB. Image 4 is worse than its blurred input at every `nsr`.

## Limitations

- The best `nsr` is chosen with the sharp image, so it is an upper bound and not a rule for new images.
- The filter assumes periodic images. Ringing at the borders affects the scores.
