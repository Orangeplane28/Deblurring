# Results

All values are mean PSNR in decibels against the sharp image, and larger is better. The scripts, settings and results for every image are in [`experiments/`](https://github.com/Orangeplane28/Deblurring/tree/main/experiments).

## Photographs

Images of 256×256 pixels from the [dataset of Anger, Delbracio and Facciolo](https://kidanger.github.io/degradations-deconvolution/):

| Method | Kernel | Test | Blurred | Restored |
| --- | --- | --- | --- | --- |
| [`Wiener`](@ref) | Known | [8 images](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/nonblind/experiment.md) | 18.4 | 23.2 |
| [`HyperLaplacian`](@ref) | Known | [8 images](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/nonblind/experiment.md) | 18.4 | 25.2 |
| [`PAM`](@ref), then `HyperLaplacian` | Estimated | [24 cases from 4 images](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/pam_tuning/experiment.md) | 19.5 | 23.8 |

With the true kernels, `HyperLaplacian` reaches 25.9 dB on the 24 cases. `PAM` improved all of them, by 4.4 dB on average, but some only slightly. Compare its result with the input.

## Images of Levin et al.

[This benchmark](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/levin/experiment.md) of [levin2009](@citet) has 32 grayscale images with real camera shake. Half of them were used to choose one parameter of `PAM`.

| Method | Kernel | Blurred | Restored |
| --- | --- | --- | --- |
| `PAM`, then `HyperLaplacian` | Estimated | 23.0 | 31.3 |
| `HyperLaplacian` | Known | 23.0 | 33.0 |

## Satellite image

A complete [Sentinel-2 scene](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/satellite/experiment.md) of 10,980×10,980 pixels, blurred with a known kernel. The kernel was estimated with [`estimate_kernel`](@ref) and the scene restored with [`Tiled`](@ref) on a laptop GPU:

| Blur | Blurred (dB) | Restored (dB) | True kernel (dB) | Kernel similarity | Kernel (s) | Tiles (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Defocus | 32.2 | 34.0 | 35.4 | 0.97 | 12 | 13 |
| Movement of 6 pixels | 31.9 | 34.8 | 35.4 | 0.99 | 12 | 13 |

![Fields and roads from above: blurred, restored and original](assets/satellite_simulated.png)

*Simulated movement: blurred, restored and original. Contains modified Copernicus Sentinel data 2026.*

The same scene without added blur, using a kernel estimated for the blur of the instrument itself:

![Fields and roads from above: original and restored](assets/satellite_natural.png)

*Original and restored. Contains modified Copernicus Sentinel data 2026.*

There is no sharper image to compare this with. The estimated blur is weaker than the specification of the instrument, so the correction is only partial. Some dark pixels appear next to very bright roofs.
