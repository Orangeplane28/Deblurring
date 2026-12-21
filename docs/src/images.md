# Images

`experiments/figures/run.jl` draws these figures from the stored results and the photographs.

## Every case

Each column is one image with one kernel. The grey dot is the blurred image, the blue dot the restored one, and the orange line the result with the true kernel. The closer the blue dot is to the orange line, the better the estimated kernel.

![PSNR of 36 photographs before and after deblurring](assets/cases_photographs.png)

Image 3 shows road signs in front of a facade with a regular pattern, which repeats itself after small shifts. `PAM` fails on two of its three cases and gains little on the third.

![PSNR of the 32 images of Levin et al. before and after deblurring](assets/cases_levin.png)

## Photographs

All eight photographs with their own blur, whether the method works or not. The estimated kernel may be shifted, because the [position cannot be recovered](derivations.md#Position-of-a-blind-result). For photographs 4 and 7 it moved to the edge of its window and lost a part. The photographs are from the [dataset of Anger, Delbracio and Facciolo](https://kidanger.github.io/degradations-deconvolution/).

![Photographs 1 to 4 with their true and estimated kernels](assets/photographs_1_to_4.png)

![Photographs 5 to 8 with their true and estimated kernels](assets/photographs_5_to_8.png)

## Satellite image

Part of a Sentinel-2 scene of the Netherlands. Contains modified Copernicus Sentinel data 2026.

Simulated movement of 6 pixels: blurred, restored and original.

![Fields and roads from above: blurred, restored and original](assets/satellite_simulated.png)

The scene as it is, corrected for the natural blur of the instrument: original and restored.

![Fields and roads from above: original and restored](assets/satellite_natural.png)
