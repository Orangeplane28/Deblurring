# Results

Values are the mean PSNR in decibels against the sharp image, and larger is better. **Blurred** is the input, and **Restored** the output. **Best possible** is the output of `HyperLaplacian` when it gets the true kernel, so a blind method can hardly do better. [Experiment design](experiment_design.md) explains how the numbers were measured.

## Known kernel

| Data | Method | Blurred | Restored | Gain |
| --- | --- | --: | --: | --: |
| 8 photographs | [`Wiener`](@ref) | 18.4 | 23.2 | 4.8 |
| 8 photographs | [`HyperLaplacian`](@ref) | 18.4 | 25.2 | 6.8 |

## Unknown kernel

[`PAM`](@ref) estimates the kernel, and `HyperLaplacian` restores the image with it. These are only the cases that were not used to choose parameters:

| Data | Cases | Blurred | Restored | Gain | Best possible |
| --- | --: | --: | --: | --: | --: |
| Photographs 5 to 8 | 24 | 19.5 | 23.8 | 4.4 | 25.9 |
| Images 3 and 4 of Levin et al. | 16 | 23.4 | 31.4 | 8.0 | 33.7 |

All 40 cases improve, some only slightly. The [images](images.md) page shows every case.

## Comparison with published methods

Mean PSNR on all 32 images of [levin2009](@citet). The other values were published by Wen et al. and were not reproduced here. They use other final steps, so differences of a few tenths of a decibel mean little. Half of these images were used to choose one parameter of `PAM`.

| Method | PSNR (dB) |
| --- | --: |
| Fergus et al. | 29.5 |
| Cho and Lee | 30.8 |
| Levin et al. | 31.1 |
| **`PAM` of this package** | **31.3** |
| Xu and Jia | 31.4 |
| Pan et al. | 31.7 |
| Wen et al. | 32.5 |

## Satellite image

A complete Sentinel-2 scene of 10,980×10,980 pixels with simulated blur, restored with [`estimate_kernel`](@ref) and [`Tiled`](@ref):

| Simulated blur | Blurred | Restored | Gain | Best possible |
| --- | --: | --: | --: | --: |
| Defocus | 32.2 | 34.0 | 1.8 | 35.4 |
| Movement of 6 pixels | 31.9 | 34.8 | 2.9 | 35.4 |

On a laptop with an NVIDIA RTX 3070 Ti, the kernel takes 12 seconds and the tiles 13 seconds.

The natural blur of the instrument is only partly corrected. The estimated blur is weaker than the specification of the instrument, and some dark pixels appear next to very bright roofs.

## Reports

Each report has the full tables, the commands to repeat the experiment and its limits:

- [Gamma, borders and parameters of the non-blind methods](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/nonblind/experiment.md)
- [PAM parameters on real images](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/pam_tuning/experiment.md)
- [PAM on the images of Levin et al.](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/levin/experiment.md)
- [Large images from patches and tiles](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/large_images/experiment.md)
- [A Sentinel-2 scene](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/satellite/experiment.md)
