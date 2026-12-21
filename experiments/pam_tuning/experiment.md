# PAM parameters on real images

## Objective

Find step sizes and a first prior weight for `PAM` that work better than the defaults on real images, and check them on images that were not used to choose them.

## Design

The dataset has eight photographs of 256×256 pixels, each with a sharp image, a blurred image and the true kernel. Images 1 to 4 are used to choose the settings, and images 5 to 8 only to test the chosen ones.

| Parameter | Values |
| --- | --- |
| `ϵ_x` | 0.2, 0.5, 1.0 |
| `λ0` | 0.005, 0.02, 0.1 |
| `ϵ_k` times the number of pixels | 1, 3, 10 |

The defaults (`ϵ_x = 0.05`, `λ0 = 2`, `ϵ_k = 5e-7`) run on the same images. All runs use `λmin = 0.0006`, `stop = 0`, at most 150 iterations on the coarse levels and at most 300 on the finest. The kernel size is the size of the true kernel, which is an advantage that a real use would not have.

## Measurements

- PSNR and SSIM of the image from PAM. They are the best over shifts of up to 8 pixels, without the borders, because blind deblurring cannot recover the position.
- Cosine similarity between the estimated and the true kernel, also over shifts.
- PSNR of `HyperLaplacian` with the kernel from PAM, for `λ` of 100, 500 and 2000. The paper also computes the final image with a separate method.
- Time and allocated memory.

`references.csv` has the scores of the blurred images, and of `HyperLaplacian` with the true kernel.

## How to reproduce

From the repository root, with the dataset folder in `DEBLURRING_DATASET`:

```
julia --project=experiments/pam_tuning -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/pam_tuning experiments/pam_tuning/run.jl
```

The script writes `results/references.csv`, `results/tuning.csv` and `results/test.csv`. It continues from finished rows, so delete the files to start again.

## Results

The setting with the highest mean PSNR on images 1 to 4 is `ϵ_x = 0.2`, `λ0 = 0.02` and `ϵ_k` times the number of pixels equal to 3. PSNR in dB, with `λ = 500` for `HyperLaplacian` and the kernel similarity of the new setting:

| Image | Blurred | Previous defaults | New setting | `HyperLaplacian` with the kernel from PAM | `HyperLaplacian` with the true kernel | Kernel similarity |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20.8 | 19.9 | 22.2 | 21.9 | 23.1 | 0.63 |
| 2 | 16.6 | 16.5 | 16.2 | 14.4 | 18.4 | 0.51 |
| 3 | 19.0 | 18.1 | 19.7 | 19.4 | 20.4 | 0.71 |
| 4 | 20.7 | 21.0 | 18.0 | 11.4 | 16.9 | 0.24 |
| Mean of 1 to 4 | 19.3 | 18.9 | 19.0 | 16.8 | 19.7 | 0.52 |
| 5 | 20.6 | 18.4 | 23.4 | 23.2 | 24.5 | 0.85 |
| 6 | 22.1 | 20.4 | 23.3 | 23.2 | 25.0 | 0.71 |
| 7 | 16.9 | 16.3 | 16.3 | 14.0 | 20.3 | 0.42 |
| 8 | 18.8 | 19.1 | 19.2 | 13.1 | 20.4 | 0.28 |
| Mean of 5 to 8 | 19.6 | 18.6 | 20.6 | 18.4 | 22.6 | 0.57 |

- On the test images, the new setting is better on average than the blurred image, by 1.0 dB, and than the previous defaults, by 2.0 dB. It is not worse than the previous defaults on any of them.
- It is not reliable. It beats the blurred image on five of the eight images, and on average it does not on the images used to choose it. On image 4 it is 3 dB worse than the previous defaults.
- The estimated kernel is the main weakness. With the true kernel, `HyperLaplacian` reaches a much higher PSNR on images 7 and 8.
- A separate final step does not help with these kernels.

The best three settings on images 1 to 4 differ by less than 0.2 dB, so the exact values are uncertain.

## Decision

The new setting becomes the default of `PAM`, with `ϵ_k = 4.6e-5` for images of 256×256 pixels.

## Limitations

- There are only eight images, all of one size, and four of them chose the setting.
- The largest and smallest values of the grid were not extended, and `λmin` was not varied.
- PAM knew the size of the true kernel.
