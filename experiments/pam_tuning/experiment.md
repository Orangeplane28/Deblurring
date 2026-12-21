# PAM parameters on real images

## Objective

Choose the prior weights and the share of edges for `PAM`, and measure how well it works on images that were not used to choose them.

This replaces a first version that ignored the gamma of the images and tuned a fixed kernel step. That step was unstable on half of the images. `PAM` now computes it.

## Design

The dataset has eight photographs of 256×256 pixels with known kernels. Each sharp image is used three times: with its own blurred image, and with the kernels of two other images. The new combinations follow the authors of the dataset: blur in linear light, gamma of 2.2, noise with a variance of 5 on a 0 to 255 scale, and rounding to 8 bits. Clipping of highlights is not added.

Images 1 to 4 choose the setting (12 cases). Images 5 to 8 test it (12 cases). The kernels are shared between the two groups, the photographs are not.

1. `λ0` of 0.05, 0.1 and 0.2 with `λmin` of 0.002, 0.005 and 0.01, using all edges.
2. With the best of these, `edge_fraction` of 1, 0.5 and 0.2.

The setting with the highest mean PSNR is chosen. The other parameters stay at their defaults, and `kernel_size` is the size of the true kernel, which is an advantage that a real use would not have.

## Measurements

- PSNR and SSIM of the gamma encoded image from PAM. They are the best over shifts of up to 8 pixels, without the borders, because blind deblurring cannot recover the position.
- Cosine similarity between the estimated and the true kernel, also over shifts. 1 is a perfect match.
- PSNR of `HyperLaplacian(; λ=2000)` with the estimated and with the true kernel.

## How to reproduce

From the repository root, with the dataset folder in `DEBLURRING_DATASET`:

```
julia --project=experiments/pam_tuning -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/pam_tuning experiments/pam_tuning/run.jl
```

The script writes `results/tuning.csv` and `results/test.csv`. It continues from finished rows, so delete the files to start again.

## Results

The chosen setting is `λ0 = 0.1`, `λmin = 0.005` and `edge_fraction = 0.5`. Mean PSNR in dB:

| Cases | Blurred | PAM, all edges | PAM, chosen | `HyperLaplacian` with the kernel from PAM | With the true kernel |
| --- | --- | --- | --- | --- | --- |
| 12 for tuning | 19.3 | 22.0 | 22.4 | 22.2 | 25.8 |
| 12 for testing | 19.5 | 20.8 | 21.6 | 21.2 | 25.9 |

Every case with the chosen setting:

| Image | Kernel of | Blurred | PAM | `HyperLaplacian` with the true kernel | Kernel similarity |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 20.8 | 23.1 | 26.3 | 0.82 |
| 1 | 3 | 21.8 | 23.7 | 26.2 | 0.89 |
| 1 | 6 | 20.9 | 24.9 | 27.2 | 0.96 |
| 2 | 2 | 16.6 | 22.7 | 24.7 | 0.92 |
| 2 | 4 | 13.9 | 20.4 | 20.8 | 0.83 |
| 2 | 7 | 14.8 | 23.3 | 24.3 | 0.96 |
| 3 | 3 | 19.0 | 18.1 | 24.8 | 0.58 |
| 3 | 5 | 19.4 | 19.0 | 27.4 | 0.76 |
| 3 | 8 | 17.3 | 17.5 | 24.6 | 0.57 |
| 4 | 1 | 23.1 | 25.2 | 29.0 | 0.86 |
| 4 | 4 | 20.7 | 24.8 | 25.0 | 0.86 |
| 4 | 6 | 23.6 | 26.3 | 29.3 | 0.96 |
| 5 | 2 | 17.8 | 19.9 | 24.6 | 0.83 |
| 5 | 5 | 20.6 | 24.7 | 27.9 | 0.88 |
| 5 | 7 | 17.8 | 22.1 | 25.3 | 0.88 |
| 6 | 3 | 22.6 | 24.2 | 26.9 | 0.84 |
| 6 | 6 | 22.1 | 19.4 | 28.3 | 0.39 |
| 6 | 8 | 21.3 | 19.1 | 25.7 | 0.57 |
| 7 | 1 | 18.2 | 22.3 | 26.2 | 0.92 |
| 7 | 4 | 15.8 | 19.8 | 21.0 | 0.87 |
| 7 | 7 | 16.9 | 20.9 | 24.3 | 0.84 |
| 8 | 2 | 19.7 | 21.1 | 27.1 | 0.65 |
| 8 | 5 | 22.3 | 23.6 | 29.0 | 0.88 |
| 8 | 8 | 18.8 | 21.4 | 24.8 | 0.82 |

- On the test cases PAM gains 2.1 dB on average and improves 10 of 12.
- It fails on image 6 with two of three kernels, and makes image 3 slightly worse with two of three. In these cases the kernel similarity is low, so the kernel estimate is the cause.
- A separate final step with the estimated kernel is not better than the image from PAM.
- The nine pairs of prior weights differ by less than 0.5 dB, so their exact values matter little.

## Limitations

- There are only eight photographs of one size, with one noise level.
- The eight kernels appear in both groups.
- The idea of selecting edges was tried after a first look at the test images. Its value was chosen on the tuning cases only.
