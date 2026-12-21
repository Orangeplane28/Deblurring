# PAM parameters on real images

## Objective

Choose the parameters of `PAM`, and measure how well it works on images that were not used to choose them.

This replaces a version that scored the image from `PAM` itself. The paper scores the image that a separate non-blind method computes with the estimated kernel, and so does this version. `PAM` also has a stable image step now.

## Design

The dataset has eight photographs of 256×256 pixels with known kernels. Each sharp image is used with its own blurred image and with the kernels of other images. The new combinations follow the authors of the dataset: blur in linear light, gamma of 2.2, noise with a variance of 5 on a 0 to 255 scale, and rounding to 8 bits. Clipping of highlights is not added.

Images 1 to 4 with three kernels each choose the setting (12 cases). Images 5 to 8 with six kernels each test it (24 cases). The kernels are shared between the two groups, the photographs are not. The parameters are chosen in this order, starting from `λ0 = 0.03`, `λmin = 0.002`, `edge_fraction = 0.5` and `kernel_threshold = 0.05`:

1. `λ0` of 0.01, 0.03 and 0.1 with `λmin` of 0.0006, 0.002 and 0.005.
2. `edge_fraction` of 0.2, 0.5 and 1.
3. `kernel_threshold` of 0, 0.05 and 0.1.

The value with the highest mean PSNR of the final image is chosen. `kernel_size` is the size of the true kernel, which is an advantage that a real use would not have.

## Measurements

- The final image is `HyperLaplacian(; λ=2000)` with the estimated kernel. The paper uses the related method of Levin et al. with an exponent of 0.8 instead of 2/3.
- PSNR and SSIM of the gamma encoded image. They are the best over shifts of up to 8 pixels in steps of a quarter pixel, without the borders, because blind deblurring cannot recover the position.
- Error ratio, as in the paper: the squared error of the final image divided by the squared error with the true kernel. 1 means that the estimated kernel is as good as the true one.
- Cosine similarity between the estimated and the true kernel over shifts. 1 is a perfect match.

## How to reproduce

From the repository root, with the dataset folder in `DEBLURRING_DATASET`:

```
julia --project=experiments/pam_tuning -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/pam_tuning experiments/pam_tuning/run.jl
```

The script writes `results/tuning.csv` and `results/test.csv`. It continues from finished rows, so delete the files to start again.

## Results

The chosen setting is `λ0 = 0.03`, `λmin = 0.0006`, `edge_fraction = 0.5` and `kernel_threshold = 0.05`. The previous version of `PAM` was scored in the same way:

| Cases | | Blurred | Previous version | This version | True kernel |
| --- | --- | --- | --- | --- | --- |
| 12 for tuning | Mean PSNR (dB) | 19.4 | 22.7 | 23.6 | 25.8 |
| | Better than blurred | | 9 | 10 | |
| | Median error ratio | | 1.50 | 1.22 | 1 |
| 24 for testing | Mean PSNR (dB) | 19.5 | 21.4 | 22.7 | 25.9 |
| | Better than blurred | | 19 | 24 | |
| | Median error ratio | | 2.36 | 1.95 | 1 |
| | Error ratio of at most 3 | | 13 | 18 | |

Every case with the chosen setting:

| Image | Kernel of | Blurred | Final image | With the true kernel | Error ratio | Kernel similarity |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 20.9 | 25.4 | 26.3 | 1.2 | 0.96 |
| 1 | 3 | 21.8 | 25.5 | 26.2 | 1.2 | 0.89 |
| 1 | 6 | 20.9 | 26.0 | 27.2 | 1.3 | 0.97 |
| 2 | 2 | 16.7 | 24.1 | 24.7 | 1.2 | 0.92 |
| 2 | 4 | 13.9 | 20.0 | 20.8 | 1.2 | 0.98 |
| 2 | 7 | 14.9 | 21.8 | 24.3 | 1.8 | 0.95 |
| 3 | 3 | 19.0 | 19.0 | 24.8 | 3.8 | 0.69 |
| 3 | 5 | 19.5 | 19.5 | 27.4 | 6.1 | 0.78 |
| 3 | 8 | 17.3 | 19.6 | 24.6 | 3.2 | 0.75 |
| 4 | 1 | 23.3 | 28.2 | 29.0 | 1.2 | 0.97 |
| 4 | 4 | 20.7 | 25.2 | 25.0 | 1.0 | 0.96 |
| 4 | 6 | 23.6 | 28.5 | 29.3 | 1.2 | 0.93 |
| 5 | 1 | 18.4 | 21.3 | 26.6 | 3.3 | 0.84 |
| 5 | 2 | 17.8 | 19.3 | 24.6 | 3.4 | 0.77 |
| 5 | 5 | 20.7 | 26.6 | 27.9 | 1.4 | 0.92 |
| 5 | 6 | 18.7 | 24.8 | 26.9 | 1.6 | 0.86 |
| 5 | 7 | 17.8 | 22.9 | 25.3 | 1.7 | 0.86 |
| 5 | 8 | 17.1 | 22.2 | 24.3 | 1.6 | 0.92 |
| 6 | 1 | 21.9 | 24.4 | 26.5 | 1.6 | 0.88 |
| 6 | 2 | 21.3 | 22.1 | 26.3 | 2.6 | 0.57 |
| 6 | 3 | 22.6 | 24.2 | 26.9 | 1.9 | 0.75 |
| 6 | 6 | 22.2 | 23.6 | 28.3 | 2.9 | 0.79 |
| 6 | 7 | 22.0 | 24.6 | 26.5 | 1.5 | 0.79 |
| 6 | 8 | 21.4 | 24.3 | 25.7 | 1.4 | 0.76 |
| 7 | 1 | 18.3 | 24.8 | 26.2 | 1.4 | 0.94 |
| 7 | 2 | 17.6 | 22.3 | 25.4 | 2.0 | 0.81 |
| 7 | 3 | 19.4 | 24.7 | 26.0 | 1.4 | 0.95 |
| 7 | 4 | 15.9 | 20.8 | 21.0 | 1.1 | 0.96 |
| 7 | 7 | 16.9 | 22.2 | 24.3 | 1.6 | 0.95 |
| 7 | 8 | 16.2 | 18.4 | 21.9 | 2.3 | 0.83 |
| 8 | 1 | 20.5 | 22.0 | 27.5 | 3.5 | 0.76 |
| 8 | 2 | 19.7 | 22.1 | 27.1 | 3.2 | 0.73 |
| 8 | 3 | 21.5 | 22.0 | 27.6 | 3.6 | 0.71 |
| 8 | 4 | 17.9 | 19.1 | 24.0 | 3.1 | 0.72 |
| 8 | 5 | 22.4 | 25.9 | 29.0 | 2.0 | 0.88 |
| 8 | 8 | 18.8 | 21.0 | 24.8 | 2.4 | 0.76 |

- Images 3 and 8 gain the least. Image 3 shows a facade of identical windows, so shifted copies of the blur explain it almost as well as the true one.
- Removing faint kernel values helps: a threshold of 0.05 gives 0.5 dB more than none on the tuning cases.
- The nine pairs of prior weights differ by less than 0.7 dB.

## Limitations

- There are only eight photographs of one size, with one noise level.
- The eight kernels appear in both groups.
- The test images were seen while the changes to `PAM` were developed. Only the parameter values were chosen without them.
