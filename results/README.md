# Stored results

These files come from the scripts in `experiments/legacy/`.

| Files | Status |
| :-- | :-- |
| `outputs/wiener_invalid/` | Invalid. The sharp images were on a 0 to 255 scale and the blurred images on 0 to 1, so every PSNR and SSIM, and the regression fitted to them, is wrong. |
| `outputs/results_pyramid.txt` | Tuning log for PAM and the hyper-Laplacian method on one image at a time. The hyper-Laplacian parameters and the change of test image were not recorded. |
| `outputs/results.txt` | Scores without the parameters that produced them. |
| `outputs/benchmark/benchmark_pam_methods.csv` | Timings for the PAM pyramid only. An earlier version with all three PAM functions is in git history at `ec90aed`. |
| `outputs/benchmark/benchmark_imfilter.txt` | Overwritten by the PAM benchmark. `benchmark_imfilter.csv` has the filtering timings. |
