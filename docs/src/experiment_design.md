# Experiment design

Every experiment has its own folder in [`experiments/`](https://github.com/Orangeplane28/Deblurring/tree/main/experiments) with a script, its environment and a report. The rules below apply to all of them. The [results](results.md) are on their own page.

## Questions

| Experiment | Question | Data |
| :-- | :-- | :-- |
| [Gamma and borders](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/nonblind/experiment.md) | What do linear light and extended borders gain with a known kernel? | 8 photographs |
| [PAM parameters](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/pam_tuning/experiment.md) | Which parameters work, and how well on other photographs? | 36 cases from 8 photographs |
| [Levin et al.](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/levin/experiment.md) | How does `PAM` compare with published methods? | 32 images with real camera shake |
| [Large images](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/large_images/experiment.md) | Does one kernel from patches work, and how fast is it? | Mosaics of up to 8192×8192 pixels |
| [Satellite image](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/satellite/experiment.md) | Does it work on a real scene? | A Sentinel-2 scene of 10,980×10,980 pixels |

## Rules

- **Separate images for tuning and testing.** The parameters of `PAM` were chosen on photographs 1 to 4 and on images 1 and 2 of Levin et al. The others test them. The parameters of `Wiener` and `HyperLaplacian` were chosen on all eight photographs, so their results there are slightly optimistic.
- **The kernel is scored through the final image.** As in the paper on `PAM`, a non-blind method restores the image with the estimated kernel. The same method with the true kernel shows the best possible result.
- **Blind results are scored at the best shift**, because the [position cannot be recovered](derivations.md#Position-of-a-blind-result). Borders are left out.
- **Every case is reported**, including those that fail.

## Measures

| Measure | Meaning |
| :-- | :-- |
| PSNR | ``-10 \log_{10}`` of the mean squared error, in decibels. Larger is better. 3 dB more means half the squared error |
| Error ratio | Squared error with the estimated kernel divided by the one with the true kernel. 1 is ideal |
| Kernel similarity | Cosine similarity between the estimated and the true kernel at the best shift. 1 is ideal |

## Limits

- `PAM` always got the size of the true kernel. In real use it has to be guessed.
- There are few different photographs, and each test uses one noise level.
- The test photographs were seen while `PAM` was being improved. Only the parameter values were chosen without them.
