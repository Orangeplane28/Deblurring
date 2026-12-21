# Optimisations

This page lists what makes the methods fast or accurate, and why. The [derivations](derivations.md) prove the step sizes.

## All methods

| Optimisation | Effect |
| :-- | :-- |
| Convolutions in the frequency domain | The cost for ``N`` pixels is ``O(N \log N)`` and does not depend on the size of the kernel |
| Transform sizes with only the factors 2, 3, 5 and 7 | Fourier transforms are fast at these sizes. The added border is made slightly wider to reach them |
| Borders extended and blended | Avoids ringing from the periodic transform. This gave more than any parameter in the [experiment on borders](https://github.com/Orangeplane28/Deblurring/blob/main/experiments/nonblind/experiment.md) |
| Recipes | Filters, transforms of the kernel and buffers are prepared once and reused for images of the same size |

## Hyper-Laplacian

| Optimisation | Effect |
| :-- | :-- |
| Closed form for the gradient step | The roots of a quartic replace an iteration for each pixel |
| Exact image step | One division for each frequency replaces an inner solver |
| Growing penalty ``\beta`` | Six iterations are enough with the default schedule |

## PAM

| Optimisation | Effect |
| :-- | :-- |
| Pyramid from coarse to fine | Large blur is small on the coarse levels, so each level starts close to its solution |
| Proximal image step | Stable for every weight of the prior. The earlier explicit step diverged for large weights |
| Warm start of the dual variable | 5 inner steps for each iteration are enough |
| Kernel step of length ``\epsilon_k / L`` | Adapts to each image. The earlier fixed step was 7 to 11 times too long on four of eight photographs |
| Eigenvector kept between iterations | ``L`` needs 3 steps of power iteration, once every 20 iterations |
| Kernel fitted to the strongest 20% of the edges | Leaves out noise and fine texture. It raised the result on 24 test cases from 22.7 to 23.8 dB, compared with 50% |
| Small kernel values removed | They are mostly noise that the final step would amplify |
| Real transforms with prepared plans and buffers | Half the work of complex transforms, and few allocations |

## Large images and GPUs

| Optimisation | Effect |
| :-- | :-- |
| Kernel from a few patches | The time does not depend on the size of the scene |
| Tiles of the same size | One recipe serves all tiles, and memory depends only on the size of a tile |
| Threads | On the CPU, tiles and patches run at the same time |
| Same code on the GPU | Up to 37 times faster than one CPU thread, see [Running on a GPU](gpu.md) |

## Cost in Fourier transforms

For each channel with extended borders:

| Method | Transforms |
| :-- | :-- |
| [`Wiener`](@ref) | 8, of which 6 extend the borders |
| [`HyperLaplacian`](@ref) | 19 with the default schedule: 6 for the borders, 1 for the image and 2 in each of 6 iterations |
| [`PAM`](@ref) | 4 in each iteration, and 10 more that all channels share. A run has up to 400 iterations on the finest level |

`boundary=:periodic` saves the 6 transforms for the borders. The [benchmark](https://github.com/Orangeplane28/Deblurring/tree/main/benchmark) measures time and memory.
