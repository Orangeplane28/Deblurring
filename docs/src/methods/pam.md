# PAM

[`PAM`](@ref) estimates the sharp image and the blur kernel together. It follows the projected alternating minimisation of [perrone2014](@citet), with the colour total variation of [blomgren1998](@citet).

!!! warning
    PAM does not work equally well on every photograph. In a test on 24 cases the final image was always better than the blurred one, but in one of them it had more than three times the squared error that the true kernel gives. Compare the result with the input before using it.

## Use

The image must be in linear light, so convert files with [`to_linear`](@ref) first:

```julia
y_linear = to_linear(y)
_, k = deblur(PAM(; kernel_size=(15, 15)), y_linear)
x = from_linear(deblur(HyperLaplacian(; λ=2000), y_linear, k))
```

As in the paper, the final image comes from a separate non-blind method with the estimated kernel. The image that `PAM` returns belongs to the kernel estimation: its prior is strong and removes fine texture.

## Problem

```math
\min_{x,\,k} \; \frac12 \|k * x - y\|_2^2 + \lambda J(x)
\quad \text{subject to} \quad k \ge 0, \; \sum_{ab} k_{ab} = 1.
```

The prior is the vectorial total variation, which joins the channels ``c`` in one square root so that their edges stay aligned:

```math
J(x) = \sum_{ij} \sqrt{\sum_c (D_x x_c)_{ij}^2 + (D_y x_c)_{ij}^2}.
```

## Iteration

With the kernel and image of the previous iteration:

1. ``x \leftarrow \mathrm{prox}_{\epsilon_x \lambda J} \left( x - \epsilon_x \, k_- * (k * x - y) \right)``, then clamp to values from 0 to 1. Here ``k_-`` is the kernel flipped in both directions.
2. ``k \leftarrow k - \frac{\epsilon_k}{L} \, g``, where ``g`` is the gradient described below.
3. Set negative values of ``k`` to zero and divide it by its sum.
4. ``\lambda \leftarrow \max(0.99 \lambda, \lambda_{\min})``.

At the end, kernel values below `kernel_threshold` times the maximum are set to zero and the kernel is scaled again. They are mostly faint noise, which the final non-blind step would amplify.

The order matters. The paper shows that scaling the kernel only after its gradient step helps to avoid the solution in which nothing is deblurred.

A level stops when the residual ``\|k * x - y\| / \|y\|`` falls to `stop`, when it stops changing after 80 iterations, or at the iteration limit.

## Pyramid

The image and kernel sizes are halved until the kernel would be smaller than 3 pixels or the image smaller than 16. The coarsest level starts from a uniform kernel and a copy of ``y`` with replicated borders. Each result is enlarged to start the next level, and ``\lambda`` starts again from `λ0`.

## Image step

The proximal operator

```math
\mathrm{prox}_{\tau J}(z) = \arg\min_x \; \frac12 \|x - z\|_2^2 + \tau J(x)
```

removes noise from ``z``. It is computed with 5 steps on its dual problem [chambolle2004](@citep), which start from the result of the previous iteration. The kernel is nonnegative with sum 1, so the data term is stable for `ϵ_x` below 2, whatever the value of ``\lambda``.

Earlier versions stepped along the gradient of a smoothed ``J`` instead. That gradient changes very quickly where ``x`` is nearly flat, so the step was far too long for large ``\lambda``. On one photograph with ``\lambda = 0.1``, the objective rose from 268 to 1355 and the image filled with noise. With the proximal step it falls to 86.

## Kernel step

With ``\bar x`` and ``\bar y`` the averages over the channels, the kernel is fitted to the differences between neighbouring pixels:

```math
\min_k \; \frac12 \sum_{d \in \{x, y\}} \|k * M D_d \bar x - D_d \bar y\|_2^2.
```

- **Edges instead of brightness.** Large smooth areas say little about the blur but dominate the sum over brightness values.
- **Strong edges only.** The mask ``M`` keeps the pixels with the strongest differences in ``\bar x``. `edge_fraction` is the share that is kept. The rest is mostly noise and texture.
- **Fixed sum.** The mean of the gradient is removed, because the sum of ``k`` is fixed. Otherwise the same large number is added to every value, and scaling then flattens the kernel.
- **Step length.** ``L`` is the largest eigenvalue of this quadratic problem. It is found by power iteration and updated every 20 iterations. A step is stable when `ϵ_k` is below 2.

Earlier versions used a fixed step. The largest stable step differs a lot between images, and the fixed one was 7 to 11 times too long on four of eight photographs. It flattened the kernel even when it started from the true one.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `kernel_size` | None | Must cover the whole blur. Too large is safer than too small, but slower |
| `λ0`, `λmin` | `0.03`, `0.0006` | First and last weight of the prior |
| `ϵ_x` | `1` | Step size for the image. Must be below 2 |
| `ϵ_k` | `1` | Step size for the kernel, relative to the stable step |
| `edge_fraction` | `0.2` | Share of the pixels that the kernel is estimated from |
| `kernel_threshold` | `0.05` | Kernel values below this share of the maximum are removed at the end |
| `stop` | `0` | Relative residual at which a level stops |
| `max_coarse`, `max_fine` | `300`, `400` | Iteration limits |

The prior weights, `edge_fraction` and `kernel_threshold` come from an [experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/pam_tuning) on photographs. Four sharp images chose the values and four others tested them. The value of `edge_fraction` was also chosen on half of the images of [levin2009](@citet), in a [second experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/levin). The final image is computed by [`HyperLaplacian`](@ref) with the estimated kernel. The error ratio of [levin2009](@citet) divides its squared error by the one with the true kernel:

| Cases | Blurred (dB) | Final image (dB) | With the true kernel (dB) | Median error ratio |
| --- | --- | --- | --- | --- |
| 12 for tuning | 19.4 | 23.4 | 25.8 | 1.22 |
| 24 for testing | 19.5 | 23.8 | 25.9 | 1.35 |
| Levin et al., 16 for tuning | 22.6 | 31.2 | 32.2 | 1.24 |
| Levin et al., 16 for testing | 23.4 | 31.4 | 33.7 | 1.77 |

The remaining distance to the true kernel shows that the kernel estimate limits the result. It is hardest for photographs with a repeating pattern, such as a facade of identical windows, because shifted copies of the blur explain them almost as well.

The estimated kernel can also drift towards the edge of its window, where a part of it is cut off. If the kernel touches the edge, try a larger `kernel_size`.

## Diagnostics

The recipe keeps the iterations and the last residual of each level:

```julia
recipe = complete_deblur(PAM(; kernel_size=(15, 15)), y)
x = deblur!(similar(y), recipe, y)
recipe.kernel, recipe.iterations, recipe.residuals
```

## Differences from the paper

| | Paper | This package |
| --- | --- | --- |
| Prior | Total variation | Vectorial total variation |
| Kernel step | From all pixel values, with an unspecified step size | From strong edges, with the mean removed and a computed step size |
| Image step | Along the gradient of the total variation | Proximal step |
| Final kernel | As estimated | Faint values removed |
