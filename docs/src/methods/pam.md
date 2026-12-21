# PAM

[`PAM`](@ref) estimates the sharp image and the blur kernel together. It follows the projected alternating minimisation of [perrone2014](@citet), with the colour total variation of [blomgren1998](@citet).

!!! warning
    PAM is not reliable. With the defaults, it improved on the blurred image for five of eight photographs. Compare its output with the input before using it.

## Problem

```math
\min_{x,\,k} \; \frac12 \|k * x - y\|_2^2 + \lambda J(x)
\quad \text{subject to} \quad k \ge 0, \; \sum_{ab} k_{ab} = 1.
```

The prior is the vectorial total variation, which joins the channels ``c`` in one square root so that their edges stay aligned:

```math
J(x) = \sum_{ij} \sqrt{\sum_c (D_x x_c)_{ij}^2 + (D_y x_c)_{ij}^2 + 10^{-6}}.
```

The small constant makes it differentiable.

## Iteration

With the kernel and image of the previous iteration:

1. ``x_c \leftarrow x_c - \epsilon_x \left( k_- * (k * x_c - y_c) - \lambda \, \mathrm{div}_c \right)``, then clamp to values from 0 to 1. Here ``k_-`` is the kernel flipped in both directions, and ``-\mathrm{div}_c`` is the gradient of ``J``.
2. ``k \leftarrow k - \epsilon_k \, \nabla_k \frac12 \|k * x_1 - y_1\|_2^2``.
3. Clamp ``k`` from below and divide it by its sum.
4. ``\lambda \leftarrow \max(0.99 \lambda, \lambda_{\min})``.

The order matters. The paper shows that scaling the kernel only after its gradient step helps to avoid the solution in which nothing is deblurred.

A level stops when the residual ``\|k * x - y\| / \|y\|`` falls to `stop`, when it stops changing after 80 iterations, or at the iteration limit.

## Pyramid

The image and kernel sizes are halved until the kernel would be smaller than 3 pixels or the image smaller than 16. The coarsest level starts from a uniform kernel and a lightly smoothed copy of ``y``. Each result is enlarged to start the next level, and ``\lambda`` starts again from `λ0`.

The gradient in ``k`` is a sum over all pixels. On a level with side lengths scaled by ``s``, the step is therefore ``\epsilon_k / s^2``. For the same reason, divide `ϵ_k` by about 4 when both sides of your image are twice as long.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `kernel_size` | None | Must cover the whole blur. Too large is safer than too small, but slower |
| `λ0`, `λmin` | `0.02`, `0.0006` | First and last weight of the prior. `λmin` is from the paper |
| `ϵ_x`, `ϵ_k` | `0.2`, `4.6e-5` | Step sizes |
| `stop` | `0` | Relative residual at which a level stops |
| `max_coarse`, `max_fine` | `150`, `300` | Iteration limits |

The defaults come from an [experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/pam_tuning) on photographs of 256×256 pixels. Four images chose the setting and four others tested it. Mean PSNR in dB:

| Images | Blurred | Previous defaults | Current defaults |
| --- | --- | --- | --- |
| Used to choose | 19.3 | 18.9 | 19.0 |
| Used to test | 19.6 | 18.6 | 20.6 |

For another image size, use `ϵ_k = 3 / n` with `n` the number of pixels. On two small synthetic scenes without noise, larger steps in the image (`ϵ_x` of 0.5 to 1) gave much better results than on the photographs. Values of `ϵ_k` above about `10 / n` made some runs diverge.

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
| Lower bound on the kernel | 0 | ``10^{-6}`` before scaling |
| Start | Padded ``y`` | Padded ``y``, smoothed with 20 iterations for the first channel and 50 for the others |
| Final image | Computed by a separate non-blind method | Taken from the last iteration |

## Open questions

These points are inherited from the earlier code.

- The kernel is updated from the first channel only, although the data term covers all channels. Averaging over the channels instead changed the PSNR by -0.3 to +0.5 dB in four synthetic colour tests, so it was left as it is.
- The first channel is smoothed less than the others at the start. Equal smoothing made no measurable difference in the same tests.
- The prior does not act on the estimated pixels outside the area of ``y``.
