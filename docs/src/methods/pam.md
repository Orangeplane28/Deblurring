# PAM

[`PAM`](@ref) estimates the sharp image and the blur kernel together. It follows the projected alternating minimisation of [perrone2014](@citet), with the colour total variation of [blomgren1998](@citet).

!!! warning
    PAM has not yet given reliable results in this package. In the stored tuning runs it improved on the blurred image in 7 of 21 cases, by at most 0.62 dB. Compare its output with the input before using it.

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

The order matters. The paper shows that scaling the kernel only after its gradient step helps to avoid the solution in which nothing is deblurred. The large first ``\lambda`` serves the same purpose.

A level stops when the residual ``\|k * x - y\| / \|y\|`` falls to `stop`, when it stops changing after 80 iterations, or at the iteration limit.

## Pyramid

The image and kernel sizes are halved until the kernel would be smaller than 3 pixels or the image smaller than 16. The coarsest level starts from a uniform kernel and a lightly smoothed copy of ``y``. Each result is enlarged to start the next level, and ``\lambda`` starts again from `λ0`.

The gradient in ``k`` is a sum over all pixels. On a level with side lengths scaled by ``s``, the step is therefore ``\epsilon_k / s^2``. For the same reason, divide `ϵ_k` by about 4 when both sides of your image are twice as long.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `kernel_size` | None | Must cover the whole blur. Too large is safer than too small, but slower |
| `λ0`, `λmin` | `2.0`, `0.0006` | First and last weight of the prior. `λmin` is from the paper |
| `ϵ_x`, `ϵ_k` | `0.05`, `5e-7` | Step sizes |
| `stop` | `0.01` | Relative residual at which a level stops |
| `max_coarse`, `max_fine` | `300`, `900` | Iteration limits |

Apart from `λmin`, the defaults come from tuning on single images, and they are not good general settings.

## Choosing the step sizes

These numbers come from short trials, not from a full experiment. The scores allow for a shift between the images, because blind deblurring cannot recover the position.

Two synthetic grayscale scenes of 96×96 pixels were blurred with a 9×9 motion kernel, without noise. The blurred images had a PSNR of 24.1 and 23.7 dB:

| `ϵ_x` | `λ0` | `ϵ_k` | PSNR (dB) |
| --- | --- | --- | --- |
| 0.005 | 2.0 | 2.8e-5 | 22.6, 21.9 |
| 0.05 | 2.0 | 2.8e-5 | 25.7, 25.8 |
| 0.05 | 0.2 | 3e-4 | 27.4, 27.7 |
| 0.15 | 0.02 | 3e-4 | 31.5, 32.7 |
| 0.5 | 0.02 | 3e-4 | 34.6, 36.8 |
| 1.0 | 0.005 | 3e-4 | 36.0, 38.1 |

Larger image steps and a weaker prior helped a lot. With `ϵ_k = 1e-3` some runs diverged.

Four photographs of 256×256 pixels gave a different picture, with at most 100 iterations on the coarse levels and 150 on the finest:

| Image | Blurred | Defaults | `ϵ_x = 0.5`, `λ0 = 0.02`, `ϵ_k = 4.2e-5` |
| --- | --- | --- | --- |
| 1 | 20.8 | 19.5 | 21.6 |
| 2 | 16.6 | 15.9 | 16.3 |
| 3 | 19.0 | 17.7 | 19.3 |
| 4 | 20.6 | 20.6 | 18.1 |

The second setting is a better start than the defaults on most of these images, but it is not reliable.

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
