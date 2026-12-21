# Hyper-Laplacian

[`HyperLaplacian`](@ref) restores an image with a known kernel, following [krishnan2009](@citet). Most neighbouring pixels in photographs are similar and a few differ strongly. The prior favours such images, so it keeps edges sharper than a quadratic penalty does.

## Problem

Each channel minimises

```math
\frac{\lambda}{2} \|k * x - y\|_2^2 + \sum_{ij} |D_x x|_{ij}^{2/3} + |D_y x|_{ij}^{2/3},
```

where ``D_x`` and ``D_y`` are differences between neighbouring pixels. The weight ``\lambda`` is on the data term, so **a larger `λ` smooths less**.

## Algorithm

Half-quadratic splitting introduces auxiliary gradients ``w_x`` and ``w_y``, and adds the penalty ``\frac{\beta}{2} \|w - Dx\|_2^2``. For each ``\beta`` there are two steps.

**Gradient step.** With ``v`` a pixel of ``D_x x`` or ``D_y x``, solve

```math
\min_w \; |w|^{2/3} + \frac{\beta}{2} (w - v)^2.
```

Where ``w \neq 0``, the solution is a root of a quartic equation. Algorithm 3 of the paper gives the roots in closed form. The method takes the real root between ``v/2`` and ``v`` in magnitude, or 0 when there is none. The [derivations](../derivations.md) prove that this is the minimiser.

**Image step.** The problem in ``x`` is quadratic and is solved exactly in the frequency domain:

```math
X = \frac{\overline{K} Y + \frac{\beta}{\lambda} \mathcal F\left(D_x^\top w_x + D_y^\top w_y\right)}
         {|K|^2 + \frac{\beta}{\lambda} \left(|\hat D_x|^2 + |\hat D_y|^2\right)}.
```

Here ``\hat D_x`` and ``\hat D_y`` are the frequency responses of the differences. Then ``\beta`` is multiplied by `β_rate`. The iteration ends when ``\beta`` reaches `β_max`.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `λ` | None | Weight of the data term. Lower it for noisier images. `2000` was best on eight [test photographs](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/nonblind) |
| `β0`, `β_rate`, `β_max` | `1`, `2√2`, `256` | Penalty schedule from the paper. It gives six iterations |
| `boundary` | `:replicate` | How to treat the borders, see [Borders](@ref) |

## Limits

- The exponent is fixed at 2/3. The paper also covers 1/2 and general exponents.
- Highlights that the camera clipped do not follow the blur model and are not treated separately.
- The problem is not convex, so the result depends on the starting image, which is ``y``.

## Cost

For each channel, one Fourier transform of the image, two in each iteration, and six to extend the borders with `boundary=:replicate`. The gradient step is computed for each pixel in each iteration.
