# Derivations and proofs

This page proves the formulas and step sizes that the methods rely on. Each statement says what it covers and what it does not.

## Convolution as a product

For a periodic image, the Fourier transform turns the convolution ``k * x`` into the product ``K X`` at every frequency. Differences between neighbours are convolutions too, so ``D_x`` and ``D_y`` become products with ``\hat D_x`` and ``\hat D_y``, and their transposes become products with the complex conjugates. Every quadratic problem below therefore splits into one scalar equation for each frequency.

## Wiener

**Claim.** The filter ``\hat X = \overline K Y / (|K|^2 + \mathrm{nsr})`` is the only minimiser of ``\|k * x - y\|^2 + \mathrm{nsr} \|x\|^2`` for a periodic image.

**Proof.** By Parseval's theorem, the objective is up to a constant factor the sum over all frequencies of ``|K X - Y|^2 + \mathrm{nsr} |X|^2``. Setting the derivative to zero gives ``(|K|^2 + \mathrm{nsr}) X = \overline K Y``. The factor on the left is positive, so the solution exists and is unique. ∎

## Hyper-Laplacian: image step

**Claim.** For fixed ``w_x, w_y`` and ``\beta > 0``, the image step on the [method page](methods/hyper_laplacian.md) minimises

```math
\frac{\lambda}{2} \|k * x - y\|^2 + \frac{\beta}{2} \|D_x x - w_x\|^2 + \frac{\beta}{2} \|D_y x - w_y\|^2 .
```

**Proof.** The objective is a convex quadratic. Its gradient is zero when

```math
\left(\lambda |K|^2 + \beta (|\hat D_x|^2 + |\hat D_y|^2)\right) X = \lambda \overline K Y + \beta \, \mathcal F(D_x^\top w_x + D_y^\top w_y)
```

at every frequency. Dividing by ``\lambda`` gives the formula. The left factor is positive: ``|\hat D_x|^2 + |\hat D_y|^2`` vanishes only at frequency zero, where ``K = \sum_{ab} k_{ab} = 1``. ∎

## Hyper-Laplacian: gradient step

**Claim.** Let ``v > 0`` and ``f(w) = |w|^{2/3} + \frac{\beta}{2} (w - v)^2``. If the equation

```math
w \, (v - w)^3 = m, \qquad m = \frac{8}{27 \beta^3}
```

has a root in ``[v/2, v)``, that root is unique and minimises ``f``. Otherwise the minimiser is 0. A root exists exactly when

```math
v \ge 2 \, m^{1/4} = 2 \left( \frac{8}{27 \beta^3} \right)^{1/4} .
```

For ``v < 0`` the solution is the same with opposite signs.

**Proof.** The minimiser lies in ``[0, v]``: a negative ``w``, or one above ``v``, can be replaced by 0 or ``v`` without increasing either term.

*Stationary points.* For ``0 < w < v``, the equation ``f'(w) = 0`` reads ``\frac{2}{3} w^{-1/3} = \beta (v - w)``. Taking the third power gives ``w (v - w)^3 = m``.

*Comparison with 0.* At a stationary point, multiplying ``f'(w) = 0`` by ``\frac{3}{2} w`` gives ``w^{2/3} = \frac{3}{2} \beta w (v - w)``. Then

```math
f(w) - f(0) = \tfrac{3}{2} \beta w (v - w) + \tfrac{\beta}{2} w^2 - \beta w v = \beta w \left( \tfrac{v}{2} - w \right) ,
```

which is at most 0 exactly when ``w \ge v/2``. So a stationary point below ``v/2`` is never better than 0, and one at or above ``v/2`` is never worse.

*Uniqueness.* The derivative of ``w (v - w)^3`` is ``(v - w)^2 (v - 4w)``, which is negative for ``v/4 < w < v``. The left side therefore falls from ``(v/2)^4`` to 0 on ``[v/2, v)`` and takes the value ``m`` at most once. It does so exactly when ``(v/2)^4 \ge m``. ∎

The threshold explains the effect of the prior: small differences, which are mostly noise, become exactly 0, and large ones are hardly changed. As ``\beta`` grows, the threshold falls.

The claim covers one step for a fixed ``\beta``. The whole problem is not convex, so there is no proof that the final image is the global minimiser.

## PAM: image step

**Claim.** For a kernel with ``k \ge 0`` and ``\sum_{ab} k_{ab} = 1``, the gradient of ``g(x) = \frac12 \|k * x - y\|^2`` is Lipschitz continuous with constant at most 1. For a fixed kernel and ``\lambda``, proximal gradient steps with exact proximal operators therefore converge for every ``\epsilon_x < 2``.

**Proof.** Write ``A`` for the map from ``x`` to ``k * x``. Young's inequality gives ``\|A x\|_2 \le \|k\|_1 \|x\|_2 = \|x\|_2``. Keeping only the pixels of ``y`` cannot make the norm larger. So ``\|A^\top A\| \le 1``, which is the Lipschitz constant of ``\nabla g(x) = A^\top (A x - y)``. Convergence of proximal gradient steps below twice the inverse of this constant is a standard result for convex problems. ∎

In the method, the kernel and ``\lambda`` change in every iteration, the proximal operator is approximated by 5 steps, and the image is clamped. The claim explains why the step size is safe. It does not prove that the whole alternation converges.

## PAM: total variation step

The proximal operator of ``\tau J`` is computed on the dual problem [chambolle2004](@citep). With ``\nabla`` the differences in both directions, its solution is ``x = z - \tau \nabla^\top p``, where ``p`` minimises ``\frac12 \|\nabla^\top p - z / \tau\|^2`` over all ``p`` with norm at most 1 at each pixel.

**Claim.** ``\|\nabla\|^2 \le 8``, so projected gradient steps on ``p`` converge for every step below ``1/4``. The package uses ``1/8``.

**Proof.** Since ``(a - b)^2 \le 2 a^2 + 2 b^2``, and each pixel appears in at most four differences, ``\|\nabla x\|^2 \le 8 \|x\|^2``. The gradient of the dual objective is Lipschitz continuous with constant ``\|\nabla \nabla^\top\| \le 8``, and projected gradient steps converge below ``2 / 8``. For several channels the bound holds for each channel, and so for their sum. ∎

## PAM: kernel step

The kernel is fitted to the differences of the image. With ``B`` the map from ``k`` to ``k * M D \bar x``, the objective is ``h(k) = \frac12 \|B k - D \bar y\|^2``. Let ``P`` be the operation that removes the mean.

**Claim 1.** The direction ``-P \nabla h(k)`` is the steepest descent direction among all changes that keep the sum of ``k``.

**Proof.** Changes that keep the sum are those with mean 0. ``P`` is the orthogonal projection onto them, and the steepest direction inside a subspace is the projection of the gradient. ∎

**Claim 2.** Let ``L`` be the largest eigenvalue of ``P B^\top B P``. Steps ``k \leftarrow k - \frac{\epsilon_k}{L} P \nabla h(k)`` never increase ``h`` when ``0 < \epsilon_k < 2``.

**Proof.** With ``d = P \nabla h(k)`` and ``t = \epsilon_k / L``, and because ``P d = d``,

```math
h(k - t d) = h(k) - t \|d\|^2 + \tfrac{t^2}{2} \|B d\|^2 \le h(k) - t \left(1 - \tfrac{t L}{2}\right) \|d\|^2 ,
```

and the bracket is positive for ``t L < 2``. ∎

The package estimates ``L`` by power iteration, which approaches it from below. The default ``\epsilon_k = 1`` leaves a factor of 2 for this error. Setting negative values to zero and scaling is not the orthogonal projection onto the constraints. [perrone2014](@citet) shows why this order helps to avoid the solution without deblurring.

## Position of a blind result

**Claim.** A blind method cannot recover the position of the image.

**Proof.** Shift the kernel by some pixels and the image by the same number in the other direction. The convolution, and therefore ``y``, stays the same. ∎

For this reason, blind results are scored at the best shift, and [`estimate_kernel`](@ref) aligns the kernels before it averages them.

## Choice of patches

Let ``S`` be the sum of ``g g^\top`` over the gradients ``g`` of a patch. For a direction ``d`` of length 1, ``d^\top S d = \sum (d^\top g)^2`` measures the edges across ``d``. Its minimum over all directions is the smaller eigenvalue of ``S``. A patch with only one straight edge has the score 0, because the image does not change along the edge and nothing can be learned about blur in that direction.
