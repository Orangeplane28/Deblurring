# Blur model and conventions

## Blur model

A blurred image ``y`` is the convolution of a sharp image ``x`` with a blur kernel ``k``, plus noise ``n``:

```math
y = k * x + n, \qquad (k * x)_{ij} = \sum_{a,b} k_{ab} \, x_{i-a,\,j-b}.
```

The same kernel applies to the whole image and to every channel. Blur that changes across the image is not supported.

Blurring weakens fine detail, and dividing by the kernel's frequency response amplifies noise where that response is small. Each method adds a prior or a regularisation term to control this.

## Images

- An image is an H×W matrix or a C×H×W array with any number of channels.
- Values are finite and between 0 and 1. Scale the image first if needed. Values that noise has pushed slightly outside the range can be clamped with `clamp.(y, 0, 1)`.
- The result has the size of the input and the element type `float(eltype(y))`. `Wiener` computes in that precision. `HyperLaplacian` and `PAM` compute in `Float64` and convert at the end.
- Results are clamped to values from 0 to 1.

An array with more channels than columns is rejected, because it is probably an H×W×C image. `permutedims(y, (3, 1, 2))` converts it.

## Kernels

- A kernel is a matrix with odd side lengths, no larger than the image. Its centre element is the origin.
- Values are finite and not negative.
- The kernel is scaled to sum to 1, so that blurring keeps the average brightness.
- It is applied as a convolution. `ImageFiltering.imfilter` computes a correlation, so the two differ by a reflection of the kernel.

## Borders

| Method | Assumption outside the image |
| --- | --- |
| [`Wiener`](@ref), [`HyperLaplacian`](@ref) | The image repeats periodically |
| [`PAM`](@ref) | None. The sharp image is estimated on a larger area and cropped |

Photographs are not periodic. With the first two methods, this causes ringing near the borders.
