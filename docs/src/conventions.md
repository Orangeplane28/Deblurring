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
- The result has the size of the input and the element type `float(eltype(y))`. `Wiener` computes in that precision. `HyperLaplacian` and `PAM` compute in `Float64`, or in `Float32` on a [GPU](gpu.md), and convert at the end.
- Results are clamped to values from 0 to 1.

An array with more channels than columns is rejected, because it is probably an H×W×C image. `permutedims(y, (3, 1, 2))` converts it.

## Gamma

Blur happens in linear light, where values are proportional to the amount of light. Most image files are gamma encoded, so that values are closer to how bright they look. The model above does not hold for encoded values. Convert such an image first, and convert the result back:

```julia
x = from_linear(deblur(HyperLaplacian(; λ=2000), to_linear(y), k))
```

[`to_linear`](@ref) uses a power of 2.2, which is close to the sRGB curve of common files. Raw camera data and simulated images are often linear already.

## Kernels

- A kernel is a matrix with odd side lengths, no larger than the image. Its centre element is the origin.
- Values are finite and not negative.
- The kernel is scaled to sum to 1, so that blurring keeps the average brightness.
- It is applied as a convolution. `ImageFiltering.imfilter` computes a correlation, so the two differ by a reflection of the kernel.

## Borders

[`Wiener`](@ref) and [`HyperLaplacian`](@ref) use Fourier transforms, which treat the image as periodic. Their `boundary` keyword sets what happens at the borders:

| Value | Effect |
| :-- | :-- |
| `:replicate` (default) | Extends the image by copying its border pixels, and blends the added frame so that opposite sides match |
| `:periodic` | Uses the image as it is. Correct only when it really wraps around |

Without the extension, photographs show strong ringing. On eight test photographs it gained 2.8 dB for `Wiener` and 5.6 dB for `HyperLaplacian` ([experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/nonblind)).

[`PAM`](@ref) assumes nothing outside the image. It estimates the sharp image on a larger area and crops it.
