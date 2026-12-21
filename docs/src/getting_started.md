# Getting started

This page makes a small synthetic image, blurs it with a known kernel, and restores it. The code runs when the documentation is built, so the printed numbers come from the current version.

## A test image

```@example start
using Deblurring
using ImageFiltering: centered, imfilter, reflect

sharp = fill(0.3, 64, 64)
sharp[16:32, 16:48] .= 0.8
sharp[40:56, 8:24] .= 0.6

kernel = [exp(-(i^2 + j^2) / 4) for i in -4:4, j in -4:4]
kernel ./= sum(kernel)

# imfilter computes a correlation, so the kernel is reflected to get a convolution.
blurred = imfilter(sharp, reflect(centered(kernel)), "circular")

psnr(x) = -10 * log10(sum(abs2, x .- sharp) / length(sharp))
round(psnr(blurred); digits=2)
```

`psnr` is the peak signal-to-noise ratio in decibels. Larger values are closer to the sharp image.

## When the kernel is known

Choose a method, then call [`deblur`](@ref) with the blurred image and the kernel.

```@example start
restored = deblur(Wiener(1e-3; boundary=:periodic), blurred, kernel)
round(psnr(restored); digits=2)
```

```@example start
restored = deblur(HyperLaplacian(; λ=2000, boundary=:periodic), blurred, kernel)
round(psnr(restored); digits=2)
```

This image has no noise and wraps around at its borders, which is the easiest case for both methods. `boundary=:periodic` tells them that it wraps around. Leave it out for photographs.

## When the kernel is unknown

Blind methods take only the image and return the image and the kernel. The iteration limits here are small to keep the example short, so do not expect a good result.

```@example start
method = PAM(; kernel_size=(9, 9), max_coarse=20, max_fine=20)
restored, estimated = deblur(method, blurred)
size(restored), size(estimated), sum(estimated) ≈ 1
```

Take the final image from a non-blind method with the estimated kernel:

```@example start
restored = deblur(HyperLaplacian(; λ=2000), blurred, estimated)
size(restored)
```

## Photographs

Load images with a package such as Images.jl and convert them to arrays from 0 to 1:

```julia
using Images

y = Float64.(channelview(RGB.(load("blurred.png"))))  # 3×H×W
x = from_linear(deblur(HyperLaplacian(; λ=2000), to_linear(y), kernel))
save("restored.png", colorview(RGB, x))
```

[`to_linear`](@ref) undoes the gamma encoding of the file, because blur happens in linear light. See [Blur model and conventions](conventions.md).

Some files, such as TIFF files with decimal values, are not on this scale. Check `extrema(y)` first and divide by the right constant. Deblurring.jl stops with an error when values are outside the range.

## Several images of the same size

[`complete_deblur`](@ref) does the preparation once, and [`deblur!`](@ref) reuses it:

```@example start
recipe = complete_deblur(Wiener(1e-3), blurred, kernel)
output = similar(blurred)
deblur!(output, recipe, blurred)
output == deblur(Wiener(1e-3), blurred, kernel)
```
