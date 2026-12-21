# Wiener

[`Wiener`](@ref) is a direct filter for a known kernel. It is fast, has one parameter, and is a good first method to try.

## Formula

Let ``Y`` and ``K`` be the Fourier transforms of the blurred image and the centred kernel. Each channel is restored by

```math
\hat X = \frac{\overline{K}}{|K|^2 + \mathrm{nsr}} \, Y.
```

This is the minimiser of

```math
\|k * x - y\|_2^2 + \mathrm{nsr} \, \|x\|_2^2
```

for a periodic image. The classical Wiener filter uses a noise-to-signal ratio for each frequency. Here it is one constant.

## Parameter

`nsr` balances sharpness against noise. Small values come close to exact inversion and amplify noise and border errors. Large values smooth more and also darken the image slightly, because the filter scales the average brightness by ``1 / (1 + \mathrm{nsr})``.

In an [experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/wiener_nsr) on eight images, the best value was between 0.01 and 0.1. It improved the PSNR by 1.1 to 4.5 dB on seven images. One image was worse than its blurred input at every value.

## Limits

- The image is assumed to be periodic. With ordinary borders and a small `nsr`, the result can be worse than the blurred input.
- Strong edges may show ringing, because the method has no prior for edges.

## Cost

One Fourier transform of the kernel, and two for each channel.
