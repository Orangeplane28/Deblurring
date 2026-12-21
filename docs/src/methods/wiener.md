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

## Parameters

`nsr` balances sharpness against noise. Small values come close to exact inversion and amplify noise and border errors. Large values smooth more and also darken the image slightly, because the filter scales the average brightness by ``1 / (1 + \mathrm{nsr})``.

In an [experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/nonblind) on eight photographs in linear light, `nsr = 0.018` was the best single value. It raised the mean PSNR from 18.4 to 23.2 dB, and every image improved.

`boundary` sets how the borders are treated, see [Borders](@ref). The default suits photographs.

## Limits

- Strong edges may show ringing, because the method has no prior for edges.

## Cost

One Fourier transform of the kernel. For each channel two more, and six to extend the borders with `boundary=:replicate`.
