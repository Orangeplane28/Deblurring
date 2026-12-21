# Large images

Satellite and aerial scenes often have more than 10,000 pixels per side. Deblurring such an image as a whole needs many times its size in memory, and `PAM` would take hours. This page describes a first design for them.

!!! warning
    This part is new. It has been tested on synthetic scenes and on one [Sentinel-2 scene](results.md#Satellite-image).

## Idea

The camera of a satellite is far from the ground, so the blur is nearly the same in the whole scene. That splits the problem into two steps:

1. **Estimate the kernel on a few small patches.** A patch of 256×256 pixels holds enough edges. Its size does not depend on the size of the scene.
2. **Deblur the scene in overlapping tiles** with that kernel and a non-blind method.

```julia
estimate = estimate_kernel(PAM(; kernel_size=(15, 15)), y; n_patches=5)
estimate.similarity                  # do the patches agree?
x = deblur(Tiled(HyperLaplacian(; λ=2000)), y, estimate.kernel)
```

## Kernel from patches

[`estimate_kernel`](@ref) works in three steps:

1. **Choose patches.** Each patch gets the smaller eigenvalue of its structure tensor as a score. It is large only when there are edges in all directions. Water, clouds and single straight borders score low. Patches with clipped highlights or missing data are left out.
2. **Estimate a kernel on each patch** with a blind method.
3. **Combine.** Blind methods cannot recover the position of the image, so the kernels are shifted against each other. The kernel that agrees best with all others is the reference. Kernels similar to it are averaged and the others are dropped.

The third step also protects against single failures of `PAM`, for example on a patch with a repeating pattern. Low values in `similarity` mean that the kernel should not be used.

## Tiles

[`Tiled`](@ref) wraps a non-blind method. Each tile is deblurred with a margin, and only the part without the margin is kept. The margin has to be longer than the reach of the blur, because the pixels outside the tile are unknown. The default is twice the longer side of the kernel.

All tiles have the same size, so Fourier transforms and filters are prepared only once. Memory use depends on the size of a tile, not on the size of the scene.

## Files larger than memory

Input and output can be memory-mapped. The tiles are then read from the disk and written back one at a time:

```julia
using Mmap

y = mmap("scene.bin", Matrix{Float32}, (30_000, 30_000))
x = mmap("restored.bin", Matrix{Float32}, size(y))
method = Tiled(HyperLaplacian(; λ=2000); tile_size=(2048, 2048))
deblur!(x, complete_deblur(method, y, kernel), y)
```

Values have to lie between 0 and 1. Satellite products are often integers in linear units, so divide them by their largest possible value and do not use [`to_linear`](@ref).

## On a GPU

With `to=CuArray`, each patch or tile is moved to the GPU, processed there and moved back. The scene itself does not have to fit on the GPU:

```julia
using CUDA

estimate = estimate_kernel(PAM(; kernel_size=(15, 15)), y; to=CuArray)
x = deblur(Tiled(HyperLaplacian(; λ=2000); tile_size=(2048, 2048), to=CuArray), y, estimate.kernel)
```

## Results

A test scene made of photographs, blurred with a known kernel, on a laptop with an NVIDIA RTX 3070 Ti and 12 CPU threads:

| Side | Device | Kernel (s) | Tiles (s) | Blurred (dB) | Restored (dB) | True kernel (dB) |
| --: | :-- | --: | --: | --: | --: | --: |
| 2048 | GPU | 11.4 | 1.1 | 20.1 | 28.5 | 29.6 |
| 4096 | GPU | 11.5 | 2.9 | 19.7 | 27.7 | 29.3 |
| 8192 | GPU | 12.0 | 8.5 | 19.6 | 27.7 | 29.5 |
| 4096 | CPU | 8.2 | 28.0 | 19.7 | 27.7 | 29.3 |

The [experiment](https://github.com/Orangeplane28/Deblurring/tree/main/experiments/large_images) describes the details.

## Next steps

- **More scenes.** Test on other sensors and on scenes with a measured blur.
- **Small blur.** `PAM` underestimates the blur of the Sentinel-2 instrument, which is narrower than a pixel or two.
- **Varying blur.** If kernels differ between regions, estimate one per region and blend them between tiles. `estimate_kernel` already returns the kernel and position of every patch.
- **GeoTIFF files.** Read and write tiles with ArchGDAL.jl, which also keeps the map coordinates.
- **Missing data.** Scenes have empty borders and clouds. `estimate_kernel` skips patches with missing pixels, but `Tiled` treats them as black. A mask in the data term would avoid ringing around them.
- **Many bands.** Bands can have different blur. Estimate a kernel for each band, or for groups of bands from the same sensor.
