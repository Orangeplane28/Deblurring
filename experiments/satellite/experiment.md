# A Sentinel-2 scene

## Objective

Test `estimate_kernel` and `Tiled` on a complete, real satellite image.

## Data

Sentinel-2A, 1 May 2026, tile 31UET over the Netherlands, 10,980×10,980 pixels of 10 metres, without clouds. The level 2A product `S2A_MSIL2A_20260501T104651_N0512_R051_T31UET_20260501T173800` is hosted by Element 84 in the public bucket `sentinel-cogs`. Copernicus data may be used freely with the notice "Contains modified Copernicus Sentinel data 2026." The bands are not part of this repository.

## Design

The red band is scaled linearly so that 99.9% of the pixels are below 1. `estimate_kernel` uses `PAM` on 5 patches of 256×256 pixels, and `Tiled` uses `HyperLaplacian(; λ=2000)` in tiles of 1024×1024 pixels.

1. **Simulated blur.** The scene is taken as sharp and blurred with a known kernel: a Gaussian with a standard deviation of 1.5 pixels (defocus), or a movement of 6 pixels at 30° with a Gaussian of 0.8 pixels. Noise with a standard deviation of 0.005 is added. The result can be compared with the scene.
2. **Natural blur.** The kernel of the instrument is estimated from the scene as it is. There is no sharp image to compare with. The specification of the instrument gives the contrast that is left in the finest stripes: [0.15 to 0.3](https://sentinel.esa.int/web/sentinel/technical-guides/sentinel-2-msi/mission-performance) for bands of 10 metres.

## How to reproduce

Download `B02.tif`, `B03.tif` and `B04.tif` (180 MB each) from

```
https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/31/U/ET/2026/5/S2A_31UET_20260501_0_L2A/
```

into one folder and set `SENTINEL_FOLDER` to it. From the repository root, with `cpu` or `gpu` as argument:

```
julia --project=experiments/satellite -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/satellite experiments/satellite/run.jl gpu
julia -t auto --project=experiments/satellite experiments/satellite/picture.jl docs/src/assets
```

## Results

Simulated blur, on a laptop with an NVIDIA RTX 3070 Ti:

| Blur | Blurred (dB) | Restored (dB) | True kernel (dB) | Kernel similarity | Kernel (s) | Tiles (s) |
| :-- | --: | --: | --: | --: | --: | --: |
| Defocus | 32.2 | 34.0 | 35.4 | 0.97 | 12 | 13 |
| Movement of 6 pixels | 31.9 | 34.8 | 35.4 | 0.99 | 12 | 13 |

Natural blur:

| Kernel size | Agreement of the patches | Contrast in the finest stripes, vertical and horizontal |
| :-- | :-- | :-- |
| 5×5 | 0.97 to 1.00 | 0.51, 0.42 |
| 7×7 | 0.97 to 1.00 | 0.45, 0.37 |

- The kernels of the patches agree in all cases, so one kernel for the whole scene is a good model here.
- The gain is 1.8 dB for the defocus and 2.9 dB for the movement. The true kernels give 3.2 and 3.5 dB.
- The estimate of the natural blur is too weak: it leaves more contrast than the specification allows. The restored image is visibly sharper, but the correction is only partial.
- In the natural image, some dark pixels appear next to very bright roofs.

## Limitations

- One scene, one band and one noise level. Most of the scene is farmland.
- The scene is itself slightly blurred, so the simulated test does not start from a perfectly sharp image.
- The specification is a design requirement, not a measurement of this scene.
