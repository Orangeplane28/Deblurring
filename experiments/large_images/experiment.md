# Large images from patches and tiles

## Objective

Check that a kernel estimated on a few patches restores a large scene, and measure the time.

## Design

The scene is a mosaic of the eight photographs of the dataset, randomly flipped or rotated, in grayscale and linear light. It is blurred with the kernel of image 1, with noise of standard deviation 0.005. `estimate_kernel` uses `PAM` on 5 patches of 256×256 pixels. `Tiled` restores the scene with `HyperLaplacian(; λ=2000)` in tiles of 1024×1024 pixels.

## How to reproduce

From the repository root, with the dataset folder in `DEBLURRING_DATASET`. The second argument is `cpu` or `gpu`:

```
julia --project=experiments/large_images -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=experiments/large_images experiments/large_images/run.jl 4096 gpu
```

## Results

On a laptop with an NVIDIA RTX 3070 Ti, and 12 threads for the CPU:

| Side | Device | Kernel (s) | Tiles (s) | Blurred (dB) | Restored (dB) | True kernel (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | GPU | 11.4 | 1.1 | 20.1 | 28.5 | 29.6 |
| 4096 | GPU | 11.5 | 2.9 | 19.7 | 27.7 | 29.3 |
| 8192 | GPU | 12.0 | 8.5 | 19.6 | 27.7 | 29.5 |
| 4096 | CPU | 8.2 | 28.0 | 19.7 | 27.7 | 29.3 |

- The time for the kernel does not depend on the size of the scene. The CPU is faster for it, because it works on all patches at once.
- The time for the tiles grows with the number of pixels. The GPU is about ten times faster.
- The kernels of the patches agree with a similarity of at least 0.86.

## Limitations

- This is not satellite data. The scene is made of photographs, and it has seams between them.
- The blur is exactly the same everywhere, which is the assumption that has to be checked on real scenes.
- One kernel and one noise level were tested. Each time was measured once.
