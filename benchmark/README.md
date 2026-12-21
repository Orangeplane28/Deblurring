# Benchmarks

| Script | Measures |
| :-- | :-- |
| `benchmarks.jl` | Time and memory of each method on the CPU |
| `gpu.jl` | Time on the CPU and on an NVIDIA GPU. The documentation page "Running on a GPU" has the results |

## CPU

From the repository root:

```
julia --project=benchmark -e "using Pkg; Pkg.instantiate()"
julia --project=benchmark benchmark/benchmarks.jl
```

Results for synthetic images with three channels, on an Intel i9-12900H with Julia 1.12.4 and one FFT thread. The values are medians. `PAM` runs only 20 iterations on each pyramid level here. A full run has up to 400 iterations on the finest level, so it takes much longer.

Time in milliseconds:

| Image | Kernel | Wiener | HyperLaplacian | PAM |
| :-- | :-- | --: | --: | --: |
| 64×64 | 9×9 | 2.7 | 76.3 | 33.6 |
| 64×64 | 19×19 | 4.0 | 112.9 | 51.6 |
| 128×128 | 9×9 | 10.9 | 247.6 | 122.6 |
| 128×128 | 19×19 | 15.5 | 321.1 | 186.3 |
| 256×256 | 9×9 | 50.5 | 869.0 | 705.7 |
| 256×256 | 19×19 | 63.1 | 1034.1 | 657.1 |

Memory in megabytes:

| Image | Kernel | Wiener | HyperLaplacian | PAM |
| :-- | :-- | --: | --: | --: |
| 64×64 | 9×9 | 6.6 | 24.7 | 6.9 |
| 64×64 | 19×19 | 10.1 | 38.5 | 9.4 |
| 128×128 | 9×9 | 21.3 | 80.1 | 24.3 |
| 128×128 | 19×19 | 28.8 | 108.7 | 29.3 |
| 256×256 | 9×9 | 80.8 | 302.7 | 91.4 |
| 256×256 | 19×19 | 88.8 | 333.5 | 103.2 |
