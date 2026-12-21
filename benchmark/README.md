# Benchmarks

`gpu.jl` compares the CPU with an NVIDIA GPU. Its results are in the documentation page "Running on a GPU". `benchmarks.jl` measures the time and memory of each method on synthetic colour images. PAM runs 20 iterations on each pyramid level, so its times are not those of a full run. From the repository root:

```
julia --project=benchmark -e "using Pkg; Pkg.instantiate()"
julia --project=benchmark benchmark/benchmarks.jl
```

Results on an Intel i9-12900H with Julia 1.12.4 and one FFT thread, as medians:

| Method | Image size | Kernel size | Time (ms) | Memory (MB) |
| --- | --- | --- | --- | --- |
| Wiener | 64 | 9 | 2.6 | 6.1 |
| HyperLaplacian | 64 | 9 | 72.6 | 24.0 |
| PAM, 20 iterations per level | 64 | 9 | 29.0 | 10.2 |
| Wiener | 64 | 19 | 3.8 | 9.5 |
| HyperLaplacian | 64 | 19 | 107.8 | 37.5 |
| PAM, 20 iterations per level | 64 | 19 | 46.3 | 13.9 |
| Wiener | 128 | 9 | 10.8 | 19.9 |
| HyperLaplacian | 128 | 9 | 236.4 | 77.8 |
| PAM, 20 iterations per level | 128 | 9 | 110.7 | 36.1 |
| Wiener | 128 | 19 | 14.7 | 26.9 |
| HyperLaplacian | 128 | 19 | 328.0 | 105.8 |
| PAM, 20 iterations per level | 128 | 19 | 182.0 | 43.3 |
| Wiener | 256 | 9 | 48.1 | 75.1 |
| HyperLaplacian | 256 | 9 | 934.6 | 294.1 |
| PAM, 20 iterations per level | 256 | 9 | 680.0 | 135.1 |
| Wiener | 256 | 19 | 60.0 | 82.7 |
| HyperLaplacian | 256 | 19 | 1019.3 | 324.1 |
| PAM, 20 iterations per level | 256 | 19 | 663.7 | 152.3 |
