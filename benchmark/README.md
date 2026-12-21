# Benchmarks

`benchmarks.jl` measures the time and memory of each method on synthetic colour images. PAM runs 20 iterations on each pyramid level, so its times are not those of a full run. From the repository root:

```
julia --project=benchmark -e "using Pkg; Pkg.instantiate()"
julia --project=benchmark benchmark/benchmarks.jl
```

Results on an Intel i9-12900H with Julia 1.12.4 and one FFT thread, as medians:

| Method | Image size | Kernel size | Time (ms) | Memory (MB) |
| --- | --- | --- | --- | --- |
| Wiener | 64 | 9 | 2.5 | 6.1 |
| HyperLaplacian | 64 | 9 | 69.8 | 24.0 |
| PAM, 20 iterations per level | 64 | 9 | 21.7 | 11.3 |
| Wiener | 64 | 19 | 3.1 | 9.5 |
| HyperLaplacian | 64 | 19 | 85.7 | 37.5 |
| PAM, 20 iterations per level | 64 | 19 | 28.5 | 13.8 |
| Wiener | 128 | 9 | 8.2 | 19.9 |
| HyperLaplacian | 128 | 9 | 188.5 | 77.8 |
| PAM, 20 iterations per level | 128 | 9 | 71.0 | 40.0 |
| Wiener | 128 | 19 | 11.4 | 26.9 |
| HyperLaplacian | 128 | 19 | 252.4 | 105.7 |
| PAM, 20 iterations per level | 128 | 19 | 127.6 | 43.5 |
| Wiener | 256 | 9 | 37.8 | 75.1 |
| HyperLaplacian | 256 | 9 | 812.0 | 294.1 |
| PAM, 20 iterations per level | 256 | 9 | 379.5 | 150.6 |
| Wiener | 256 | 19 | 47.7 | 82.7 |
| HyperLaplacian | 256 | 19 | 828.7 | 324.1 |
| PAM, 20 iterations per level | 256 | 19 | 350.3 | 153.8 |
