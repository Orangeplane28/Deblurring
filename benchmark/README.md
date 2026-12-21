# Benchmarks

`benchmarks.jl` measures the time and memory of each method on synthetic colour images. PAM runs 20 iterations on each pyramid level, so its times are not those of a full run. From the repository root:

```
julia --project=benchmark -e "using Pkg; Pkg.instantiate()"
julia --project=benchmark benchmark/benchmarks.jl
```

Results on an Intel i9-12900H with Julia 1.12.4 and one FFT thread, as medians:

| Method | Image size | Kernel size | Time (ms) | Memory (MB) |
| --- | --- | --- | --- | --- |
| Wiener | 64 | 9 | 0.3 | 1.2 |
| HyperLaplacian | 64 | 9 | 42.7 | 12.8 |
| PAM, 20 iterations per level | 64 | 9 | 16.1 | 2.6 |
| Wiener | 64 | 19 | 0.3 | 1.2 |
| HyperLaplacian | 64 | 19 | 41.6 | 12.8 |
| PAM, 20 iterations per level | 64 | 19 | 20.9 | 1.8 |
| Wiener | 128 | 9 | 1.3 | 4.8 |
| HyperLaplacian | 128 | 9 | 164.8 | 50.9 |
| PAM, 20 iterations per level | 128 | 9 | 53.7 | 9.4 |
| Wiener | 128 | 19 | 1.3 | 4.8 |
| HyperLaplacian | 128 | 19 | 172.4 | 50.9 |
| PAM, 20 iterations per level | 128 | 19 | 90.6 | 6.4 |
| Wiener | 256 | 9 | 12.5 | 19.0 |
| HyperLaplacian | 256 | 9 | 841.3 | 203.5 |
| PAM, 20 iterations per level | 256 | 9 | 280.9 | 35.8 |
| Wiener | 256 | 19 | 12.0 | 19.0 |
| HyperLaplacian | 256 | 19 | 840.1 | 203.6 |
| PAM, 20 iterations per level | 256 | 19 | 250.4 | 23.8 |
