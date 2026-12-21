# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-21

First release.

### Added

- `deblur`, `deblur!` and `complete_deblur`, a shared interface for all methods.
- `Wiener`: regularised inverse filter for a known kernel.
- `HyperLaplacian`: deconvolution with a sparse gradient prior for a known kernel.
- `PAM`: blind estimation of the kernel with vectorial total variation.
- `to_linear` and `from_linear` for gamma encoded images.
- Documentation, tests, a benchmark, and two experiments on photographs.

[0.1.0]: https://github.com/Orangeplane28/Deblurring/releases/tag/v0.1.0
