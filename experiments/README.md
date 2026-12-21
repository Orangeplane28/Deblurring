# Experiments

| Folder | Question | Status |
| :-- | :-- | :-- |
| `nonblind/` | How much do `Wiener` and `HyperLaplacian` gain from linear light and from extended borders? | Done, results in `nonblind/experiment.md` |
| `pam_tuning/` | Which parameters work for PAM on real images? | Done, results in `pam_tuning/experiment.md` |
| `levin/` | How does PAM compare with published methods on the images of Levin et al.? | Done, results in `levin/experiment.md` |
| `large_images/` | Does the kernel from patches work for large scenes, and how fast is it? | First test on synthetic scenes, results in `large_images/experiment.md` |
| `satellite/` | Do the methods for large images work on a real Sentinel-2 scene? | Done, results in `satellite/experiment.md` |
| `figures/` | Draws the figures of the documentation from the results of the other experiments | |
| `legacy/` | Earlier tuning and benchmark scripts | Kept as a record, they no longer run |

Each experiment has its own environment and an `experiment.md` with its design and the commands to reproduce it. Older results are described in `results/README.md`.
