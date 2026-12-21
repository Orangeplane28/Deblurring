# Notes

Early scripts and unfinished research, kept as a record. They are not part of the package and are not tested.

| File | Content |
| :-- | :-- |
| `weiner.jl`, `wiener_rgb.jl` | First Wiener filters, grayscale and colour |
| `test_thikonov.jl` | Tikhonov regularisation in the frequency domain |
| `MAP.jl` | First alternating minimisation with total variation |
| `optimized_pam_only.jl` | Grayscale PAM with reused buffers. `PAM` in the package now covers this case |
| `image_upload.jl` | Trying out image loading and filters |
| `localpatchsolver.jl` | Non-blind solver for one image patch, with total variation or Huber regularisation and ADMM |

Some scripts contain paths from one computer and need changes before they run.

## State of the patch solver

`localpatchsolver.jl` treats everything outside the patch as zero. It improved an image that was blurred under that assumption, from 22.4 to 31.3 dB. It made a patch cut from a larger image worse, from 24.4 to 19.2 dB away from the border. It needs a model in which the image continues outside the patch, such as the one `PAM` uses, before it can become a package method.
