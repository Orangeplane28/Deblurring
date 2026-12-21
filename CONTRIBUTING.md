# Contributing

## Workflow

Work on a branch from `main` and open one small pull request for each change. Keep changes to the mathematics, refactoring, documentation and new methods in separate pull requests.

## Setup

From the repository root, with Julia 1.12:

```
julia --project -e "using Pkg; Pkg.instantiate()"
julia --project -e "using Pkg; Pkg.test()"
```

Build the documentation with:

```
julia --project=docs -e "using Pkg; Pkg.instantiate()"
julia --project=docs docs/make.jl
```

The pages are written to `docs/build/`.

## Code

- Follow [BlueStyle](https://github.com/JuliaDiff/BlueStyle). `.JuliaFormatter.toml` holds the formatter settings.
- Load packages only in `src/Deblurring.jl`, and import each name explicitly.
- Names that start with an underscore are internal.
- Set the alignment of every table column, `:--` for text and `--:` for numbers. Documenter aligns to the right by default.
- Library code does not print and does not change global settings.

## Tests

Files in `test/` mirror `src/`. Use seeded random numbers and no external images. Check results against a known answer, such as an exact recovery, a finite difference or a direct sum, and not only the size and range of the output.

## Experiments

Each experiment has its own folder in `experiments/` with an `experiment.md` (objective, design, measurements, how to reproduce it), its own `Project.toml` and a run script. Experiments use the public interface of the package. Every row of results must contain the parameters that produced it.

## New methods

The documentation page "Adding a method" describes the steps.
