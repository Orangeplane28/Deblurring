# Adding a method

A method consists of a type with the parameters, a recipe with the working data, and two functions. [`deblur`](@ref) then works without further changes.

| Part | Holds |
| :-- | :-- |
| Method, such as [`Wiener`](@ref) | Parameters chosen by the user. Independent of the image |
| Recipe, a [`DeblurRecipe`](@ref) | Precomputed terms, buffers and diagnostics for one image size |
| [`complete_deblur`](@ref) | Checks the inputs and builds the recipe |
| [`deblur!`](@ref) | Writes the restored image |

This follows the separation between techniques and recipes in [RandLinearAlgebra.jl](https://github.com/numlinalg/RandLinearAlgebra.jl).

## Example

A non-blind method that takes `steps` gradient steps on ``\frac12 \|k * x - y\|_2^2`` could look like this, in `src/methods/landweber.jl`:

```julia
struct Landweber <: NonBlindMethod
    steps::Int

    function Landweber(; steps::Integer)
        steps >= 1 || throw(ArgumentError("steps must be at least 1"))
        return new(steps)
    end
end

struct LandweberRecipe <: DeblurRecipe
    method::Landweber
    K::Matrix{ComplexF64}
end

function complete_deblur(
    method::Landweber, y::AbstractArray{<:Real}, k::AbstractMatrix{<:Real}
)
    _check_image(y)
    image_size = _image_size(y)
    kernel = _prepare_kernel(Float64, k, image_size)
    return LandweberRecipe(method, fft(_center_kernel(kernel, image_size)))
end

function deblur!(
    x::AbstractArray{<:Real}, recipe::LandweberRecipe, y::AbstractArray{<:Real}
)
    _check_image(y)
    _check_output(x, y, size(recipe.K))
    for (x_channel, y_channel) in zip(_channels(x), _channels(y))
        Y = fft(Float64.(y_channel))
        X = copy(Y)
        for _ in 1:recipe.method.steps
            X .-= conj.(recipe.K) .* (recipe.K .* X .- Y)
        end
        x_channel .= clamp.(real.(ifft(X)), 0.0, 1.0)
    end
    return x
end
```

A blind method is a subtype of [`BlindMethod`](@ref). Its `complete_deblur` takes only the method and the image, and its recipe has a field `kernel` that `deblur!` fills.

## Shared helpers

| Function | Purpose |
| :-- | :-- |
| `_check_image(y)` | Reject images that break the [conventions](conventions.md) |
| `_check_output(x, y, image_size)` | Check that output, image and recipe match |
| `_image_size(y)` | Height and width |
| `_channels(y)` | The channels as matrix views |
| `_prepare_kernel(T, k, image_size)` | Check the kernel and scale it to sum to 1 |
| `_center_kernel(kernel, image_size)` | Pad the kernel for a Fourier transform |

## Checklist

1. Add the file to `src/methods/`, and include and export the type in `src/Deblurring.jl`.
2. Write a docstring with the problem being solved, the border assumption, the parameters and an example.
3. Add `test/methods/<name>_tests.jl`. Compare with a known answer: gradients with finite differences, operators with their transposes, and the result with an image blurred by `test/synthetic.jl`.
4. Add a page in `docs/src/methods/`, list it in `docs/make.jl`, and cite the paper in `docs/src/refs.bib`.
5. Add the type to the API page.
