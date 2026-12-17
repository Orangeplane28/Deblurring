"""
    DeblurMethod

Supertype of all deblurring methods. A method holds only the parameters chosen by the
user. See [`NonBlindMethod`](@ref) and [`BlindMethod`](@ref).
"""
abstract type DeblurMethod end

"""
    NonBlindMethod <: DeblurMethod

Methods that recover an image when the blur kernel is known.

A new method needs its own `complete_deblur(method, y, k)`, which returns a
[`DeblurRecipe`](@ref), and `deblur!(x, recipe, y)`.
"""
abstract type NonBlindMethod <: DeblurMethod end

"""
    BlindMethod <: DeblurMethod

Methods that estimate both the image and the blur kernel.

A new method needs its own `complete_deblur(method, y)`, which returns a
[`DeblurRecipe`](@ref) with a `kernel` field, and `deblur!(x, recipe, y)`, which fills
that field.
"""
abstract type BlindMethod <: DeblurMethod end

"""
    DeblurRecipe

Supertype of the working data of a method for one image size: precomputed terms, buffers
and diagnostics. Created by [`complete_deblur`](@ref).
"""
abstract type DeblurRecipe end

"""
    complete_deblur(method::NonBlindMethod, y, k)
    complete_deblur(method::BlindMethod, y)

Check the inputs and return the [`DeblurRecipe`](@ref) that [`deblur!`](@ref) needs. A
recipe can be reused for other images of the same size.
"""
function complete_deblur end

"""
    deblur!(x, recipe, y)

Deblur `y` into `x` using a recipe from [`complete_deblur`](@ref), and return `x`.
"""
function deblur! end

"""
    deblur(method::NonBlindMethod, y, k) -> x
    deblur(method::BlindMethod, y) -> x, k

Recover the sharp image `x` from the blurred image `y = k * x + noise`.

# Conventions
- Images are H×W or C×H×W arrays with finite values from 0 to 1.
- `x` has the size of `y` and element type `float(eltype(y))`.
- `k` is a matrix with odd side lengths and no negative values, no larger than the image.
  It is applied as a convolution and scaled to sum to 1.
"""
function deblur(method::NonBlindMethod, y::AbstractArray{<:Real}, k::AbstractMatrix{<:Real})
    recipe = complete_deblur(method, y, k)
    return deblur!(_similar_image(y), recipe, y)
end

function deblur(method::BlindMethod, y::AbstractArray{<:Real})
    recipe = complete_deblur(method, y)
    x = deblur!(_similar_image(y), recipe, y)
    return x, recipe.kernel
end
