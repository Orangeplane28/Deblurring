
"""
    Wiener(nsr)

Non-blind Wiener deconvolution in the FFT domain
Applies inverse filter:
    X̂(u,v) = K*(u,v) / (|K(u,v)|² + nsr) · Y(u,v)

# Field
- `nsr::Float32`: noise-to-signal ratio. Higher values apply stronger regularization.

# Example
    deblur(Wiener(0.01f0), blurred_rgb, kernel)
"""

###################################
# Deblurring Interface
###################################

struct Wiener <: DeblurMethod
    nsr::Float32
end

function deblur(
    method::Wiener,
    My_rgb::AbstractArray{<:Real,3},
    k
)
    return _wiener_rgb(Float32.(My_rgb), k, method.nsr)
end

###################################
# Wiener RGB Deblurring
###################################

function _wiener_rgb(My_rgb::Array{Float32,3}, k, nsr::Float32)
    nsr > 0 || throw(ArgumentError("nsr must be positive"))
    _, r, c = size(My_rgb)
    nsr = Float32(nsr)

    k_m = Float32.(collect(k))
    kr, kc = size(k_m)

    @assert isodd(kr) && isodd(kc) "kernel dimensions must be odd"
    kr ≤ r && kc ≤ c || throw(ArgumentError("kernel ($kr×$kc) larger than image ($r×$c)"))

    #padded/center kernel:
    k_pad = zeros(Float32, r, c)
    k_pad[1:kr, 1:kc] .= k_m
    k_pad = circshift(k_pad, (-(kr ÷ 2), -(kc ÷ 2)))

    #Precompute K for Wiener inversion
    Kfft  = fft(k_pad)
    Kstar = conj.(Kfft)
    Kabs  = abs2.(Kfft)

    dbImg = zeros(Float32, 3, r, c)
    for ch in 1:3
        dbImg[ch, :, :] = _wiener_channel(My_rgb[ch, :, :], Kstar, Kabs, nsr)
    end
    return dbImg
end


###################################
# Single-channel FFT
###################################

function _wiener_channel(
    blurImg_ch::Matrix{Float32},
    Kstar,
    Kabs,
    nsr::Float32
    )

    Y = fft(blurImg_ch)
    #Wiener Inverse Filter:
    X = (Kstar ./ (Kabs .+ nsr)) .* Y
    return clamp.(real.(ifft(X)), 0f0, 1f0)
end
