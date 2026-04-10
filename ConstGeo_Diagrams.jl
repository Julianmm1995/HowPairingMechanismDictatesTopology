# Kohn-Luttinger diagrams for the constant-geometry band.
#
# Computes the pairing vertex as a function of the scattering angle t ∈ [0, 2π)
# for four diagrams:
#   - Bare interaction (resLinear)
#   - Particle-hole bubble / PhB (resPHB)
#   - Crossing diagram (makeCrossTh)
#   - Vertex correction diagram (makeVertexTh)
#
# Parameters:
#   σ  — Range of the bare interaction
#   b  — Berry curvature parameter
#   l  — angular momentum channel
#   t  — scattering angle
#
# The Gaussian wavefunction parameters enter through G = 4*(σ²+b), which
# sets the effective coupling strength in each diagram.

using SpecialFunctions
using QuadGK


# ---------------------------------------------------------------------------
# Vertex correction diagram
# ---------------------------------------------------------------------------
# integrandVertexRE/IM are the real and imaginary parts of the integrand for
# the vertex correction diagram, to be integrated over the auxiliary angle x.
# The erf factors arise from Gaussian integration over internal loop momenta.

function integrandVertexRE(x, σ, b, t)
    G = 4*(σ^2 + b)
    ξ = b / (σ^2 + b)   # ratio that appears throughout: b/g after substitution

    erf_arg_plus  =  sqrt(2-2*cos(t))*cos(x)/2 - sign(sin(t/2))*2*cos(t/2)*sin(x)/2 + 2*im*ξ*sqrt(2-2*cos(t))*sin(x)/2 + sqrt(4-(2-2*cos(t))*(1-cos(x)^2))/2
    erf_arg_minus = -sqrt(2-2*cos(t))*cos(x)/2 - sign(sin(t/2))*2*cos(t/2)*sin(x)/2 + 2*im*ξ*sqrt(2-2*cos(t))*sin(x)/2 + sqrt(4-(2-2*cos(t))*(1-cos(x)^2))/2

    gaussian = exp(-G*(2-2*cos(t))) * exp(-G/4*(2+2*cos(t))) *
               exp((σ^2+b)*((sqrt(2+2*cos(t))*sin(x))^2 - (-2*ξ*sqrt(2-2*cos(t))*sin(x))^2 - 16*im*ξ*cos(t/2)*sin(t/2)*sin(x)^2))

    return real(sqrt(π/G) * (erf(sqrt(G)*erf_arg_plus) - erf(sqrt(G)*erf_arg_minus)) * gaussian
                / (2*sqrt(2-2*cos(t))*cos(x)) / (2*π^2))
end

function integrandVertexIM(x, σ, b, t)
    G = 4*(σ^2 + b)
    ξ = b / (σ^2 + b)

    erf_arg_plus  =  sqrt(2-2*cos(t))*cos(x)/2 - sign(sin(t/2))*2*cos(t/2)*sin(x)/2 + 2*im*ξ*sqrt(2-2*cos(t))*sin(x)/2 + sqrt(4-(2-2*cos(t))*(1-cos(x)^2))/2
    erf_arg_minus = -sqrt(2-2*cos(t))*cos(x)/2 - sign(sin(t/2))*2*cos(t/2)*sin(x)/2 + 2*im*ξ*sqrt(2-2*cos(t))*sin(x)/2 + sqrt(4-(2-2*cos(t))*(1-cos(x)^2))/2

    gaussian = exp(-G*(2-2*cos(t))) * exp(-G/4*(2+2*cos(t))) *
               exp((σ^2+b)*((sqrt(2+2*cos(t))*sin(x))^2 - (-2*ξ*sqrt(2-2*cos(t))*sin(x))^2 - 16*im*ξ*cos(t/2)*sin(t/2)*sin(x)^2))

    return imag(sqrt(π/G) * (erf(sqrt(G)*erf_arg_plus) - erf(sqrt(G)*erf_arg_minus)) * gaussian
                / (2*sqrt(2-2*cos(t))*cos(x)) / (2*π^2))
end

# Integrate over the auxiliary angle x ∈ [-π/2, π/2] to obtain the vertex
# correction diagram as a complex array over scattering angles ts.
function makeVertexTh(σ, b, ts)
    return [quadgk(x -> integrandVertexRE(x, σ, b, t), -π/2, π/2)[1]
            + im*quadgk(x -> integrandVertexIM(x, σ, b, t), -π/2, π/2)[1] for t in ts]
end


# ---------------------------------------------------------------------------
# Crossing diagram
# ---------------------------------------------------------------------------
# integrandCrossRE/IM are the real and imaginary parts of the crossing diagram
# integrand. The cos/sin factors encode the phase from exchanging the two
# internal fermion lines: e^{-2ib sin(t)} with b → 4b.

function integrandCrossRE(x, σ, b, t)
    G = 4*(σ^2 + b)
    erf_factor = sqrt(π/(2*G)) * (erf(sqrt(2*G)*(sqrt(2+2*cos(t))*cos(x)/2 + sqrt(4-(2+2*cos(t))*(1-cos(x)^2))/2))
                                - erf(sqrt(2*G)*(-sqrt(2+2*cos(t))*cos(x)/2 + sqrt(4-(2+2*cos(t))*(1-cos(x)^2))/2)))
    return erf_factor * exp(-G/2*(2-2*cos(t))) / (2*sqrt(2+2*cos(t))*cos(x)) / (2*π^2) * cos(-8*b*sin(t))
end

function integrandCrossIM(x, σ, b, t)
    G = 4*(σ^2 + b)
    erf_factor = sqrt(π/(2*G)) * (erf(sqrt(2*G)*(sqrt(2+2*cos(t))*cos(x)/2 + sqrt(4-(2+2*cos(t))*(1-cos(x)^2))/2))
                                - erf(sqrt(2*G)*(-sqrt(2+2*cos(t))*cos(x)/2 + sqrt(4-(2+2*cos(t))*(1-cos(x)^2))/2)))
    return erf_factor * exp(-G/2*(2-2*cos(t))) / (2*sqrt(2+2*cos(t))*cos(x)) / (2*π^2) * sin(-8*b*sin(t))
end

# Integrate over x ∈ [-π/2, π/2] to obtain the crossing diagram as a complex
# array over scattering angles ts.
function makeCrossTh(σ, b, ts)
    return [quadgk(x -> integrandCrossRE(x, σ, b, t), -π/2, π/2)[1]
            + im*quadgk(x -> integrandCrossIM(x, σ, b, t), -π/2, π/2)[1] for t in ts]
end


# ---------------------------------------------------------------------------
# Bare interaction (tree-level / linear diagram)
# ---------------------------------------------------------------------------
# Closed-form result for the bare pairing vertex in angular momentum channel l.
# Uses the identity for the Gaussian overlap integral, yielding a modified
# Bessel function I_l with an argument set by the effective coupling G = 4(σ²+b)
# and the Berry parameter B = 4b.

function resLinear(σ, b, l)
    G = 4*(σ^2 + b)
    B = 4*b
    # (G+B)/(G-B) simplifies to (σ²+2b)/σ² after cancelling the factor of 4
    return exp(-2*G) * besseli(l, sqrt((2*G)^2 - (2*B)^2)) * ((σ^2 + 2*b) / σ^2)^(l/2)
end


# ---------------------------------------------------------------------------
# Particle-hole bubble (PhB) diagram
# ---------------------------------------------------------------------------
# Closed-form result for the PhB diagram in angular momentum channel l.
# Involves a higher-order Bessel argument reflecting the two internal
# propagators in the bubble.

function resPHB(σ, b, l)
    G = 4*(σ^2 + b)
    B = 4*b
    # (2G+B)/(2G-B) simplifies to (2(σ²+b)+b)/(2(σ²+b)-b) after cancelling 4
    return exp(-4*G) * besseli(l, sqrt((4*G)^2 - (2*B)^2)) / (2*π) * ((2*(σ^2+b) + b) / (2*(σ^2+b) - b))^(l/2)
end
