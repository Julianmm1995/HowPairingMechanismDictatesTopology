# Form factors and interaction vertices for rhombohedral N-layer graphene.
#
# Provides the single-particle Hamiltonian, wavefunctions, and the
# particle-hole bubble and pairing-interaction diagrams (bubble, cross,
# vertex) needed to compute the leading pairing instability.
#
# Two bare interaction models are available:
#   BareIntCont — constant (V=1), used to isolate form-factor effects
#   BareIntSC   — dual-gate screened Coulomb, V(q) = (2π/ε) tanh(dq/2) / q
#
# All diagram functions accept `bare_int` as a function argument so that
# the caller (Run_RhG.jl) can select the interaction model at runtime.

module RhG_Form_Factors
using LinearAlgebra
using .Iterators


export Ham, Wf_and_En, BareIntCont, BareIntSC, PHBubble, BubbleDia, CrossDia, Vertex1Dia, LinearInt


# Build the 2N×2N tight-binding Hamiltonian for N-layer rhombohedral graphene
# at wavevector (kx, ky).  Parameters:
#   u   — displacement field (layer-dependent on-site energy u*i per layer i)
#   vf  — Fermi velocity (sets the Dirac cone slope)
#   t1  — interlayer tunneling amplitude
function Ham(kx::Float64,ky::Float64, u::Float64, vf::Float64, t1::Float64, N::Int64)
    h = zeros(2,N,2,N)+im*zeros(2,N,2,N)
    for i = 1:N-1
       h[:,i,:,i] = [u*i -vf*(kx+im*ky); -vf*(kx-im*ky)  u*i]
       h[:,i,:,i+1] = [0 t1; 0 0 ]
       h[:,i,:,i+1] = [0 0; t1 0 ]
    end
    h[:,N,:,N] = [u*N -vf*(kx+im*ky); -vf*(kx-im*ky)  u*N]
    return Hermitian(reshape(h,(2*N,2*N)))

end

# Return the wavefunction and energy for band bi at wavevector (kx, ky).
# The overall phase is fixed by requiring the first non-zero component to be real.
function Wf_and_En(kx::Float64,ky::Float64,  u::Float64, vf::Float64, t1::Float64, N::Int64, bi::Int64)
    f = eigen(Ham(kx,ky, u, vf, t1, N))
    if f.vectors[1,bi] != 0
        vec = f.vectors[:,bi]*conj(f.vectors[1,bi])/abs(f.vectors[1,bi])
    else
        vec = f.vectors[:,bi]
    end
    return vec, f.values[bi]
end


# Evaluate the wavefunction at (kx, ky) from its radial interpolants wfInter.
# The angular momentum phases exp(i*l*θ) are reattached here, where l = floor(i/2)
# for component i (reflecting the sublattice/layer angular momentum structure).
function Wf(wfInter, kx::Float64, ky::Float64)
    k = sqrt(kx^2+ky^2)
    th = angle(kx+im*ky)
    ls = [floor(i/2) for i = 1:length(wfInter)]
    wf = [wfInter[i](k)*exp(im*th * (ls[i]) ) for i = 1:length(wfInter)]
end

# Evaluate the band energy at (kx, ky) from its radial interpolant EInter.
function En(EInter, kx::Float64, ky::Float64)
    k = sqrt(kx^2+ky^2)
    return EInter(k)
end

# Fermi function at zero temperature: 1 if E < ch, 0 otherwise.
function ff(E::Float64,ch::Float64)
    return  (1-sign(E-ch))/2
end

# Overlap (form factor) between two Bloch states: <wf1|wf2>
function FormFactor(wf1::Vector{ComplexF64}, wf2::Vector{ComplexF64})
    return (transpose(conj(wf1))* wf2 )
end

# Particle-hole (Lindhard) bubble factor for states at energies E1, E2
# with chemical potential ch.  The epp regulator avoids the 0/0 divergence
# when E1 = E2 straddles the Fermi level.
function PHBubble(E1::Float64, E2::Float64, ch::Float64; epp = .0000001)
   return ((ff(E1, ch ) - ff(E2, ch ))
                * ( E2 - E1 )
                / ( ( E2 - E1 )^2 + epp^2 ))
end

# Bare interaction: constant V=1 (isolates the purely form-factor contribution).
function BareIntCont(kx::Float64,ky::Float64, ep::Float64, d::Float64)
    return 1
end

# Bare interaction: dual-gate screened Coulomb
#   V(q) = (2π/ε) tanh(d*q/2) / q
# where ε is the dielectric constant and d is the distance to the gates.
function BareIntSC(kx::Float64,ky::Float64, ep::Float64, d::Float64)
    q = sqrt(kx^2 + ky^2)
    return 2*pi/(ep)*tanh(d*q/2)*q/(q^2+.0000000001)
end


# Particle-hole bubble diagram contribution to the pairing vertex.
# Integrates over the internal momentum k3 on the grid ks×ks.
# k1, k2 are the external momenta on the Fermi surface.
# bare_int selects the interaction model (BareIntCont or BareIntSC).
function BubbleDia(k1x::Float64, k1y::Float64, k2x::Float64, k2y::Float64, ks::Vector{Float64}, ep::Float64, d::Float64, wfInter, EInter, ch::Float64, bare_int)
    res = 0
    for k3 in collect(product(ks, ks))
        k3x = k3[1]
        k3y = k3[2]

    wf1 = Wf(wfInter, k1x, k1y)
    wf2 = Wf(wfInter, k2x,k2y)
    wfm1 = Wf(wfInter, -k1x, -k1y)
    wfm2 = Wf(wfInter, -k2x, -k2y)
    wf3 = Wf(wfInter, k3x, k3y)
    E3 = En(EInter, k3x, k3y)
    wf321 = Wf(wfInter, k3x-k2x+k1x, k3y-k2y+k1y)   # momentum k3 - k2 + k1
    E321 = En(EInter, k3x-k2x+k1x, k3y-k2y+k1y)
    res = res - (bare_int(k2x-k1x, k2y-k1y, ep, d)
        * FormFactor(wf2,wf1)
        * FormFactor(wf321,wf3)
        * bare_int(-k2x+k1x, -k2y+k1y, ep, d)
        * FormFactor(wfm2,wfm1)
        * FormFactor(wf3,wf321)
        * PHBubble(E321, E3, ch))
    end
    return res
end


# Cross (exchange) diagram contribution to the pairing vertex.
# Internal momentum k3 runs over ks×ks; transferred momenta connect
# the two interaction lines across the particle-hole loop.
function CrossDia(k1x::Float64, k1y::Float64, k2x::Float64, k2y::Float64, ks::Vector{Float64}, ep::Float64, d::Float64, wfInter, EInter, ch::Float64, bare_int)
    res = 0
    for k3 in collect(product(ks, ks))
        k3x = k3[1]
        k3y = k3[2]

    wf1 = Wf(wfInter, k1x, k1y)
    wf2 = Wf(wfInter, k2x, k2y)
    wfm1 = Wf(wfInter, -k1x, -k1y)
    wfm2 = Wf(wfInter,  -k2x,  -k2y)
    wf3 = Wf(wfInter, k3x, k3y)
    E3 = En( EInter, k3x, k3y)
    wf321 = Wf(wfInter, k3x-k2x-k1x, k3y-k2y-k1y)   # momentum k3 - k2 - k1
    E321 = En(EInter,  k3x-k2x-k1x, k3y-k2y-k1y)
    res = res+ (bare_int(k3x-k1x, k3y-k1y, ep, d)
        * FormFactor(wf3,wf1)
        * FormFactor(wfm2,wf321)
        * bare_int( k2x-k3x, k2y-k3y, ep, d)
        * FormFactor(wf2,wf3)
        * FormFactor(wf321,wfm1)
        * PHBubble(E3, E321, ch))
    end
    return res
end


# Vertex correction diagram contribution to the pairing vertex.
# The internal line carries momentum k3 + k2 - k1.
function Vertex1Dia(k1x::Float64, k1y::Float64, k2x::Float64, k2y::Float64, ks::Vector{Float64}, ep::Float64, d::Float64, wfInter, EInter, ch::Float64, bare_int)
    res = 0
    for k3 in collect(product(ks, ks))
        k3x = k3[1]
        k3y = k3[2]

    wf1 = Wf(wfInter, k1x, k1y)
    wf2 = Wf( wfInter,  k2x, k2y)
    wfm1 = Wf( wfInter,  -k1x,  -k1y)
    wfm2 = Wf( wfInter,  -k2x,  -k2y)
    wf3 = Wf(  wfInter,  k3x,  k3y)
    E3 = En( EInter, k3x, k3y)
    wf321 = Wf( wfInter,  k3x+k2x-k1x, k3y+k2y-k1y)   # momentum k3 + k2 - k1
    E321 = En(EInter,  k3x+k2x-k1x, k3y+k2y-k1y)
    res = res+ (bare_int( k3x-k1x, k3y-k1y, ep, d)
        * FormFactor(wf3,wf1)
        * FormFactor(wf2,wf321)
        * bare_int( -k2x+k1x,  -k2y+k1y, ep, d)
        * FormFactor(wf321,wf3)
        * FormFactor(wfm2,wfm1)
        * PHBubble( E3,  E321, ch))
    end
    return res
end


# Linear (tree-level) pairing interaction: a single bare interaction vertex
# dressed by the form factors of the two incoming and two outgoing states.
# This is the leading-order contribution before loop corrections.
function LinearInt(k1x::Float64, k1y::Float64, k2x::Float64, k2y::Float64, ep::Float64, d::Float64, wfInter, EInter, bare_int)
    wf1 = Wf(wfInter,  k1x, k1y)
    wf2 = Wf( wfInter,  k2x, k2y)
    wfm1 = Wf( wfInter, -k1x,  -k1y)
    wfm2 = Wf( wfInter,  -k2x,  -k2y)
   return (bare_int( k2x-k1x, k2y-k1y, ep, d)
        * FormFactor(wf2,wf1)
        * FormFactor(wfm2,wfm1))
end


end
