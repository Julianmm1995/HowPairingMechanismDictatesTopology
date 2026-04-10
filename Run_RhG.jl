# Compute the pairing interactions in rhombohedral N-layer graphene.
#
# Wavefunctions and energies are tabulated on a radial k-grid and interpolated,
# then the chemical potential is determined from the target filling.  Pairing
# matrix elements are evaluated for pairs of Fermi-surface points separated by
# angle θ, sweeping θ over Nts points.
#
# Usage:
#   julia Run_RhG.jl [options]
#
# Key options:
#   --fs          "circ" (circular FS, one Fermi momentum)  [default]
#                 "an"   (annular FS, two Fermi momenta kf1 < kf2)
#   --interaction "Cont" (constant bare interaction V=1)     [default]
#                 "SC"   (dual-gate screened Coulomb)
#   --diagrams    "linear" (tree-level form-factor only)     [default]
#                 "bubble" (linear + PH bubble; annular only)
#                 "full"   (linear + bubble + cross + vertex; circular only)
#
# Output files written to DataDir with prefix name:
#   _DOS.txt     density of states at the Fermi level
#   _linear.txt  tree-level pairing vertex vs θ
#   _bubble.txt  PH-bubble correction vs θ       (diagrams=bubble or full)
#   _cross.txt   cross diagram vs θ              (diagrams=full, circ only)
#   _vertex1.txt vertex correction vs θ          (diagrams=full, circ only)
#   _vertex2.txt same as vertex1 (second channel) (diagrams=full, circ only)

include("RhG_Form_Factors.jl")
using ArgParse
using LinearAlgebra
using DelimitedFiles
using Interpolations
using Roots

function main()
    s = ArgParseSettings()
    @add_arg_table s begin
        "--name"
            arg_type = String
            default="test"
        "--DataDir"
            arg_type = String
            default="test"
        "--d"  #distance to gate
            arg_type=Float64
            default = 1.
        "--vf"  #fermi velocity
            arg_type=Float64
            default = 1.
        "--t1"  #interlayer tunneling
            arg_type=Float64
            default = 1.
        "--u"  #displacement field
            arg_type=Float64
            default = 1.
        "--ep"  #dielectric constant (inverse interaction strength)
            arg_type=Float64
            default = 1.
        "--rho"  #filling
            arg_type=Float64
            default = .01
        "--N" #number of layers
            arg_type=Int64
            default = 4
        "--bi" #band index (usual N + 1)
            arg_type=Int64
            default = 5
        "--Nts" #number of theta points
            arg_type=Int64
            default = 10
        "--Nks" #number of sample points per direction
            arg_type=Int64
            default = 1000
        "--kmaxI"  #momentum cutoff
            arg_type=Float64
            default = 1.
        "--dk"  #finite difference step for DOS
            arg_type=Float64
            default = 0.001
        "--fs"  #Fermi surface type: "circ" (circular) or "an" (annular)
            arg_type=String
            default = "circ"
        "--interaction"  #bare interaction: "Cont" (constant=1) or "SC" (screened Coulomb)
            arg_type=String
            default = "Cont"
        "--diagrams"  #diagrams to compute: "linear", "bubble", or "full"
            arg_type=String
            default = "linear"
    end
    input = parse_args(ARGS,s)
    println(input)
    for (s,v) in input
         s=Symbol(s)
         @eval (($s) = ($v))
    end

    # Select bare interaction function based on --interaction flag
    if interaction == "SC"
        bare_int = RhG_Form_Factors.BareIntSC
    else
        bare_int = RhG_Form_Factors.BareIntCont
    end

    # Tabulate energies and wavefunctions on a radial grid kfs ∈ (0, kmaxI]
    Es = zeros(Nks)
    kfs = zeros(Nks)
    wfs = zeros(2*N,Nks)+im*zeros(2*N,Nks)
    for i = 1:Nks
        kfs[i] = kmaxI*i/Nks
        wfs[:,i],Es[i] = RhG_Form_Factors.Wf_and_En(kfs[i], 0., u, vf, t1, N, bi)
    end

    # Determine the chemical potential ch from the target filling rho.
    # States are sorted by energy; the cumulative k-weight gives the filling.
    is = sortperm(Es)
    rhos = [sum(kfs[is[1:n]])/(2*pi)*(kmaxI/Nks) for n = 1:Nks ]
    chs = Es[is]
    chInter = linear_interpolation(rhos, chs, extrapolation_bc=Line())
    ch = chInter(rho)

    # Build 1D radial interpolants for wavefunctions and energy
    wfInter = [linear_interpolation(kfs, wfs[i,:],extrapolation_bc=Line()) for i in 1:2*N]
    EInter = linear_interpolation(kfs, Es,extrapolation_bc=Line())

    # Energy measured from the chemical potential (root = Fermi momentum)
    function EInterWCh(k)
        return EInter(k) - ch
    end

    if fs == "circ"
        # Circular Fermi surface: band bottom sits below ch, giving a single kf.
        if EInter[0] < ch
            kf = find_zero(EInterWCh, kmaxI/2)

            # DOS at the Fermi level via finite difference: ρ = kf/(2π) / |dE/dk|
            dos = 1/(2*pi)*kf*dk/(abs(EInter(kf+dk)-EInter(kf-dk)))
            open(DataDir*"$(name)_DOS.txt","a") do io
                writedlm(io, dos)
            end

            # Internal momentum grid: symmetric around 0, extending to ~3×kf
            kmax = kf*3.1
            ks = [kmax*(2*(i-.5)/(Nks-1)-1) for i = 1:Nks]

            totL = zeros(Nts) + im*zeros(Nts)
            open(DataDir*"$(name)_linear.txt","w") do _ end   # truncate output file

            if diagrams == "full"
                totPH = zeros(Nts) + im*zeros(Nts)
                totCr = zeros(Nts) + im*zeros(Nts)
                totV1 = zeros(Nts) + im*zeros(Nts)
                open(DataDir*"$(name)_bubble.txt","w") do _ end
                open(DataDir*"$(name)_cross.txt","w") do _ end
                open(DataDir*"$(name)_vertex1.txt","w") do _ end
                open(DataDir*"$(name)_vertex2.txt","w") do _ end
            end

            # Sweep over scattering angle θ: k2 = kf*(cos θ, sin θ), k1 fixed at (kf, 0)
            for n = 1:Nts
                theta = 2*pi*(n - .5)/Nts
                totL[n] = RhG_Form_Factors.LinearInt(kf, 0., kf*cos(theta), kf*sin(theta), ep, d, wfInter, EInter, bare_int)
                if diagrams == "full"
                    # Loop diagrams; factor (dk)^2/(2π)^2 is the 2D momentum integration measure
                    totPH[n] = RhG_Form_Factors.BubbleDia(kf, 0., kf*cos(theta),kf*sin(theta), ks,
        ep, d, wfInter, EInter, ch, bare_int)*(kmax*(2*(1)/(Nks-1)))^2/(2*pi)^2
                    totCr[n] = RhG_Form_Factors.CrossDia(kf, 0., kf*cos(theta),kf*sin(theta), ks,
        ep, d, wfInter, EInter, ch, bare_int)*(kmax*(2*(1)/(Nks-1)))^2/(2*pi)^2
                    totV1[n] = RhG_Form_Factors.Vertex1Dia(kf, 0., kf*cos(theta),kf*sin(theta), ks,
        ep, d, wfInter, EInter, ch, bare_int)*(kmax*(2*(1)/(Nks-1)))^2/(2*pi)^2
                end
            end

            open(DataDir*"$(name)_linear.txt","a") do io
                writedlm(io, totL)
            end

            if diagrams == "full"
                open(DataDir*"$(name)_bubble.txt","a") do io
                    writedlm(io, totPH)
                end
                open(DataDir*"$(name)_cross.txt","a") do io
                    writedlm(io, totCr)
                end
                open(DataDir*"$(name)_vertex1.txt","a") do io
                    writedlm(io, totV1)
                end
                open(DataDir*"$(name)_vertex2.txt","a") do io
                    writedlm(io, totV1)
                end
            end
        end

    else  # fs == "an": annular Fermi surface
        # Annular FS: band top sits above ch, giving two Fermi momenta kf1 < kf2.
        if EInter[0]>ch
            # Find the two roots of E(k) = ch; the first guess is near k=1
            kf1 = find_zero(EInterWCh, 1)
            if EInterWCh(kf1-.001)<0
                kf2 = find_zero(EInterWCh, (0,kf1-.001), Bisection())
            else
                kf2 = find_zero(EInterWCh, (kf1+.001,1), Bisection())
            end
            kfs = sort([kf1; kf2])   # kfs[1] = inner, kfs[2] = outer Fermi momentum
            print(kfs)

            # DOS at each Fermi surface sheet
            dos = [1/(2*pi)*kfs[i]*dk/(abs(EInter(kfs[i]+dk)-EInter(kfs[i]-dk))) for i = 1:2]
            open(DataDir*"$(name)_DOS.txt","a") do io
                writedlm(io, dos)
            end

            # Internal momentum grid extending to ~3× the outer Fermi momentum
            kmax = maximum(kfs)*3.1
            ks = [kmax*(2*(i-.5)/(Nks-1)-1) for i = 1:Nks]

            # totL/totPH indexed as [a, b, n]: sheet a → sheet b at angle θ_n
            totL = zeros(2,2,Nts) + im*zeros(2,2,Nts)
            open(DataDir*"$(name)_linear.txt","w") do _ end   # truncate output file

            if diagrams == "bubble"
                totPH = zeros(2,2,Nts) + im*zeros(2,2,Nts)
                open(DataDir*"$(name)_bubble.txt","w") do _ end
            end

            for n = 1:Nts
                theta = 2*pi*(n - .5)/Nts
                # Loop over all pairs of Fermi surface sheets (a → b scattering)
                for a = 1:2, b = 1:2
                    totL[a,b,n] = RhG_Form_Factors.LinearInt(kfs[a], 0., kfs[b]*cos(theta), kfs[b]*sin(theta), ep, d, wfInter, EInter, bare_int)
                    if diagrams == "bubble"
                        totPH[a,b,n] = RhG_Form_Factors.BubbleDia(kfs[a], 0., kfs[b]*cos(theta),kfs[b]*sin(theta), ks,
            ep, d, wfInter, EInter, ch, bare_int)*(kmax*(2*(1)/(Nks-1)))^2/(2*pi)^2
                    end
                end
            end

            # Flatten the [2,2,Nts] arrays to a 1D vector before writing
            totLv = reshape(totL, (4*Nts))
            open(DataDir*"$(name)_linear.txt","a") do io
                writedlm(io, totLv)
            end

            if diagrams == "bubble"
                totPHv = reshape(totPH, (4*Nts))
                open(DataDir*"$(name)_bubble.txt","a") do io
                    writedlm(io, totPHv)
                end
            end
        end
    end

end


main()
