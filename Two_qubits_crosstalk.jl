using Test #src

using LinearAlgebra

using SpecialFunctions


global ⊗ = kron
const 𝕚 = 1im
const Ns = 2  # number of levels per qubit

using LinearAlgebra
using SparseArrays
using QuantumControl


function two_qubit_hamiltonian(;
    ϵ1, #1st-qubit x component time-dependent function
    ϵ2, #1st-qubit y component time-dependent function
    ϵ3, #1st-qubit z component time-dependent function
    ϵ4, #2nd-qubit x component time-dependent function
    ϵ5, #2nd-qubit y component time-dependent function
    ϵ6, #2nd-qubit z component time-dependent function
)
    𝟙 = ComplexF64[
        1  0
        0  1
    ]
    σz = ComplexF64[
        1  0
        0 -1
    ]
    σx = ComplexF64[
        0  1
        1  0
    ]
    σy = ComplexF64[
        0  -1im
        1im  0
    ]
    Ĥ1 = σx⊗𝟙 #1st-qubit x component
    Ĥ2 = σy⊗𝟙 #1st-qubit y component
    Ĥ3 =σz⊗𝟙 #1st-qubit z component
    Ĥ4 = 𝟙⊗σx #2nd-qubit x component
    Ĥ5 = 𝟙⊗σy #2nd-qubit y component
    Ĥ6 =𝟙⊗σz #2nd-qubit z component
    Ĥ0=π/2*σy⊗σy # Crosstalk term
    return hamiltonian(Ĥ0,(Ĥ1, ϵ1) ,(Ĥ2, ϵ2), (Ĥ3, ϵ3), (Ĥ4, ϵ4),(Ĥ5, ϵ5) ,(Ĥ6, ϵ6))
end;


using QuantumControl.Amplitudes: ShapedAmplitude
using QuantumControl.Amplitudes: LockedAmplitude
using QuantumControl.Shapes:box,blackman,flattop

#Here, we define the initial guess for the fields, which are all constant and equal to 0.01
function guess_amplitudes(; T=1, E₀=0.1, dt=0.001)

    tlist = collect(range(0, T, step=dt))
    shape(t) =box(t,0.0,T)
    shape0(t) =1.0 
    ϵ1 = ShapedAmplitude(t -> E₀, tlist; shape)
    ϵ2 = ShapedAmplitude(t -> E₀, tlist; shape)
    ϵ3 = ShapedAmplitude(t -> E₀, tlist; shape)
    ϵ4 = ShapedAmplitude(t -> E₀, tlist; shape)
    ϵ5 = ShapedAmplitude(t -> E₀, tlist; shape)
    ϵ6 = ShapedAmplitude(t -> E₀, tlist; shape)

    return tlist, ϵ1, ϵ2, ϵ3, ϵ4, ϵ5, ϵ6

end

tlist, Ω1, Ω2, Ω3 , Ω4, Ω5, Ω6 = guess_amplitudes();

using QuantumControl.Controls: discretize

# We now instantiate the Hamiltonian with these control fields:

H = two_qubit_hamiltonian(ϵ1=Ω1,ϵ2=Ω2,ϵ3=Ω3,ϵ4=Ω4,ϵ5=Ω5,ϵ6=Ω6)

# ## Logical basis for two-qubit gates

function ket(i::Int64; N=Ns)
    Ψ = zeros(ComplexF64, Ns)
    Ψ[i+1] = 1
    return Ψ
end

function ket(indices::Int64...; N=Ns)
    Ψ = ket(indices[1]; N=Ns)
    for i in indices[2:end]
        Ψ = Ψ ⊗ ket(i; N=Ns)
    end
    return Ψ
end

function ket(label::AbstractString; N=Ns)
    indices = [parse(Int64, digit) for digit in label]
    return ket(indices...; N=Ns)
end;

basisg = [ket("00"), ket("01"), ket("10"), ket("11")];

# Optimizing for a CNOT quantum gate
CNOT = ComplexF64[
    1  0  0  0
    0  1  0  0
    0  0  0  1
    0  0  1  0
]
U_ideal =CNOT

# For each basis state, we get a target state that results from applying the
# gate to the basis state (you can convince yourself that this equivalent
# multiplying the transpose of the above gate matrix to the vector of basis
# states):
basisg_tgt=copy(basisg)
basisg_tgt[1] = (U_ideal) * basisg[1]
basisg_tgt[2] = (U_ideal) * basisg[2]
basisg_tgt[3] = (U_ideal) * basisg[3]
basisg_tgt[4] =(U_ideal) * basisg[4]
# The optimization aims to bring the dynamic trajectory of each basis
# state to the corresponding target state:

#-
trajectories = [
    Trajectory(initial_state=Ψ, target_state=Ψtgt, generator=H) for
    (Ψ, Ψtgt) ∈ zip(basisg, basisg_tgt)
];

# We can analyze how all of the basis states evolve under the guess controls in
# one go:

using QuantumPropagators: Cheby 

guess_states = propagate_trajectories(trajectories, tlist; method=Cheby, use_threads=true);
# The gate implemented by the guess controls is

U_guess = [basisg[i] ⋅ guess_states[j] for i = 1:4, j = 1:4];


using QuantumControl.Functionals: J_T_sm

# The initial value of the functional is

J_T_sm(guess_states, trajectories)

# Now, we define the full optimization problems on top of the list of
# trajectories, and with the optimization functional:

problem = ControlProblem(
    trajectories,
    tlist;
    iter_stop=5000,
    J_T=J_T_sm,
    print_iters=true,
    prop_method=Cheby,
    use_threads=true,
    lbfgsb_pgtol=1e-15,
    lbfgsb_factr=1e1,
)

using Krotov
opt_result =optimize( problem; method=Krotov)
display(opt_result)
# We extract the optimized control field from the optimization result

# The `optimized_controls` field of the `opt_results` contains the optimized
# controls ``ϵ(t)``.

ϵ_opt1 = opt_result.optimized_controls[1];
ϵ_opt2 = opt_result.optimized_controls[2];
ϵ_opt3 = opt_result.optimized_controls[3];
ϵ_opt4 = opt_result.optimized_controls[4];
ϵ_opt5 = opt_result.optimized_controls[5];
ϵ_opt6 = opt_result.optimized_controls[6];


# These must still be multiplied by the static shape ``S(t)`` that we set up
# for the guess amplitudes

Ω_opt1 = ϵ_opt1 .* discretize(Ω1.shape, tlist)
Ω_opt2 = ϵ_opt2 .* discretize(Ω2.shape, tlist)
Ω_opt3 = ϵ_opt3 .* discretize(Ω3.shape, tlist)
Ω_opt4 = ϵ_opt4 .* discretize(Ω4.shape, tlist)
Ω_opt5 = ϵ_opt5 .* discretize(Ω5.shape, tlist)
Ω_opt6 = ϵ_opt6 .* discretize(Ω6.shape, tlist)

# We then propagate the optimized control field to analyze the resulting
# quantum gate:

using QuantumControl.Controls: get_controls, substitute

opt_states = propagate_trajectories(
    substitute(
        trajectories,
        IdDict(zip(get_controls(trajectories), opt_result.optimized_controls))
    ),
    tlist;
    method=Cheby,
    use_threads=true
);


# The resulting gate is

U_opt = [basisg[i] ⋅ opt_states[j] for i = 1:4, j = 1:4];

# and we can verify the resulting fidelity
println(" Gate fidelity")
println((abs(tr(U_opt' * U_ideal)) / 4)^2)

# saving and exporting the results

# Estimating energy cost calculation for each instant of time
ener=zeros(length(tlist))
dt=tlist[2]-tlist[1]
ener[1]=0.5*dt*(Ω_opt1[1].*Ω_opt1[1] .+Ω_opt2[1].*Ω_opt2[1] .+Ω_opt3[1].*Ω_opt3[1])
ener[1]+=0.5*dt*(Ω_opt4[1].*Ω_opt4[1] .+Ω_opt5[1].*Ω_opt5[1] .+Ω_opt6[1].*Ω_opt6[1])
for i=1:length(tlist)-1
ener[i+1]=0.5*dt*(Ω_opt1[i+1].*Ω_opt1[i+1] .+Ω_opt2[i+1].*Ω_opt2[i+1] .+Ω_opt3[i+1].*Ω_opt3[i+1])
ener[i+1]+=0.5*dt*(Ω_opt4[i+1].*Ω_opt4[i+1] .+Ω_opt5[i+1].*Ω_opt5[i+1] .+Ω_opt6[i+1].*Ω_opt6[i+1])
end
# The whole energy cost estimation
println(sum(ener))

#exporting the optimized fields
file_array=zeros(7,length(tlist))
file_array[1,:]=tlist
file_array[2,:]=Ω_opt1
file_array[3,:]=Ω_opt2
file_array[4,:]=Ω_opt3
file_array[5,:]=Ω_opt4
file_array[6,:]=Ω_opt5
file_array[7,:]=Ω_opt6
using DelimitedFiles

#the optimized fields are saved in the .txt file
open("CNOT_optimal_paper.txt", "w") do io
    writedlm(io, file_array')
end





