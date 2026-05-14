# ==============================================================================
# Script Name:  Simulation.jl
# Project:      "High-dimensional chaos in sparse random networks of exact firing rate models" (preprint)
# Author:       Pau Clusella
# Date:         May 2026
# Description:  Minimal code for reproducing the simulations in the paper.
# Dependencies: Requires Project.toml to be instantiated.
# ==============================================================================

using DifferentialEquations, Graphs, LinearAlgebra, DynamicalSystems
using SparseArrays,Statistics,Dates

"""
    CoupledNMMs!(du, u, par, t)

In-place dynamics for coupled exact Neural Mass Models from Montbrió et al., 2015.

# State Vector `u`
Interleaved layout: `[r₁, v₁, r₂, v₂, ..., rₙ, vₙ]` where `r` is mean firing rate 
and `v` is mean membrane potential.

# Parameters `par`
1. `J`: Coupling    2. `η`: Excitability   3. `μ`: Connectivity weight
4. `Δ`: Heterogeneity  5. `τ`: Time constant  6. `list`: Adjacency list
7. `ideg`: Inverse degree  8. `input`: Pre-allocated buffer  9. `N`: Node count

# Notes
Implements the Lorentzian reduction (Montbrió et al., 2015). Synaptic input 
is calculated as the sum of firing rates of neighbors in `list`.
"""
function CoupledNMMs!(du, u, par, t)
    J,η,μ,Δ,τ,list,ideg,input,N = par

    @inbounds r = @view u[1:2:end] 
    @inbounds v = @view u[2:2:end]
    @inbounds dr = @view du[1:2:end]
    @inbounds dv = @view du[2:2:end]

    for i in 1:N
         s = 0;
         for j in list[i]
             s = s + r[j];
         end
         input[i] = s ; 
     end

    @. dr = (Δ/(π*τ) + 2*r*v)/τ
    @. dv = (η + v^2 - (τ*π*r)^2 + J*τ*((1-μ)*ideg*input + μ*r) )/τ

end

"""
    Jacobian_NMMs!(M, u, par, t)

Calculates the analytical Jacobian matrix `M` in-place for the Coupled NMM system.

# Matrix Structure
The Jacobian is structured as a series of 2x2 blocks along the main diagonal:
    [ ∂ṙᵢ/∂rᵢ  ∂ṙᵢ/∂vᵢ ]  ->  [ a  b ]
    [ ∂v̇ᵢ/∂rᵢ  ∂v̇ᵢ/∂vᵢ ]  ->  [ c  d ]

# Arguments
- `M`: Square matrix to be updated in-place.
- `u`: Current state vector `[r₁, v₁, r₂, v₂, ...]`.
- `par`: Parameter tuple (see `CoupledNMMs!` for details).
- `t`: Time (unused).

# Notes
Uses `diagind` to efficiently map 2x2 block components to the underlying matrix 
without full-matrix iteration. The matrix M needs to be initialized (as done by `simulation`)
"""
function Jacobian_NMMs!(M,u,par,t)
    J,η,μ,Δ,τ,list,ideg,input,N = par

    @inbounds r = @view u[1:2:end] 
    @inbounds v = @view u[2:2:end]

    d0 = diagind(M);
    d1 = diagind(M,1); # upper-diagonal
    ds1 = diagind(M,-1); # lower diagonal
    @inbounds a = view(M,d0[1:2:end])
    @inbounds b = view(M,d1[1:2:end])
    @inbounds c = view(M,ds1[1:2:end])
    @inbounds d = view(M,d0[2:2:end])

    @. a = 2*v/τ
    @. b = 2*r/τ
    @. c =  -2*π^2*τ*r + J*μ
    @. d = 2*v/τ

end

"""
    simulation(; kwargs...)

Main entry point to simulate the network (if nLE=0) or compute its Lyapunov spectrum (if nLE>0).

# Keyword Arguments
- `J, η, μ`: Model parameters (Coupling, Excitability, Connectivity weight).
- `gr`: Graph object (from Graphs.jl) representing the network topology.
- `tmax`: Total simulation time.
- `trans`: Transient time to discard before recording data.
- `nLE`: Number of Lyapunov Exponents to compute. If `0` (default), returns a trajectory.
- `ic`: Initial condition mode (passed to `set_initial_condition`).
- `dt`: Sampling step for the output.
- `Δt`: Time step between orthonormalization steps in Lyapunov calculation.

# Returns
- If `nLE > 0`: A vector `λ` containing the Lyapunov spectrum.
- If `nLE == 0`: A tuple `(time_vector, trajectory_matrix, initial_u0, system_object)`.

# Notes
- Automatically detects if the graph `gr` is directed/undirected to handle adjacency lists.
- Uses `Tsit5()` with adaptive stepping as the default ODE solver.
- Computes a custom Jacobian `J0` for the `TangentDynamicalSystem` to account for network coupling.
"""
function simulation(;J=20.0,η=50.0,μ=0.9,gr=erdos_renyi(20, 0.2),tmax=200.0,trans=0.0,ic="random",dt=0.01,nLE=0,Δt=1.0)
    print(string(Threads.threadid())*": Running simulation at "*string(now())*": μ = "*string(μ)*", η = "*string(η)*", J = "*string(J)*"\n");
    N = length(gr.fadjlist);
    Δ = 1.0;
    τ = 10.0;
    if is_directed(gr)
        deg = indegree(gr);
        list = gr.badjlist;
    else
        deg = degree(gr);
        list = gr.fadjlist;    # for directed graphs, fadjlist is outgoing
    end
    ideg =  1.0./deg;
    par = J,η,μ,Δ,τ,list,ideg,zeros(N),N;    
    
    u0 = set_initial_condition(ic,J,η,N);

    ddt=(dt < 0.01 ? 0.01 : dt); # sample step (equivalent to "saveat")

    ds=ContinuousDynamicalSystem(CoupledNMMs!, u0, par; 
        diffeq=(alg=Tsit5(),dt=ddt,adaptive=true,dtmax=1e-2,reltol=1e-5,abstol=1e-6)) 
    
    if nLE>0
        J0=zeros(2*N,2*N);
        for i in 1:N 
            for j in list[i]
                @inbounds pre = J*ideg[i]*(1-μ)
                @inbounds J0[2*i  , 2*j-1] = pre;
            end
        end
        tands = TangentDynamicalSystem(ds; k=nLE,J = Jacobian_NMMs!,J0=J0)
        Tdisp = tmax 
        trans = trans 
        λ = lyapunovspectrum(tands, Int(1*Tdisp/Δt); Δt = Δt, Ttr=trans)
        return λ
    else
        h=trajectory(ds, tmax ;Δt=ddt,Ttr=trans) 
        A = h[1]
        return collect(h[2]),A,u0,ds
    end
end

"""
    set_initial_condition(ic, J, η, N)

Generates the initial state vector `u0` for the system.

# Arguments
- `ic`: Can be a string ("random", "homogeneous") or a pre-defined `Vector{Float64}`.
- `J, η`: Parameters used to calculate the fixed point if `ic="homogeneous"`.
- `N`: Number of nodes.

# Behavior
- `"random"`: `r` follows Uniform(0,1), `v` follows Standard Normal.
- `"homogeneous"`: Perturbs the analytical fixed point of the single-node system with Gaussian noise (1e-3).
- If `ic` is a vector of length `2*N`, it is returned directly as the initial condition.

# Returns
- `u0`: A 2N-length vector interleaved as `[r₁, v₁, r₂, v₂, ...]`.
"""
function set_initial_condition(ic,J,η,N)
    if typeof(ic)==String || length(ic)!=2*N
        if ic=="random"
            r0 = rand(N);
            v0 = randn(N);
        elseif ic=="homogeneous"
            R0,V0 = equilibrium(;J=J,η=η,τ=10.0,Δ=1.0);
            r0 = ones(N)*R0 + 1e-3*randn(N)
            v0 = ones(N)*V0 + 1e-3*randn(N)
            if any(r0.<0)
                print("WARNING: some initial rates are negative!\n")
            end
        else
            r0 = rand(N);
            v0 = randn(N);
        end
        u0 = [ (i%2==1 ? r0[Int(ceil(i/2))] : v0[Int(i/2)] ) for i in 1:2*N];
    else
        u0 = ic 
    end
    return u0
end

"""
    observables(h::StateSpaceSet)

Compute statistical summaries from the simulated trajectory `h`.

# Returns
- `H`: Global mean activity (average over all nodes and all time).
- `σ_space_r`, `σ_space_v`: Mean spatial fluctuation (standard deviation across nodes, averaged over time).
- `σ_time_r`, `σ_time_v`: Mean temporal fluctuation (standard deviation over time, averaged over nodes).

# Notes
The function assumes `h` contains interleaved `[r, v]` variables. Calculations 
are split to distinguish between firing rate (`r`) and membrane potential (`v`).
"""
function observables(h::StateSpaceSet{})

    T = length(h[:,1]);
    N = length(h[1,:]);

    # mean activity:
    H = mean(mean(h));
    # temporal fluctuations:
    σ_time_r = mean([ std(h[:,i]) for i in 1:2:N]);
    σ_time_v = mean([ std(h[:,i]) for i in 2:2:N]);
    # spatial fluctuations:
    σ_space_r = mean([ std(h[i,1:2:N]) for i in 1:T]);
    σ_space_v = mean([ std(h[i,2:2:N]) for i in 1:T]);
    return H,σ_space_r,σ_space_v,σ_time_r,σ_time_v
end

"""
    dimKY(λ; tol=1e-4)

Calculate the Kaplan-Yorke (Lyapunov) dimension from a Lyapunov spectrum `λ`.

# Arguments
- `λ`: Vector of Lyapunov exponents sorted in descending order.
- `tol`: Numerical tolerance to treat near-zero exponents as exactly zero.

# Returns
- `dim`: The estimated fractal dimension of the attractor.
"""
function dimKY(λ;tol=5e-4)
    n = length(λ)
    μ = [(abs(l) < tol ? 0.0 : l) for l in λ ]
    Sλ = [ sum(μ[1:i]) for i in 1:n]
    j = sum(Sλ .>= 0.0)
    if j>0 && j<n
        dim = j + Sλ[j]/abs(μ[j+1])
    elseif j>=n 
        dim = n 
    else
        dim = 0
    end
    return dim
end
