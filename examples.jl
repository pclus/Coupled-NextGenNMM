# ==============================================================================
# Script Name:  examples.jl
# Project:      "High-dimensional chaos in sparse random networks of exact firing rate models" (preprint)
# Author:       Pau Clusella
# Date:         May 2026
# Description:  Examples on how to use the functions defined in src/Analysis.jl and src/Simulation.jl.
# Dependencies: Requires Project.toml to be instantiated.
# ==============================================================================

# %% Setup the environment:
using Pkg
Pkg.activate(".")
Pkg.instantiate() # Call this only once per machine. 

# %% Load main files and the Plots package:
include("src/Analysis.jl");
include("src/Simulation.jl");
using Plots

# %% STABILITY ANALYSIS FOR A DIRECTED NETWORK
#-----------------------------------------------------------------
N = 128;    # Network size
avk = 10.0; # average degree
μ = 0.2;
J = -60;
η = 20;

# Network generation and analysis: 
graph = erdos_renyi(N, avk*1.0/N;is_directed=true);
λs,Λ,flag = stability(graph;μ=μ,J=J,η=η);

# In the plots we use grey for stable and red for unstable modes
colors = @. ifelse(real(λs)<=0, :grey, :red);

# Spectra of structural eigenvalues in the complex plane
plot(Λ,lt=:scatter,color=colors[1:2:end],legend=false)
xlabel!("Re[Λ]")
ylabel!("Im[Λ]")

# Spectra of characteristic exponents in the complex plane
plot(λs,lt=:scatter,color=colors)
xlabel!("Re[λ]")
ylabel!("Im[λ]")
#-----------------------------------------------------------------

# %% SIMULATION OF A DIRECTED NETWORK
#-----------------------------------------------------------------
N = 128;    # Network size
avk = 10.0; # average degree
μ = 0.2;
J = -60;
η = 20;

# Network generation and simulation (shouldn't take long!): 
graph = erdos_renyi(N, avk*1.0/N ; is_directed = true); # switch is_directed=false for the undirected case!
t,h,u0,ds = simulation(; J = J , η = η , μ = μ,    
     gr = graph, tmax = 1000.0 , trans = 100.0, ic = "homogeneous" , dt = 0.01);

# Time series for the firing rate of three nodes:
plot(t,h[:,5],label="r_3")
plot!(t,h[:,51],label="r_26")
plot!(t,h[:,199],label="r_100")
xlabel!("time [ms]")
ylabel!("firing rate [kHz]")
#-----------------------------------------------------------------

# %% COMPUTATION OF 2 LARGEST LYAPUNOV EXPONENTS
#-----------------------------------------------------------------
# We take as initial condition the final condition of the previous simulation.
u0 = h[end]; 
# Might take a couple of minutes:
λ = simulation(; J = J, η = η , μ = μ ,
     gr = graph, tmax = 1000.0, trans = 300.0,nLE = 2, Δt = 0.1, ic = u0);
#-----------------------------------------------------------------