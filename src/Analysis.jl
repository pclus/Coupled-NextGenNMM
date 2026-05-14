
# ==============================================================================
# Script Name:  Analysis.jl
# Project:      "High-dimensional chaos in sparse random networks of exact firing rate models" (preprint)
# Author:       Pau Clusella
# Date:         May 2026
# Description:  Minimal code for reproducing the analysis in the paper.
# Dependencies: Requires Project.toml to be instantiated.
# ==============================================================================
using Graphs, Roots, LinearAlgebra

"""
    equilibrium(; J=100.0, η=50.0, τ=10.0, Δ=1.0)

Find the analytical steady-state (fixed point) for a single NMM population.

# Theory
Solves the self-consistency condition `f(r₀) = F(I) - τr₀ = 0`, where `F(I)` 
is the transfer function for a Lorentzian-distributed QIF population.

# Returns
- `r0`: Steady-state mean firing rate.
- `v0`: Steady-state mean membrane potential.

# Notes
Requires the `Roots.jl` package for the `find_zero` function. The search 
interval for the firing rate is restricted to `(1e-10, 50)`.
"""
function equilibrium(;J=100.0,η=50.0,τ=10.0,Δ=1.0)
    F(I) = sqrt( I + sqrt(I^2+Δ^2))/(π*sqrt(2))
    f(r0)=F(η+J*τ*r0)-τ*r0
    r0 = find_zero(f, (1e-10,  50))
    v0 = -Δ/(2*τ*π*r0)
    return r0,v0
end


"""
    diagonalizeμ(graph; μ=0.0)

Compute the eigenvalues of the connectivity matrix `W`.

The connectivity matrix is defined as a convex combination of the identity 
matrix (local coupling) and the row-normalized adjacency matrix (network coupling):
    W = μI + (1-μ) D⁻¹A

# Arguments
- `graph`: A Graphs.jl object (directed or undirected).
- `μ`: Weight of the local/self-coupling (0.0 to 1.0).

# Returns
- `Λ`: Vector of eigenvalues of `W`.
- `W`: The constructed connectivity matrix.

# Notes
Used to determine the structural stability of the NMM network. For directed 
graphs, normalization uses the out-degree.
"""
function diagonalizeμ(graph;μ=0)
    A = adjacency_matrix(graph);
    if is_directed(graph)
        ideg = 1.0./outdegree(graph);
    else
        ideg = 1.0./degree(graph);
    end
    W = μ*I + (1-μ)*diagm(ideg)*A;
    Λ = eigvals(W);
    return Λ,W
end

"""
    λmsf(Λr, Λi; J=100.0, η=50.0, τ=10.0, Δ=1.0)

Compute the dispersion relation for the NMM network (Eq. (6) of the paper).

Given an eigenvalue `Λ = Λr + iΛi` of the connectivity matrix, this function 
returns the two corresponding characteristic exponents `λ₁` and `λ₂`.

# Arguments
- `Λr`, `Λi`: Real and imaginary parts of the connectivity matrix eigenvalues.
- `J, η, τ, Δ`: Model parameters (see `equilibrium`).

# Returns
- `λ1, λ2`: Complex eigenvalues representing the stability of the mode. 
  The synchronized state is stable if `Re(λ) < 0` for all relevant `Λ`.
"""
function λ_dispersion_relation(Λr,Λi;J=100.0,η=50.0,τ=10.0,Δ=1.0)
    r0,v0 = equilibrium(;J,η,τ,Δ)
    Λ = Λr + im*Λi;

    λ1 = 2*v0 + sqrt( 2*τ*r0*J*Λ - (2*π*τ*r0)^2 );
    λ2 = 2*v0 - sqrt( 2*τ*r0*J*Λ - (2*π*τ*r0)^2 );

    return λ1,λ2
end

"""
    stability(graph; μ=0.0, J=100.0, η=50.0, τ=10.0, Δ=1.0)

Determine the linear stability of the homogeneous state for a given graph.

# Arguments
- `graph`: The network topology.
- `μ`: Weight of local vs. network coupling.
- `J, η, τ, Δ`: NMM model parameters.

# Returns
- `λ`: All 2N complex eigenvalues of the linearized system.
- `Λ`: Eigenvalues of the connectivity matrix `W`.
- `stab`: A binary vector where `1` indicates a stable mode (Re(λ) ≤ 0) and `0` unstable.

# Notes
Iterates through the structural eigenvalues `Λ` and applies the dispersion relation
 to each to check for bifurcations.
"""
function stability(graph;μ=0,J=100.0,η=50.0,τ=10.0,Δ=1.0)
    Λ, = diagonalizeμ(graph;μ)
    λ=zeros(2*length(Λ))*im
    stab = zeros(length(Λ))
    for (i,l) in enumerate(Λ)
        λ1,λ2 = λ_dispersion_relation(real(l),imag(l);J=J,η=η,τ=τ,Δ=Δ)
        λ[2*i-1] = λ1;
        λ[2*i]   = λ2;
        stab[i] = (real(λ1)>0 ? 0 : 1);
    end
    return λ,Λ,stab;
end
