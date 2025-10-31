# Import Turing and Distributions.
using Turing, Distributions

# Import MCMCChains, Plots, and StatsPlots for visualizations and diagnostics.
using MCMCChains, Plots, StatsPlots

# Set a seed for reproducibility.
using Random
Random.seed!(42);

using CSV
using DataFrames
using PDMats
using LinearAlgebra
using HDF5
using MCMCChainsStorage
using Serialization
using BenchmarkTools
using Dates

function time_filter(year)::Bool
    lower = isless(1950, year)
    upper = isless(year, 1981)

    return lower && upper
end


function rahmstorf(; param = [3.4, -0.5, -100.0, 0.6, 5.0], temps = nothing, dt = 1)

    alpha           = param[1]
    t_eq            = param[2]
    s0              = param[3]
    rho1            = param[4]
    sigma           = param[5]

    s_levels = [s0]


    for t in 1:(length(temps)-1)
        push!(s_levels, s_levels[t] + alpha*(dt)*(temps[t] - t_eq))
    end

    tmp_copy = copy(s_levels)

    # add AR1 noise 
    if (length(sigma) > 1)
        d = Normal(0, sigma[1] / sqrt(1 - rho1^2))
        tmp_copy[1] = rand(d, 1)[1]
        for i in 2:(length(temps))
            d = Normal(0, sigma[i])
            tmp_copy[i] = (rho1*tmp_copy[i-1] + rand(d, 1)[1])
        end
    else 
        d = Normal(0, sigma / sqrt(1 - rho1^2))
        tmp_copy[1] = rand(d, 1)[1]
        for i in 2:(length(temps))
            d = Normal(0, sigma)
            tmp_copy[i] = (rho1*tmp_copy[i-1] + rand(d, 1)[1])
        end
    end
    
    

    
    return s_levels + tmp_copy

end;


# Given user settings, create a function to run BRICK and return model output used for calibration.
function run_rahmstorf(; param = nothing, frame = nothing, time_filter = time_filter)

    frame_copy = copy(frame)

    # Run model with sampled parameter values.
    modeled_levels = rahmstorf(; param = param, temps = frame.temps)

    frame_copy.levels = modeled_levels
    
    # Normalize to base year
    modeled_levels .-= mean(filter([:years] => time_filter, frame_copy).levels)

    # Return results.
    return modeled_levels
end


function ar1_with_cov(f_run_model, frame, alpha, t_eq, s0, rho1, sigma)
    levels = f_run_model(param = (alpha, t_eq, s0, rho1, sigma), frame = frame)

    obs_errs = frame.stds

    # Calculate length of residuals.
    n = length(obs_errs)

    # Define AR(1) stationary process variance.
    sigma_process = sigma^2/(1-rho1^2)

    # Initialize AR(1) covariance matrix (just for convenience).
    H = abs.(collect(1:n)' .- collect(1:n))

    # Calculate residual covariance matrix (sum of AR(1) process variance and observation error variances).
    # Note: This follows Supplementary Information Equation (10) in Ruckert et al. (2017).
    cov_matrix = sigma_process * rho1 .^ H + Diagonal(obs_errs.^2)

    return levels, cov_matrix

end


@model function rahmstorf_posterior(; data_frame, levels, f_run_model, standardize_start_year::Int=1951, standardize_end_year::Int=1980)
    # priors
    alpha ~ truncated(Normal(3, 1.5), 1, 6)
    t_eq ~ truncated(Normal(-1, 1.5), -3, 2)
    s0 ~ truncated(Normal(-150, 50), -200, 50)
    rho1 ~ truncated(Normal(.5, .5), -0.99, 0.99)
    sigma ~ truncated(Normal(20, 8), 1, 45)


    # run model    
    sea_levels, cov_matrix = ar1_with_cov(f_run_model, data_frame, alpha, t_eq, s0, rho1, sigma)

    ndiag = length(sea_levels)
    diag_matrix = Matrix(1I, ndiag, ndiag)
    cov_matrix = cov_matrix + diag_matrix



    levels ~ MvNormal(sea_levels, cov_matrix)

end


# load data
data_church = DataFrame(CSV.File("../../../../data/data_temperature_sealevel.csv"));


data_church.levels = (data_church.levels .-= mean(filter([:years] => time_filter, data_church).levels));
data_church.temps = (data_church.temps .-= mean(filter([:years] => time_filter, data_church).temps));

# function to perform sampling and save chains to a file 
sampler = NUTS(0.5);
nsamples = 10000
nchains = 4
 
model = rahmstorf_posterior(data_frame = data_church, levels = data_church.levels, f_run_model = run_rahmstorf);

before_time = time()

chains = sample(model, sampler, MCMCThreads(), nsamples, nchains; save_state=true);

after_time = time()
time_amt = after_time - before_time
open("church_duration.txt", "w") do file
    write(file, time_amt)
end

chains_plot = plot(chains, plot_title="Church Chains", linewidth=5, thickness_scaling = 1, tickfontsize=16)
savefig(chains_plot, "church_chain_plot");

# save the chain to file
h5open("church_chain.h5", "w") do file
    write(file, chains);
end


num_casts = 10
param_sets = zeros(Float64, num_casts, length(chains.name_map.parameters))
which_runs = sample(1:length(chains[:log_density]), num_casts, replace = false)
for i in 1:num_casts
    num = which_runs[i]
    for j in 1:length(chains.name_map.parameters)
        param_sets[i, j] = chains[string(chains.name_map.parameters[j])][num]
    end
end
# param_sets[:,3] .= -82;


hind_plot = plot(scatter(1:length(data_church.norm_levels), data_church.norm_levels, yerr = data_church.sigma_sealevel, msc = 1), plot_title="Church Hind Casts")
for i in 1:num_casts
    plot!(rahmstorf(param = param_sets[1,:], temps = data_church.norm_temps))
end 
savefig(hind_plot, "church_hind_plot");
