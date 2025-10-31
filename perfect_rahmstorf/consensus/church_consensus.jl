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
# using BenchmarkTools
using Dates


# Generate chains with modified priors 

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
    # alpha ~ truncated(Normal(3, 1.5), 1, 6)
    # t_eq ~ truncated(Normal(-1, 1.5), -3, 2)
    # s0 ~ truncated(Normal(-150, 50), -200, 50)
    # rho1 ~ truncated(Normal(.5, .5), -1, 1)
    # sigma ~ truncated(Normal(20, 8), 0, 45)
    S = 2
    alpha ~ Beta(1/S)*(6 - 1) + 1
    t_eq ~ Beta(1/S)*(2 - -3) - 3
    s0 ~ Beta(1/S)*(50 - -200) - 200
    rho1 ~ Beta(1/S)
    sigma ~ Beta(1/S)*(35)


    # run model    
    sea_levels, cov_matrix = ar1_with_cov(f_run_model, data_frame, alpha, t_eq, s0, rho1, sigma)

    ndiag = length(sea_levels)

    diag_matrix = Matrix(1I, ndiag, ndiag)

    cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix)) + diag_matrix

    levels ~ MvNormal(sea_levels, cov_matrix)

end

nsamples = 10000
nchains = 4

data_church = DataFrame(CSV.File("../../../../data/data_temperature_sealevel.csv"));

data_church.levels = (data_church.levels .-= mean(filter([:years] => time_filter, data_church).levels));
data_church.temps = (data_church.temps .-= mean(filter([:years] => time_filter, data_church).temps));

sampler_church = NUTS(0.5);

model_church = rahmstorf_posterior(data_frame = data_church, 
                            levels = data_church.levels,
                            f_run_model = run_rahmstorf);


chains_church = sample(model_church, sampler_church, MCMCThreads(), nsamples, nchains; save_state=true);      

# Construct a chain and write it out...
h5open("church_consensus.h5", "w") do file
    write(file, chains_church)
end

chains_plot = plot(chains_church)

savefig(chains_plot, "church_consensus")