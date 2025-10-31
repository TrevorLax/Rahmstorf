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
using Serialization
using HDF5
using MCMCChainsStorage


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


@model function rahmstorf_posterior(; church_frame, hay_frame, levels, f_run_model, standardize_start_year::Int=1951, standardize_end_year::Int=1980)
    # priors
    alpha ~ truncated(Normal(3, 1.5), 1, 6)
    t_eq ~ truncated(Normal(-1, 1.5), -3, 2)
    s0 ~ truncated(Normal(-150, 50), -200, 50)
    rho1 ~ truncated(Normal(.5, .5), -1, 1)
    sigma ~ truncated(Normal(20, 8), 0, 45)
    rho0 ~ truncated(Normal(.5, .5), -1, 1)

    # params = Dict("alpha" => alpha, 
    #               "t_eq" => t_eq,
    #               "s0" => s0,
    #               "rho1" => rho1,
    #               "sigma" => sigma)

    # run model    
    sea_levels_church, cov_matrix_church = ar1_with_cov(f_run_model, church_frame, alpha, t_eq, s0, rho1, sigma)
    
    sea_levels_hay, cov_matrix_hay = ar1_with_cov(f_run_model, hay_frame, alpha, t_eq, s0, rho1, sigma)

    # The overall covariance matrix is a rectangular matrix consisting of 4 squares
    # church and Hay on diagonal blocks 
    # concate the results from the Rahmstorf model 
    sea_levels = cat(sea_levels_church, sea_levels_hay, dims = (1, 1)) 

    cov_matrix = Array{typeof(sea_levels[1])}(undef, length(sea_levels), length(sea_levels))

    length_data = length(sea_levels_church)


    cov_matrix[1:length_data,1:length_data] = cov_matrix_church
    cov_matrix[length_data+1:end,length_data+1:end] = cov_matrix_hay

    off_diag_corr = Matrix{typeof(sea_levels[1])}(I, length_data, length_data)
    church_stds = church_frame[!, "stds"]
    hay_stds = hay_frame[!, "stds"]

    for t in 1:length_data
        off_diag_corr[t,t] = rho0*church_stds[t]*hay_stds[t]
    end

    # bottom chunk
    cov_matrix[length_data+1:end,1:length_data] = off_diag_corr
    # top chunk
    cov_matrix[1:length_data,length_data+1:end] = off_diag_corr


    ndiag = length(sea_levels)
    diag_matrix = Matrix(1I, ndiag, ndiag)
    cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix)) + diag_matrix
    

    levels ~ MvNormal(sea_levels, cov_matrix)

end


data_church = DataFrame(CSV.File("../../../../data/church_sealevel_data_cleaned.csv"));


data_church.levels = (data_church.levels .-= mean(filter([:years] => time_filter, data_church).levels));
data_church.temps = (data_church.temps .-= mean(filter([:years] => time_filter, data_church).temps));

data_hay = DataFrame(CSV.File("../../../../data/hay_sealevel_data_cleaned.csv"));

data_hay.levels = (data_hay.levels .-= mean(filter([:years] => time_filter, data_hay).levels));
data_hay.temps = (data_hay.temps .-= mean(filter([:years] => time_filter, data_hay).temps));


# Random.seed!(42);
sampler = NUTS(0.5);
nsamples = 10000
nchains = 4

both_levels = cat(data_church.levels, data_hay.levels, dims = (1, 1)) 
model = rahmstorf_posterior(church_frame = data_church, 
                            hay_frame = data_hay, 
                            levels = both_levels,
                            f_run_model = run_rahmstorf);


before_time = time()

chains = sample(model, sampler, MCMCThreads(), nsamples, nchains; save_state=true);

after_time = time()
time_amt = after_time - before_time 
open("both_blocked_duration.txt", "w") do file
    write(file, time_amt)
end

chains_plot = plot(chains)

savefig(chains_plot, "both_in_same_likelihood")

# Construct a chain and write it out...
h5open("both_blocked_chain.h5", "w") do file
    write(file, chains)
end

#########################################
# add later
#########################################

# hind_plot = plot(scatter(1:length(data_hay.norm_levels), data_hay.norm_levels, yerr = data_hay.std_dev_mm, msc = 1))
# for i in 1:num_casts
#     plot!(rahmstorf(param = param_sets[1,:], temps = data_hay.norm_temps))
# end 
# display(hind_plot)