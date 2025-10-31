using RobustAdaptiveMetropolisSampler
using Distributions
using MCMCChains
using Plots
using StatsPlots
using Random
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




function ar1_with_cov(frame, alpha, t_eq, rho1, sigma)

    # frame_copy = copy(frame)

    n = length(frame.levels)

    s_levels = Array{typeof(alpha)}(undef,n)
    # s_levels[1] = s0
    s_levels[1] = -118
    noise = Array{typeof(alpha)}(undef,n)

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end

    # add AR1 noise 
    # Define AR(1) stationary process variance.
    sigma_process = sigma^2 / (1-rho1^2)

    d = Normal(0, sigma_process)
    noise[1] = rand(d, 1)[1]
    for i in 2:(n)
        d = Normal(0, sigma)
        noise[i] = (rho1*noise[i-1] + rand(d, 1)[1])
    end
    
    gen_levels = s_levels + noise

    frame.levels = gen_levels

    # Normalize to base year
    gen_levels .-= mean(filter([:years] => time_filter, frame).levels)

    # Initialize AR(1) covariance matrix (just for convenience).
    H = abs.(collect(1:n)' .- collect(1:n))

    # Calculate residual covariance matrix (sum of AR(1) process variance and observation error variances).
    # Note: This follows Supplementary Information Equation (10) in Ruckert et al. (2017).
    cov_matrix = sigma_process * rho1 .^ H + Diagonal(frame.stds.^2)

    return gen_levels, cov_matrix

end



"""
log_posterior_mymodel: 
the first input must be a vector of parameter values
it must return the log of the posterior (log_likelihood + log_prior)
"""
function rahmstorf_posterior(params; church_frame, hay_frame, levels)
    # priors

    alpha = params[1] #~ truncated(Normal(3, 1.5), 1, 6)
    t_eq  = params[2] #~ truncated(Normal(-1, 1.5), -3, 2)
    rho1  = params[3] #~ truncated(Normal(.5, .5), -1, 1)
    sigma = params[4] #~ truncated(Normal(20, 8), 0, 45)
    rho0  = params[5] #~ truncated(Normal(.5, .5), -1, 1)

    # run model    
    sea_levels_church, cov_matrix_church = ar1_with_cov(church_frame, alpha, t_eq, rho1, sigma)
    sea_levels_hay, cov_matrix_hay = ar1_with_cov(hay_frame, alpha, t_eq, rho1, sigma)

    # The overall covariance matrix is a rectangular matrix consisting of 4 squares
    # church and Hay on diagonal blocks 
    # concate the results from the Rahmstorf model 
    sea_levels = cat(sea_levels_church, sea_levels_hay, dims = (1, 1)) 
    
    both_length = length(sea_levels)
    church_length = length(sea_levels_church)
    hay_length = length(sea_levels_hay)

    cov_matrix = Array{typeof(sea_levels[1])}(undef, both_length, both_length)
    cov_matrix[1:church_length,1:church_length] = cov_matrix_church
    cov_matrix[church_length+1:end,church_length+1:end] = cov_matrix_hay
    # bottom chunk
    cov_matrix[church_length+1:end,1:church_length] = Matrix(rho0*I, church_length, church_length)

    # top chunk
    cov_matrix[1:church_length,church_length+1:end] = Matrix(rho0*I, church_length, church_length)

    # ndiag = both_length
    # diag_matrix = Matrix(1I, ndiag, ndiag)
    # cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix)) + diag_matrix
    

    loglike   = loglikelihood(MvNormal(sea_levels, cov_matrix), levels)
    log_alpha = logpdf(Normal(3, 1.5), alpha)
    log_t_eq  = logpdf(Normal(-1, 1.5), t_eq)
    log_rho1  = logpdf(Normal(.5, .5), rho1)
    log_sigma = logpdf(Normal(20, 8), sigma)
    log_rho0  = logpdf(Normal(.5, .5), rho0)

    return (loglike + log_alpha + log_t_eq + log_rho1 + log_sigma + log_rho0)

end



data_church = DataFrame(CSV.File("data/church_sealevel_data_cleaned.csv"));
data_hay = DataFrame(CSV.File("data/hay_sealevel_data_cleaned.csv"));


data_church.levels = (data_church.levels .-= mean(filter([:years] => time_filter, data_church).levels));
data_church.temps = (data_church.temps .-= mean(filter([:years] => time_filter, data_church).temps));
data_hay.levels = (data_hay.levels .-= mean(filter([:years] => time_filter, data_hay).levels));
data_hay.temps = (data_hay.temps .-= mean(filter([:years] => time_filter, data_hay).temps));

levels = cat(data_church.levels, data_hay.levels, dims = (1, 1))



# Carry out Bayesian calibration using robust adaptive metropolis MCMC algorithm.
Random.seed!(42) # for reproducibility
initial_parameters = [rand(Normal(3, 1.5), 1), rand(Normal(-1, 1.5), 1), rand(Normal(.5, .5), 1), rand(Normal(20, 8), 1), rand(Normal(.5, .5), 1)]
@time chain_raw, accept_rate, cov_matrix, log_post = RAM_sample(rahmstorf_posterior(initial_parameters, church_frame = data_church, hay_frame = data_hay, levels = levels), initial_parameters, 
                                                     initial_covariance_matrix, Int(total_chain_length), opt_α=0.234, output_log_probability_x=true)