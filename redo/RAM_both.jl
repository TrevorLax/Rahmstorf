using RobustAdaptiveMetropolisSampler
using Distributions
using MCMCChains
using StatsBase
using CSV
using DataFrames
using Statistics
using LinearAlgebra
using PlotlyJS
using BSON: @save, @load


function time_filter(year)::Bool
    lower = isless(1950, year)
    upper = isless(year, 1981)

    return lower && upper
end

function rhamstorf(frame, alpha, t_eq, rho0, sigma, s0, n)

    s_levels = Array{typeof(alpha)}(undef,n)
    s_levels[1] = s0

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end

    frame.levels = s_levels

    # generate covariance matrix
    sigma_rho_2 = sigma^2 
    sigma_ar1_2 = sqrt(sigma_rho_2*(1 - rho0^2))
    H = abs.(collect(1:n)' .- collect(1:n))
    cov_matrix = ((sigma_ar1_2/(1 - rho0^2)) * (rho0 .^ H)) + Diagonal((frame.stds).^2)

    return s_levels, cov_matrix  
end


# Make a function that wraps this function, loads the data, and then returns rahmstorf_posterior
function construct_rahmstorf_log_posterior()

    
    church_frame = DataFrame(CSV.File("../../../data/church_sealevel_data_cleaned.csv"));
    church_frame.levels = (church_frame.levels .-= mean(filter([:years] => time_filter, church_frame).levels));
    church_frame.temps = (church_frame.temps .-= mean(filter([:years] => time_filter, church_frame).temps));

    hay_frame = DataFrame(CSV.File("../../../data/hay_sealevel_data_cleaned.csv"));
    hay_frame.levels = (hay_frame.levels .-= mean(filter([:years] => time_filter, hay_frame).levels));
    hay_frame.temps = (hay_frame.temps .-= mean(filter([:years] => time_filter, hay_frame).temps));

    # levels_1, trash_cov_matrix = synthetic_data_gen(church_frame, 2.0, -2.0, 0.8, 8, -100, length(church_frame.levels))
    # levels_2, trash_cov_matrix = synthetic_data_gen(hay_frame, 2.0, -2.0, 0.8, 8, -100, length(hay_frame.levels))
    church_levels = church_frame.levels
    hay_levels = hay_frame.levels 

    frame_1 = church_frame
    frame_2 = hay_frame

    # levels = vcat(levels_1, levels_2)
    levels = vcat(church_levels, hay_levels)


    """
    log_posterior_mymodel: 
    the first input must be a vector of parameter values
    it must return the log of the posterior (log_likelihood + log_prior)
    """
    # function rahmstorf_posterior(params; church_frame, hay_frame, levels)
    function rahmstorf_posterior(params)

        # println("here 3")

        # priors

        alpha = params[1] 
        t_eq  = params[2] 
        rho0  = params[3] 
        sigma = params[4] 
        s0    = params[5] 
        rho1  = params[6]
        

        # println(params)

        if ((sigma <= 0) || 
            (abs(rho0) >= 1) ||
            (abs(rho1) >= 1))
            return -Inf
        end

        # run model
        sea_levels_1, cov_matrix_1 = rhamstorf(frame_1, alpha, t_eq, rho0, sigma, s0, length(frame_1.levels))
        sea_levels_2, cov_matrix_2 = rhamstorf(frame_2, alpha, t_eq, rho0, sigma, s0, length(frame_2.levels))
        sea_levels = vcat(sea_levels_1, sea_levels_2)

        n_1 = length(frame_1.levels)
        cov_matrix = vcat(hcat(cov_matrix_1, Matrix(rho1*I, n_1, n_1)), hcat(Matrix(rho1*I, n_1, n_1), cov_matrix_2))


        loglike   = loglikelihood(MvNormal(cov_matrix), sea_levels - levels)
        log_alpha = logpdf(Normal(3, 1.5), alpha)
        log_t_eq  = logpdf(Normal(-1, 1.5), t_eq)
        log_rho0  = logpdf(truncated(Normal(0.5, 1), -0.99999, 0.99999), rho0)
        log_sigma = logpdf(Normal(10, 4), sigma)
        log_s0 = logpdf(Normal(-118, 15), s0)
        log_rho1  = logpdf(truncated(Normal(0.5, 1), -0.99999, 0.99999), rho1)

        return (loglike + log_alpha + log_t_eq + log_rho0 + log_sigma + log_s0 + log_rho1)
    end

    return rahmstorf_posterior
end



# Carry out Bayesian calibration using robust adaptive metropolis MCMC algorithm.
total_chain_length = 1000000
initial_parameters = [2.5, -1.5, 0.5, 8.0, -100, 0.5]
initial_covariance_matrix = [0.1 0.001 0.001 0.001 0.001 0.001; 
                            0.001 0.1 0.001 0.001 0.001 0.001; 
                            0.001 0.001 0.1 0.001 0.001 0.001;
                            0.001 0.001 0.001 0.1 0.001 0.001;
                            0.001 0.001 0.001 0.001 0.1 0.001;
                            0.001 0.001 0.001 0.001 0.001 0.1]

log_post_mymodel = construct_rahmstorf_log_posterior()

# @time chain_raw, accept_rate, cov_matrix, log_post = RAM_sample(log_post_mymodel, initial_parameters, 
#                                                      initial_covariance_matrix, Int(total_chain_length), opt_α=0.234, output_log_probability_x=true)
@time chain_raw, accept_rate, cov_matrix, log_post = RAM_sample(log_post_mymodel, initial_parameters, 
                                                     initial_covariance_matrix, Int(total_chain_length), opt_α=0.4, output_log_probability_x=true)

# last_n = minimum(Int64(floor(total_chain_length/10)), 100000)
last_n = 100000
p1 = plot(chain_raw[end-last_n:end,1])
p2 = plot(chain_raw[end-last_n:end,2])
p3 = plot(chain_raw[end-last_n:end,3])
p4 = plot(chain_raw[end-last_n:end,4])
p5 = plot(chain_raw[end-last_n:end,5])
p6 = plot(chain_raw[end-last_n:end,6])
p = [p1; p2; p3; p4; p5; p6]
relayout!(p)
p
savefig(p, "RAMS_chains.png")


# save the chain to file
@save "RAMS_data.bson" chain_raw