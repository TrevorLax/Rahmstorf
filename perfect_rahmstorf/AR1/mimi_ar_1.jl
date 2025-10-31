using Turing, Distributions
using MCMCChains, Plots, StatsPlots
using CSV
using DataFrames
using Pkg
Pkg.status("Turing")
using PDMats
using LinearAlgebra
# using Random
using Serialization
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
    # println(sigma[1] / sqrt(1 - rho1^2))
    if (length(sigma) > 1)
        d = Normal(0, sigma[1] / sqrt(1 - rho1^2))
        tmp_copy[1] = rand(d, 1)[1]
        for i in 2:(length(temps))
            d = Normal(0, sigma[i])
            tmp_copy[i] = (rho1*tmp_copy[i-1] + rand(d, 1)[1])
        end
    else 
        d = Normal(0, sigma / sqrt(1 - rho1^2))
        # s_levels[1] .+ rand(d, 1)[1]
        tmp_copy[1] = rand(d, 1)[1]
        for i in 2:(length(temps))
            d = Normal(0, sigma)
            tmp_copy[i] = (rho1*tmp_copy[i-1] + rand(d, 1)[1])
        end
    end
    
    

    
    return s_levels + tmp_copy

end;


# Given user settings, create a function to run BRICK and return model output used for calibration.
function run_rahmstorf(; param = nothing, observations = nothing)

    # Run model with sampled parameter values.
    modeled_levels = rahmstorf(; param = param, temps = observations)
    
    # Normalize to base year
    modeled_levels .-= mean(modeled_levels[71:100]);

    # Return results.
    return modeled_levels
end

# priors_arr = ["alpha", truncated(Normal(3.4, 2), 1.4, 3.4), 
#               "t_eq", truncated(Normal(-1, 1), -2.5, 1.5),
#             #   "s0", truncated(Normal(-100, 50), -200, 50),
#               "rho1", truncated(Normal(.5, 2), -1, 1),
#               "sigma", truncated(Normal(5, 10), 0, 25)]

@model function rahmstorf_posterior(; temps, levels, obs_error, f_run_model, standardize_start_year::Int=1951, standardize_end_year::Int=1980)
    # priors
    alpha ~ truncated(Normal(3, 1), 1.4, 5.4)
    t_eq ~ truncated(Normal(-1, 0.5), -2.5, 1.5)
    s0 ~ truncated(Normal(-150, 50), -200, 50)
    rho1 ~ truncated(Normal(.5, .3), -0.9, 0.9)
    sigma ~ truncated(Normal(10, 5), 0, 25)

    # s0 = -100

    # run model    
    sea_levels = f_run_model(param = (alpha, t_eq, s0, rho1, sigma), observations = temps)

    epsilon = data.sigma_sealevel

    # Calculate length of residuals.
    n=length(obs_error)

    # Define AR(1) stationary process variance.
    sigma_process = sigma^2/(1-rho1^2)

    # Initialize AR(1) covariance matrix (just for convenience).
    H = abs.(collect(1:n)' .- collect(1:n))

    # Calculate residual covariance matrix (sum of AR(1) process variance and observation error variances).
    # Note: This follows Supplementary Information Equation (10) in Ruckert et al. (2017).
    cov_matrix = sigma_process * rho1 .^ H + Diagonal(epsilon.^2)
    # println(cov_matrix)

    
    
    levels ~ MvNormal(sea_levels, cov_matrix)

    # open("log_posteriors.txt", "a+") do file
    #     write(file, loglikelihood(MvNormal(sea_levels, cov_matrix), levels))
    # end
    # @show "going"
    # @show loglikelihood(MvNormal(sea_levels, cov_matrix), levels)    

end



function log_pdf_rahmstorf(; temps, levels, obs_error, f_run_model, standardize_start_year::Int=1951, standardize_end_year::Int=1980)

    # priors
    alpha = rand(Uniform(1.4,5.4), 1)[1]
    t_eq = rand(Uniform(-2.5, 1.5), 1)[1]
    s0 = rand(Uniform(-150, -50), 1)[1]
    rho1 = rand(Uniform(0.00001, 0.9999), 1)[1]
    sigma = rand(Uniform(5, 10), 1)[1]

    # run model    
    sea_levels = f_run_model(param = (alpha, t_eq, s0, rho1, sigma), observations = temps)

    epsilon = data.sigma_sealevel

    # Calculate length of residuals.
    n=length(obs_error)

    # Define AR(1) stationary process variance.
    sigma_process = sigma^2/(1-rho1^2)

    # Initialize AR(1) covariance matrix (just for convenience).
    H = abs.(collect(1:n)' .- collect(1:n))

    # Calculate residual covariance matrix (sum of AR(1) process variance and observation error variances).
    # Note: This follows Supplementary Information Equation (10) in Ruckert et al. (2017).
    cov_matrix = sigma_process * rho1 .^ H + Diagonal(epsilon.^2)
    # println(cov_matrix)

    
    
    output_levels = MvNormal(sea_levels, cov_matrix)

    residuals = rand(output_levels, 1) - levels 

    return logpdf(output_levels, residuals)
    

end 


function writedata(itr)
    io = IOBuffer()
    s = Serializer(io)
    Serialization.writeheader(s)
    for elt in itr
        serialize(s, elt)
    end
    take!(io)
end

function readdata(data)
    io = IOBuffer(data)
    while !eof(io)
        @show deserialize(io)
    end
end


# Import the "Default" dataset.
data = DataFrame(CSV.File("../../../../data/data_temperature_sealevel.csv"));

data_norm = copy(data)

data_1951_1980 = filter([:year] => time_filter, data_norm);
mean_temp_51_80 = mean(data_1951_1980.temperature);
data_norm.temperature .-= mean_temp_51_80;
temps_arr = data_norm.temperature;

generated_levels = rahmstorf(temps = temps_arr)
generated_levels .-= mean(generated_levels[71:100]);


sampler = NUTS(0.50);
# sampler = Gibbs(PG(100, :k), HMC(0.05, 10, :μ, :w));

nsamples = 5000
# increase threads on the cluster 
nchains = 5
(obs, err) = (generated_levels, data.sigma_sealevel);
model = rahmstorf_posterior(temps = temps_arr, levels = obs, obs_error = err, f_run_model = run_rahmstorf);




start_time = now() 

chains = sample(model, 
                sampler, 
                MCMCThreads(), 
                nsamples, 
                nchains; 
                save_state=true);



end_time = now()


chains_plot = plot(chains)

savefig(chains_plot, "mimi_fied_AR1_results")

# # Save the priors to a file 
# data = writedata((chains, priors_arr, start_time, end_time));

# serialize("mimi_ar_1.jls", data)