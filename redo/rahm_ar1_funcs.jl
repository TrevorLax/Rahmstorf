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






@model function rahmstorf_posterior(; temps, levels, obs_error, f_run_model, standardize_start_year::Int=1951, standardize_end_year::Int=1980)
    # priors
    alpha ~ truncated(Normal(3, 1), 1.4, 5.4)
    t_eq ~ truncated(Normal(-1, 1), -2.5, 1.5)
    s0 ~ truncated(Normal(-150, 50), -200, 50)
    rho1 ~ truncated(Normal(.5, .5), -0.9, 0.9)
    sigma ~ truncated(Normal(20, 5), 0, 45)

    # run model    
    sea_levels = f_run_model(param = (alpha, t_eq, s0, rho1, sigma), observations = temps)

    # epsilon = data.sigma_sealevel
    epsilon = obs_error

    # Calculate length of residuals.
    n=length(obs_error)

    # Define AR(1) stationary process variance.
    sigma_process = sigma^2/(1-rho1^2)

    # Initialize AR(1) covariance matrix (just for convenience).
    H = abs.(collect(1:n)' .- collect(1:n))

    # Calculate residual covariance matrix (sum of AR(1) process variance and observation error variances).
    # Note: This follows Supplementary Information Equation (10) in Ruckert et al. (2017).
    cov_matrix = sigma_process * rho1 .^ H + Diagonal(epsilon.^2)

    
    # return levels = rand(MvNormal(sea_levels, cov_matrix), 1)[1]
    levels ~ MvNormal(sea_levels, cov_matrix)


end