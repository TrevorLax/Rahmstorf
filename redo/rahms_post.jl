using DataFrames
using CSV
using LinearAlgebra


function time_filter(year)::Bool
    lower = isless(1950, year)
    upper = isless(year, 1981)

    return lower && upper
end


function synthetic_data_gen(frame, alpha, t_eq, rho1, sigma, n)

    s_levels = Array{typeof(alpha)}(undef,n)
    s_levels[1] = -118
    noise = Array{typeof(alpha)}(undef,n)

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end

    # add AR1 noise 
    sigma_rho_2 = sigma^2 
    sigma_ar1_2 = sqrt(sigma_rho_2*(1 - rho1^2))


    # initial value
    d = Normal(0, sigma_ar1_2 / (1 - rho1^2))
    noise[1] = rand(d, 1)[1]

    d = Normal(0, sigma_ar1_2)
    for i in 2:(n)
        noise[i] = (rho1*noise[i-1] + rand(d, 1)[1])
    end
    
    gen_levels = s_levels + noise
    frame.levels = gen_levels
    gen_levels .-= mean(filter([:years] => time_filter, frame).levels)

    H = abs.(collect(1:n)' .- collect(1:n))
    # cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + Diagonal(frame.stds.^2)
    cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + (sigma^2)*I

    return gen_levels, cov_matrix  
end


function rham_w_ar1(frame, alpha, t_eq, rho1, sigma, n)

    s_levels = Array{typeof(alpha)}(undef,n)
    s_levels[1] = -118

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end

    frame.levels = s_levels
    s_levels .-= mean(filter([:years] => time_filter, frame).levels)

    # generate covariance matrix
    sigma_rho_2 = sigma^2 
    sigma_ar1_2 = sqrt(sigma_rho_2*(1 - rho1^2))
    H = abs.(collect(1:n)' .- collect(1:n))
    cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + (sigma^2)*I

    return s_levels, cov_matrix  
end


function construct_rahmstorf_log_posterior_ar1()
    
    data = DataFrame(CSV.File("../../../data/church_sealevel_data_cleaned.csv"));
    levels, discard_cov_matrix = synthetic_data_gen(data, 2.0, -2.0, 0.8, 8, length(data.levels))
    # levels, discard_cov_matrix = rham_w_ar1(data, 0.002, -0.5, 0.5, 0.0002, length(data.levels))
    # levels, discard_cov_matrix = rham_w_ar1(data, 2.0, -2.0, 0.8, 12, length(data.levels))
    plot!(levels)

    function rahmstorf_posterior_ar1(params)

        alpha = params[1]
        t_eq  = params[2]
        rho1  = params[3]
        # sigma = params[4]
        sigma = 8

        if ((sigma <= 0) || 
            (abs(rho1) >= 1))
            return -Inf
        end

        # run model    
        sea_levels, cov_matrix = rham_w_ar1(data, alpha, t_eq, rho1, sigma, length(data.levels))

        # loglike   = logpdf(MvNormal(sea_levels, cov_matrix), levels)
        # loglike   = loglikelihood(MvNormal(sea_levels, cov_matrix), levels)
        loglike   = logpdf(MvNormal(cov_matrix), sea_levels - levels)
        log_alpha = logpdf(Normal(3, 1.5), alpha)
        log_t_eq  = logpdf(Normal(-1, 1.5), t_eq)
        log_rho1  = logpdf(truncated(Normal(0.5, 1), -0.99999, 0.99999), rho1)
        log_sigma = logpdf(Normal(10, 4), sigma)

        return (loglike + log_alpha + log_t_eq + log_rho1 + log_sigma)
        
        # return (loglike + log_alpha + log_t_eq + log_rho1)
    end

    return rahmstorf_posterior_ar1
end