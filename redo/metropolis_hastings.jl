using Distributions


function metropolis_step_me(; params = nothing, posterior = nothing, stds = nothing)
    if !(isnothing(stds))
        @assert length(params) == length(stds)
    end
    # Propose new param
    # add value drawn from normal distribution to param - using 1 for sigma unless a std. dev. is given
    old_params = params
    new_params = copy(old_params)

    if (isnothing(stds))
        for i in 1:length(params)
            new_params[i] += rand(Normal(0, 1), 1)[1]
        end
    else
        for i in 1:length(params)
            new_params[i] += rand(Normal(0, stds[i]), 1)[1]
        end
    end

    # using log-likelihoods, so, cancel out
    accept_prob = min(1, (exp(posterior(new_params)[1]) / exp(posterior(old_params)[1])))
    u = rand(Uniform(0.000001, 0.999999), 1)[1]

    if (u <= accept_prob)
        return Dict("value" => new_params, "new" => true)
    else
        return Dict("value" => old_params, "new" => false)
    end
        
    return None
end


function metropolis_sampler_me(; init = nothing, posterior = nothing, steps = nothing, stds = nothing, burnin = 1000, lag = 1)
    results = Matrix{typeof(init[1])}(undef, steps, length(init))

    current_params = copy(init)

    for i in 1:burnin
        curr_step = metropolis_step_me(params = current_params, posterior = posterior, stds = stds)
        current_params = curr_step["value"]
    end

    for i in 1:steps
        for j in 1:lag
            curr_step = metropolis_step_me(params = current_params, posterior = posterior, stds = stds)
            current_params = curr_step["value"]
        end
        results[i,:] = current_params
    end

    return results

end



