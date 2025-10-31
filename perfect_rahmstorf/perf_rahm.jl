# Import Turing and Distributions.
using Turing, Distributions

# Import MCMCChains, Plots, and StatsPlots for visualizations and diagnostics.
using MCMCChains, Plots, StatsPlots

# Set a seed for reproducibility.
using Random
Random.seed!(42);

using CSV
using DataFrames

using Pkg
Pkg.status("Turing")

function rahmstorf(; alpha = 3.4, t_eq = -0.5, s_init = 0, temps = nothing, dt = 1)

    num_years = length(temps)
    s_levels = zeros(num_years, 1)
    s_levels[1] = s_init
    for t in 1:(num_years-1)
        s_levels[t+1] = s_levels[t] + alpha*(dt)*(temps[t] - t_eq)
    end

    return s_levels

end;

function time_filter(year)::Bool
    lower = isless(1950, year)
    upper = isless(year, 1981)

    return lower && upper
end;


# Import the "Default" dataset.
data = DataFrame(CSV.File("C:\\Users\\winnieThePooh\\My Drive\\Grad_School\\Tony_and_Trevor\\data\\data_temperature_sealevel.csv"));

# Show the first six rows of the dataset.
first(data, 6)





# data_1951_1980 = filter(((:year => 1951) && (:year <= 1980), data()))

data_norm = copy(data)

data_1951_1980 = filter([:year] => time_filter, data_norm);

mean_temp_51_80 = mean(data_1951_1980.temperature);
mean_level_51_80 = mean(data_1951_1980.sealevel);

data_norm.temperature .-= mean_temp_51_80;
data_norm.sealevel .-= mean_level_51_80;

temps_arr = data_norm.temperature;

generated_levels = rahmstorf(temps = temps_arr, s_init=0)
generated_levels .-= mean(generated_levels[71:100]);

plot(generated_levels)

dist_tmp = Normal(0,5)
noise = rand(dist_tmp, length(generated_levels))

noisy_levels = generated_levels + noise

plot(noisy_levels)



@model function rahmstorf_model(; temps = nothing, dt = 1, std_devs = nothing, data = nothing)

    alpha ~ Uniform(1.4,5.4)
    t_eq ~ Uniform(-2.5, 1.5)
    s0 ~ Uniform(-150, -50)
    results = [s0]

    for t in 1:(length(temps)-1)
        push!(results, results[t] + alpha*(dt)*(temps[t] - t_eq))

    end

    

    results .-= mean(results[71:100])

    for i in 1:length(results)
        data[i] ~ Normal(results[i], 5)
    end

end;


sampler = NUTS()
nsamples = 10000
nchains = 3
model = rahmstorf_model(; temps = temps_arr, std_devs = data.sigma_sealevel, data = noisy_levels);


chains = sample(model, sampler, MCMCThreads(), nsamples, nchains);


chains_plot = plot(chains)