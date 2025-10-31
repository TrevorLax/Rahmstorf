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
using StaticArrays

using TimerOutputs
using JSON3

const to = TimerOutput()



function time_filter(year)::Bool
    lower = isless(1950, year)
    upper = isless(year, 1981)

    return lower && upper
end



function synthetic_data_gen(frame, alpha, t_eq, rho0, sigma, s0, n)

    s_levels = Array{typeof(alpha)}(undef,n)
    s_levels[1] = s0
    noise = Array{typeof(alpha)}(undef,n)

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end

    # add AR1 noise 
    sigma_ar1_2 = sqrt((sigma^2)*(1 - rho0^2))


    # initial value
    d = Normal(0, sigma_ar1_2 / (1 - rho0^2))
    noise[1] = rand(d, 1)[1]

    d = Normal(0, sigma_ar1_2)
    for i in 2:(n)
        noise[i] = (rho0*noise[i-1] + rand(d, 1)[1])
    end
    
    gen_levels = s_levels + noise
    # frame.levels = gen_levels

    cov_matrix = ((sigma_ar1_2/(1 - rho0^2)) * (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))) + Diagonal(frame.stds.^2)

    return gen_levels, cov_matrix  
end


function rham_w_ar1(sm_frame, alpha, t_eq, rho0, sigma, s0, n)

    sea_levels = MVector{length(sm_frame[:,3]), typeof(s0)}(sm_frame[:,3])
    sea_levels[1] = s0
    n = length(sea_levels)

    for t in 1:(n-1)
        sea_levels[t+1] = sea_levels[t] + alpha*(sm_frame[:,2][t] - t_eq)
    end
    cov_matrix = (((sqrt((sigma^2)*(1 - rho0^2)))/(1 - rho0^2)) * (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))) + Diagonal((sm_frame[:,4]).^2)

    return sea_levels, cov_matrix  
end



# @model function rahmstorf_posterior(sMatrix_1, sMatrix_2, levels, std_mat_1, std_mat_2)
@model function rahmstorf_posterior(frame, levels, std_mat_1)
    alpha ~ Normal(2.5, 0.5)
    t_eq ~ Normal(-1.5, 0.5)
    rho0 ~ truncated(Normal(.5, .3), -0.9999, 0.9999)
    sigma ~ truncated(Normal(8, 3), 0, 15)
    s0 ~ Normal(-100, 20)

    n = length(frame.levels)
    sea_levels = Array{typeof(alpha)}(undef,n)
    sea_levels[1] = s0

    for t in 1:(n-1)
        sea_levels[t+1] = sea_levels[t] + alpha*(frame.temps[t] - t_eq)
    end


    part1 = ((sqrt((sigma^2)*(1 - rho0^2)))/(1 - rho0^2))
    part2 = (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))
    cov_matrix_1 = (part1 * part2) + std_mat_1

    cov_matrix = cov_matrix_1
    cov_matrix = Symmetric(cov_matrix)
    cov_matrix += Matrix(0.00001*I, size(cov_matrix))
    cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix))
 

    levels ~ MvNormal(sea_levels, cov_matrix)

end



@timeit to "load Data" begin

    hay_frame = DataFrame(CSV.File("../../data/hay_sealevel_data_cleaned.csv"));
    hay_frame.levels = (hay_frame.levels .-= mean(filter([:years] => time_filter, hay_frame).levels));
    hay_frame.temps = (hay_frame.temps .-= mean(filter([:years] => time_filter, hay_frame).temps));

    hay_levels = hay_frame.levels
    hay_mat = Diagonal((hay_frame.stds).^2)

end

@timeit to "setup model" begin

    # function to perform sampling and save chains to a file 
    # sampler = NUTS(500, 0.5);
    sampler = NUTS(1000, 0.65);
    nsamples = 500000
    nchains = 4
    # model = rahmstorf_posterior(church_Sm, hay_Sm, levels, church_mat, hay_mat);
    model = rahmstorf_posterior(hay_frame, hay_levels, hay_mat);

end

@timeit to "run model" begin

    chains = sample(model, sampler, MCMCThreads(), nsamples, nchains; save_state=true);

end

@timeit to "save results" begin

    # save the chain to file
    h5open("hay_only.h5", "w") do file
        write(file, chains);
    end


    plot(chains)
    savefig("hay_only_chains")


    _, i = findmax(chains[:lp])
    i = i.I[1]
    chains["alpha"][i]
    chains["t_eq"][i]
    chains["rho0"][i]
    chains["sigma"][i]

    levels_cal, discard_cov_matrix = rham_w_ar1(hay_frame, chains["alpha"][i], chains["t_eq"][i], chains["rho0"][i], chains["sigma"][i], chains["s0"][i], length(hay_levels))

    plot(hay_levels, label = ["hay data"])
    plot!(levels_cal, label = ["MAP"])
    savefig("hay_only_MAP")


    # plot 100 posterior samples 
    num_plots = minimum([1000, nsamples])
    hindcasts = Array{Float64}(undef, num_plots, length(hay_levels))
    post_is = rand(floor(Int64, (1/2)*length(chains["alpha"])):length(chains["alpha"]), num_plots)

    levels_cal, discard_cov_matrix = synthetic_data_gen(hay_frame, chains["alpha"][post_is[1]], chains["t_eq"][post_is[1]], 
                                                chains["rho0"][post_is[1]], chains["sigma"][post_is[1]], chains["s0"][post_is[1]], length(hay_levels))

    hay_frame.levels = levels_cal
    levels_cal .-= mean(filter([:years] => time_filter, hay_frame).levels)
    hindcasts[1,:] = levels_cal

    plt = plot(levels_cal, label = nothing)

    for i in 2:num_plots
        levels_cal, discard_cov_matrix = synthetic_data_gen(hay_frame, chains["alpha"][post_is[i]], chains["t_eq"][post_is[i]], 
                                                    chains["rho0"][post_is[i]], chains["sigma"][post_is[i]], chains["s0"][post_is[i]], length(hay_levels))
        hay_frame.levels = levels_cal
        levels_cal .-= mean(filter([:years] => time_filter, hay_frame).levels)  
        hindcasts[i,:] = levels_cal 
        plt = plot!(levels_cal, label = nothing)
    end

    
    plt = scatter!(hay_levels, label = "hay data")

    display(plt)

    savefig("hay_only_1000_post")


    quant_arr = Array{Float64}(undef, 2, length(hay_levels))
    for i in 1:length(hay_levels)
        quant_arr[:,i] = quantile(hindcasts[:,i], [0.025, 0.975])

    end

    plt = plot(quant_arr[1,:], label = "0.025")
    plt = plot!(quant_arr[2,:], label = "0.975")
    plt = scatter!(hay_levels, label = "hay data")

    savefig("hay_only_quantiles")


    chain_autocors = autocor(chains)

    autocor_matrix = zeros(chain_autocors.ncols - 1, chain_autocors.nrows)
    autocor_matrix[1,:] = getindex(chain_autocors.nt, 2)
    autocor_matrix[2,:] = getindex(chain_autocors.nt, 3)
    autocor_matrix[3,:] = getindex(chain_autocors.nt, 4)
    autocor_matrix[4,:] = getindex(chain_autocors.nt, 5)

    autocor_df = DataFrame(autocor_matrix, getindex(chain_autocors.nt, 1))

    plot(autocor_df[!, "alpha"], label= "alpha")
    plot!(autocor_df[!, "t_eq"], label= "t_eq")
    plot!(autocor_df[!, "rho0"], label= "rho0")
    plot!(autocor_df[!, "sigma"], label= "sigma")
    plot!(autocor_df[!, "s0"], label= "s0")

end

TimerOutputs.todict(to)
open("timing_results_hay_only.json", "w") do f
    write(f, JSON3.write(TimerOutputs.todict(to)))
end