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



function time_filter(year)::Bool
    lower = isless(1950, year)
    upper = isless(year, 1981)

    return lower && upper
end



function synthetic_data_gen(frame, alpha, t_eq, rho1, sigma, s0, n)

    s_levels = Array{typeof(alpha)}(undef,n)
    # s_levels[1] = -118
    s_levels[1] = s0
    noise = Array{typeof(alpha)}(undef,n)

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end 

    # add AR1 noiae 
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
    cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + Diagonal(frame.stds.^2)
    # cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + (sigma^2)*I

    return gen_levels, cov_matrix  
end


function rham_w_ar1(frame, alpha, t_eq, rho1, sigma, s0, n)

    s_levels = Array{typeof(alpha)}(undef,n)
    s_levels[1] = s0

    for t in 1:(n-1)
        s_levels[t+1] = s_levels[t] + alpha*(frame.temps[t] - t_eq)
    end

    frame.levels = s_levels
    # s_levels .-= mean(filter([:years] => time_filter, frame).levels)

    # generate covariance matrix
    sigma_rho_2 = sigma^2 
    sigma_ar1_2 = sqrt(sigma_rho_2*(1 - rho1^2))
    H = abs.(collect(1:n)' .- collect(1:n))
    # cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + (sigma^2)*I
    cov_matrix = ((sigma_ar1_2/(1 - rho1^2)) * (rho1 .^ H)) + Diagonal((frame.stds).^2)

    return s_levels, cov_matrix  
end



@model function rahmstorf_posterior(frame_1, frame_2, levels)
    # priors
    alpha ~ truncated(Normal(2.5, 0.5), 1.4, 5.4)
    t_eq ~ truncated(Normal(-1.5, 0.5), -2.5, 1.5)
    rho1 ~ truncated(Normal(.5, .3), -0.9999, 0.9999)
    sigma ~ truncated(Normal(8, 3), 0, 15)
    s0 ~ Normal(-100, 20)
    rho0 ~ truncated(Normal(.5, .3), -0.9999, 0.9999)

    sea_levels_1, cov_matrix_1 = rham_w_ar1(frame_1, alpha, t_eq, rho1, sigma, s0, length(frame_1.levels))
    sea_levels_2, cov_matrix_2 = rham_w_ar1(frame_2, alpha, t_eq, rho1, sigma, s0, length(frame_2.levels))

    sea_levels = vcat(sea_levels_1, sea_levels_2)

    n_1 = length(frame_1.levels)
    n_2 = length(frame_2.levels)
    # cov_matrix = vcat(hcat(cov_matrix_1, zeros(n_1,n_1)), hcat(zeros(n_2,n_2), cov_matrix_2))
    cov_matrix = vcat(hcat(cov_matrix_1, Matrix(rho0*sigma*I, n_1, n_1)), hcat(Matrix(rho0*sigma*I, n_1, n_1), cov_matrix_2))
    cov_matrix = Symmetric(cov_matrix)
    cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix))
    
    # return levels = rand(MvNormal(sea_levels, cov_matrix), 1)[1]
    levels ~ MvNormal(sea_levels, cov_matrix)


end

# load data
church_frame = DataFrame(CSV.File("../../../data/church_sealevel_data_cleaned.csv"));
church_frame.levels = (church_frame.levels .-= mean(filter([:years] => time_filter, church_frame).levels));
church_frame.temps = (church_frame.temps .-= mean(filter([:years] => time_filter, church_frame).temps));

hay_frame = DataFrame(CSV.File("../../../data/hay_sealevel_data_cleaned.csv"));
hay_frame.levels = (hay_frame.levels .-= mean(filter([:years] => time_filter, hay_frame).levels));
hay_frame.temps = (hay_frame.temps .-= mean(filter([:years] => time_filter, hay_frame).temps)); 


church_levels = church_frame.levels
hay_levels = hay_frame.levels

# plot(church_frame.levels)
# plot!(hay_frame.levels)


levels = vcat(church_frame.levels, hay_frame.levels);




##############################################################################



# 1. pick set of parameters: alpha, rho0, s0, sigma, Teq, rho1
alpha_exact = 2.5
t_eq_exact  = -1.5
rho0_exact  = 0.60
sigma_exact = 1.0
s0_exact = -100.0
rho1_exact = 0.80

# 2. make the covariance matrix using those stat. parameters, sample residuals (first 100ish are church & white, next 100ish are Hay)
n = length(church_frame.levels) 
part1 = (sqrt((sigma_exact^2)*(1 - rho0_exact^2))) / (1 - rho0_exact^2)
part2 = rho0_exact .^ abs.(collect(1:n)' .- collect(1:n))
cov_matrix_church_exact = (part1 * part2) + Diagonal((church_frame.stds).^2)
cov_matrix_hay_exact    = (part1 * part2) + Diagonal((hay_frame.stds).^2)

off_diag_matrix_exact = Matrix(rho1_exact*sigma_exact*I, n, n)

cov_matrix_exact = vcat(hcat(cov_matrix_church_exact, off_diag_matrix_exact), hcat(off_diag_matrix_exact, cov_matrix_hay_exact))
cov_matrix_exact += Matrix(0.00001*I, size(cov_matrix_exact))
cov_matrix_exact = Symmetric(cov_matrix_exact)
cov_matrix_exact = (1/2)*(cov_matrix_exact + transpose(cov_matrix_exact))

residuals = rand(MvNormal(cov_matrix_exact), 1)


# 3. run the Rahmstorf model using alpha, s0, Teq
hay_synthetic_levels, dump    = synthetic_data_gen(hay_frame, alpha_exact, t_eq_exact, rho0_exact, sigma_exact, s0_exact, length(hay_frame.levels))
church_synthetic_levels, dump = synthetic_data_gen(church_frame, alpha_exact, t_eq_exact, rho0_exact, sigma_exact, s0_exact, length(church_frame.levels))

synthetic_levels = vcat(church_synthetic_levels, hay_synthetic_levels)

# 4. add those residuals to the model output to generate 2 synthetic data sets (Church first bunch, second bunch is Hay)
synthetic_levels += residuals




################################################################################

levels = synthetic_levels

################################################################################


# function to perform sampling and save chains to a file 
sampler = NUTS(500, 0.5);
nsamples = 1000
nchains = 4
model = rahmstorf_posterior(church_frame, hay_frame, levels);

chains = sample(model, sampler, MCMCThreads(), nsamples, nchains; save_state=true);

# save the chain to file
h5open("all_threaded.h5", "w") do file
    write(file, chains);
end


plot(chains)
savefig("all_w_thread_chains_2")


_, i = findmax(chains[:lp])
i = i.I[1]
chains["alpha"][i]
chains["t_eq"][i]
chains["rho1"][i]
chains["sigma"][i]
chains["rho0"][i]

levels_cal, discard_cov_matrix = rham_w_ar1(church_frame, chains["alpha"][i], chains["t_eq"][i], chains["rho1"][i], chains["sigma"][i], chains["s0"][i], length(church_frame.levels))

plot(synthetic_levels[1:n], label = ["church data"])
plot!(synthetic_levels[n+1:2*n], label = ["hay data"])
plot!(levels_cal, label = ["MAP"])
savefig("all_w_thread_MAP_2")


# plot 100 posterior samples 
num_plots = 1000
hindcasts = Array{Float64}(undef, num_plots, length(church_levels))
post_is = rand(floor(Int64, (1/2)*length(chains["alpha"])):length(chains["alpha"]), num_plots)

levels_cal, discard_cov_matrix = synthetic_data_gen(church_frame, chains["alpha"][post_is[1]], chains["t_eq"][post_is[1]], 
                                            chains["rho1"][post_is[1]], chains["sigma"][post_is[1]], chains["s0"][post_is[1]], length(church_frame.levels))

church_frame.levels = levels_cal
levels_cal .-= mean(filter([:years] => time_filter, church_frame).levels)
hindcasts[1,:] = levels_cal

plt = plot(levels_cal, label = nothing)

for i in 2:num_plots
    levels_cal, discard_cov_matrix = synthetic_data_gen(church_frame, chains["alpha"][post_is[i]], chains["t_eq"][post_is[i]], 
                                                chains["rho1"][post_is[i]], chains["sigma"][post_is[i]], chains["s0"][post_is[i]], length(church_frame.levels))
    church_frame.levels = levels_cal
    levels_cal .-= mean(filter([:years] => time_filter, church_frame).levels)  
    hindcasts[i,:] = levels_cal 
    plt = plot!(levels_cal, label = nothing)
end

plt = scatter!(synthetic_levels[1:n], label = "church data")
plt = scatter!(synthetic_levels[n+1:2*n], label = "hay data")

display(plt)

savefig("all_w_thread_1000_post_2")


quant_arr = Array{Float64}(undef, 2, length(church_levels))
for i in 1:length(church_levels)
    quant_arr[:,i] = quantile(hindcasts[:,i], [0.025, 0.975])

end

plt = plot(quant_arr[1,:], label = "0.025")
plt = plot!(quant_arr[2,:], label = "0.975")
plt = scatter!(synthetic_levels[1:n], label = "church data")
plt = scatter!(synthetic_levels[n+1:2*n], label = "hay data")

savefig("all_w_quantiles_both_2")


chain_autocors = autocor(chains)

autocor_matrix = zeros(chain_autocors.ncols - 1, chain_autocors.nrows)
autocor_matrix[1,:] = getindex(chain_autocors.nt, 2)
autocor_matrix[2,:] = getindex(chain_autocors.nt, 3)
autocor_matrix[3,:] = getindex(chain_autocors.nt, 4)
autocor_matrix[4,:] = getindex(chain_autocors.nt, 5)

autocor_df = DataFrame(autocor_matrix, getindex(chain_autocors.nt, 1))

plot(autocor_df[!, "alpha"], label= "alpha")
plot!(autocor_df[!, "t_eq"], label= "t_eq")
plot!(autocor_df[!, "rho1"], label= "rho1")
plot!(autocor_df[!, "sigma"], label= "sigma")
plot!(autocor_df[!, "s0"], label= "s0")
plot!(autocor_df[!, "rho0"], label= "rho0")
savefig("all_w_threads_nuts_autocor_2")


##############
#
# plot the error 
# err_levels = levels_cal - levels
# println(mean(err_levels))
# plot(err_levels)
# savefig("error")
#
#
