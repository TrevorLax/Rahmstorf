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

    #
    # should this diagonal matrix be frame.stds or sigma?
    #
    cov_matrix = ((sigma_ar1_2/(1 - rho0^2)) * (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))) + Diagonal(frame.stds.^2)

    return gen_levels, cov_matrix  
end



function rham_w_ar1(frame, alpha, t_eq, rho0, sigma, s0, n)

    sea_levels = MVector{length(frame.levels), typeof(s0)}(frame.levels)
    sea_levels[1] = s0
    n = length(sea_levels)

    for t in 1:(n-1)
        sea_levels[t+1] = sea_levels[t] + alpha*(frame.temps[t] - t_eq)
    end
    cov_matrix = (((sqrt((sigma^2)*(1 - rho0^2)))/(1 - rho0^2)) * (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))) + Diagonal((frame.stds).^2)

    return sea_levels, cov_matrix  
end



@model function rahmstorf_posterior(frame_1, frame_2, levels, std_mat_1, std_mat_2)
    alpha ~ Normal(2.5, 0.5)
    t_eq ~ Normal(-1.5, 0.5)
    rho0 ~ truncated(Normal(.5, .3), -0.9999, 0.9999)
    sigma ~ truncated(Normal(8, 3), 0, 15)
    s0 ~ Normal(-100, 20)
    rho1 ~ truncated(Normal(.5, .3), -0.9999, 0.9999)

    sea_levels_1 = MVector{length(frame_1.levels), typeof(s0)}(frame_1.levels)
    sea_levels_2 = MVector{length(frame_2.levels), typeof(s0)}(frame_2.levels)
    sea_levels_1[1] = s0
    sea_levels_2[1] = s0
    n = length(sea_levels_1)

    for t in 1:(n-1)
        sea_levels_1[t+1] = sea_levels_1[t] + alpha*(frame_1.temps[t] - t_eq)
        sea_levels_2[t+1] = sea_levels_2[t] + alpha*(frame_2.temps[t] - t_eq)
    end

    sea_levels = vcat(sea_levels_1, sea_levels_2)

    part1 = ((sqrt((sigma^2)*(1 - rho0^2)))/(1 - rho0^2))
    part2 = (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))
    cov_matrix_1 = (part1 * part2) + std_mat_1
    cov_matrix_2 = (part1 * part2) + std_mat_2

    off_diag_matrix = Matrix(rho1*sigma*I, n, n)

    cov_matrix = vcat(hcat(cov_matrix_1, off_diag_matrix), hcat(off_diag_matrix, cov_matrix_2))
    cov_matrix = Symmetric(cov_matrix)
    cov_matrix += Matrix(0.00001*I, size(cov_matrix))
    cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix))

    levels ~ MvNormal(sea_levels, cov_matrix)
end









# load data
church_frame = DataFrame(CSV.File("../../../data/church_sealevel_data_cleaned.csv"));
church_frame.levels = (church_frame.levels .-= mean(filter([:years] => time_filter, church_frame).levels));
church_frame.temps  = (church_frame.temps .-= mean(filter([:years] => time_filter, church_frame).temps));

hay_frame = DataFrame(CSV.File("../../../data/hay_sealevel_data_cleaned.csv"));
hay_frame.levels = (hay_frame.levels .-= mean(filter([:years] => time_filter, hay_frame).levels));
hay_frame.temps  = (hay_frame.temps .-= mean(filter([:years] => time_filter, hay_frame).temps));

church_levels = church_frame.levels
hay_levels    = hay_frame.levels

levels = vcat(church_levels, hay_levels);







# 1. pick set of parameters: alpha, rho0, s0, sigma, Teq, rho1
alpha_exact = 2.5
t_eq_exact  = -1.5
rho0_exact  = 0.60
sigma_exact = 10.0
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


# 5. run it "forward" using your calibration software, methods, etc and see if you can recover the true parameters

sampler = NUTS(1000, 0.65);
nsamples = 50000
nchains = 4

std_mat_church = Diagonal((church_frame.stds).^2)
std_mat_hay    = Diagonal((hay_frame.stds).^2)
model = rahmstorf_posterior(church_frame, hay_frame, synthetic_levels, std_mat_church, std_mat_hay);
chains = sample(model, sampler, MCMCThreads(), nsamples, nchains; save_state=true);



# save the chain to file
h5open("synth_data.h5", "w") do file
    write(file, chains);
end


plot(chains)
savefig("synth_data_chains")


_, i = findmax(chains[:lp])
i = i.I[1]
chains["alpha"][i]
chains["t_eq"][i]
chains["rho0"][i]
chains["sigma"][i]
chains["rho1"][i]

levels_cal, discard_cov_matrix = rham_w_ar1(church_frame, chains["alpha"][i], chains["t_eq"][i], chains["rho0"][i], chains["sigma"][i], chains["s0"][i], length(church_frame.levels))

plot(church_levels, label = ["church data"])
plot!(hay_levels, label = ["hay data"])
plot!(levels_cal, label = ["MAP"])
savefig("off_diags_1_MAP")


# plot 100 posterior samples 
num_plots = minimum([1000, nsamples])
hindcasts = Array{Float64}(undef, num_plots, length(church_levels))
post_is = rand(floor(Int64, (1/2)*length(chains["alpha"])):length(chains["alpha"]), num_plots)

levels_cal, discard_cov_matrix = synthetic_data_gen(church_frame, chains["alpha"][post_is[1]], chains["t_eq"][post_is[1]], 
                                            chains["rho0"][post_is[1]], chains["sigma"][post_is[1]], chains["s0"][post_is[1]], length(church_frame.levels))

church_frame.levels = levels_cal
levels_cal .-= mean(filter([:years] => time_filter, church_frame).levels)
hindcasts[1,:] = levels_cal

plt = plot(levels_cal, label = nothing)

for i in 2:num_plots
    levels_cal, discard_cov_matrix = synthetic_data_gen(church_frame, chains["alpha"][post_is[i]], chains["t_eq"][post_is[i]], 
                                                chains["rho0"][post_is[i]], chains["sigma"][post_is[i]], chains["s0"][post_is[i]], length(church_frame.levels))
    church_frame.levels = levels_cal
    levels_cal .-= mean(filter([:years] => time_filter, church_frame).levels)  
    hindcasts[i,:] = levels_cal 
    plt = plot!(levels_cal, label = nothing)
end

plt = scatter!(church_levels, label = "church data")
plt = scatter!(hay_levels, label = "hay data")

display(plt)

savefig("synth_data_post")


quant_arr = Array{Float64}(undef, 2, length(church_levels))
for i in 1:length(church_levels)
    quant_arr[:,i] = quantile(hindcasts[:,i], [0.025, 0.975])

end

plt = plot(quant_arr[1,:], label = "0.025")
plt = plot!(quant_arr[2,:], label = "0.975")
plt = scatter!(church_levels, label = "church data")
plt = scatter!(hay_levels, label = "hay data")

savefig("synth_data_quantiles")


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
plot!(autocor_df[!, "rho1"], label= "rho1")
savefig("synth_data_autocor")
