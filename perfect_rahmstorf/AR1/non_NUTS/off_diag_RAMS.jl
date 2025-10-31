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




# function to create 'Building blocks for Relevant Ice and Climate Knowledge' (BRICK) model.
"""
    get_model(;rcp_scenario::String="RCP85", start_year::Int=1850, end_year::Int=2020)

Return a MimiBRICK model instance that can be modified and run.

Function Arguments:

      rcp_scenario = RCP scenario for exogenous forcing
      start_year   = initial year of the simulation period
      end_year     = ending year of the simulation period
"""
function get_model(;rcp_scenario::String="RCP85", start_year::Int=1850, end_year::Int=2020)

    #-----------------------#
    # ----- Load Data ----- #
    #-----------------------#

    # Load exogenous time-series for global surface temperature and ocean heat content (output from SNEASY under RCP8.5).
    # NOTE: for now, only `rcp_scenario = "RCP85"` is supported
    temperature_scenario = DataFrame(CSV.File("data/hay_sealevel_data_cleaned.csv"))
    oceanheat_scenario   = DataFrame(CSV.File("data/church_sealevel_data_cleaned.csv"))

    #-------------------------#
    # ----- Build BRICK ----- #
    #-------------------------#

    # Create a Mimi-model instance.
    brick = Model()

    # Set model time horizon, defaults to 1850-2300.
    set_dimension!(brick, :time, start_year:end_year)

    # Add in BRICK components.
    add_comp!(brick, antarctic_ocean)
    add_comp!(brick, antarctic_icesheet)
    add_comp!(brick, glaciers_small_icecaps)
    add_comp!(brick, greenland_icesheet)
    add_comp!(brick, thermal_expansion)
    add_comp!(brick, landwater_storage)
    add_comp!(brick, global_sea_level)

    #-------------------------------------#
    # ----- Assign Model Parameters ----- #
    #-------------------------------------#

    # ----- Antarctic Ocean ----- #

    update_param!(brick, :antarctic_ocean, :anto_α, 0.28)
    update_param!(brick, :antarctic_ocean, :anto_β, 0.95)

    # ----- Antarctic Ice Sheet ----- #

    update_param!(brick, :antarctic_icesheet, :ais_ρ_ice, 917.0)
    update_param!(brick, :antarctic_icesheet, :ais_ρ_seawater, 1030.0)
    update_param!(brick, :antarctic_icesheet, :ais_ρ_rock, 4000.0)
    update_param!(brick, :antarctic_icesheet, :ais_sea_level₀, 0.0)
    update_param!(brick, :antarctic_icesheet, :ais_ocean_temperature₀, 0.72)
    update_param!(brick, :antarctic_icesheet, :ais_radius₀, 1.864e6)
    update_param!(brick, :antarctic_icesheet, :ais_bedheight₀, 781.0)
    update_param!(brick, :antarctic_icesheet, :ais_slope, 0.0006)
    update_param!(brick, :antarctic_icesheet, :ais_μ, 11.0)
    update_param!(brick, :antarctic_icesheet, :ais_runoffline_snowheight₀, 1400.0)
    update_param!(brick, :antarctic_icesheet, :ais_c, 100.0)
    update_param!(brick, :antarctic_icesheet, :ais_precipitation₀, 0.37)
    update_param!(brick, :antarctic_icesheet, :ais_κ, 0.062)
    update_param!(brick, :antarctic_icesheet, :ais_ν, 0.0086)
    update_param!(brick, :antarctic_icesheet, :ais_iceflow₀, 1.2)
    update_param!(brick, :antarctic_icesheet, :ais_γ, 2.9)
    update_param!(brick, :antarctic_icesheet, :ais_α, 0.23)
    update_param!(brick, :antarctic_icesheet, :ais_temperature_coefficient, 0.8365)
    update_param!(brick, :antarctic_icesheet, :ais_temperature_intercept, 15.42)
    update_param!(brick, :antarctic_icesheet, :ais_local_fingerprint, -1.18)
    update_param!(brick, :antarctic_icesheet, :ocean_surface_area, 3.619e14)
    update_param!(brick, :antarctic_icesheet, :temperature_threshold, -15.0)
    update_param!(brick, :antarctic_icesheet, :λ, 0.0093)
    update_param!(brick, :antarctic_icesheet, :include_ais_DSL, true)

    # ----- Glaciers & Small Ice Caps ----- #

    update_param!(brick, :glaciers_small_icecaps, :gsic_β₀, 0.0013)
    update_param!(brick, :glaciers_small_icecaps, :gsic_v₀, 0.376)
    update_param!(brick, :glaciers_small_icecaps, :gsic_s₀, -0.0138)
    update_param!(brick, :glaciers_small_icecaps, :gsic_n, 0.847)
    update_param!(brick, :glaciers_small_icecaps, :gsic_teq, -0.15)

    # ----- Greenland Ice Sheet ----- #

    update_param!(brick, :greenland_icesheet, :greenland_a, -1.37)
    update_param!(brick, :greenland_icesheet, :greenland_b, 8.06)
    update_param!(brick, :greenland_icesheet, :greenland_α, 0.0008)
    update_param!(brick, :greenland_icesheet, :greenland_β, 0.00009)
    update_param!(brick, :greenland_icesheet, :greenland_v₀, 7.52)

    # ----- Thermal Expansion ----- #

    update_param!(brick, :thermal_expansion, :te_A, 3.619e14)
    update_param!(brick, :thermal_expansion, :te_C, 3991.86795711963)
    update_param!(brick, :thermal_expansion, :te_ρ, 1027.0)
    update_param!(brick, :thermal_expansion, :te_α, 0.16)
    update_param!(brick, :thermal_expansion, :te_s₀, 0.0)
    update_param!(brick, :thermal_expansion, :ocean_heat_mixed, zeros(length(start_year:end_year)))
    oceanheat_idx = findall((in)(start_year:end_year), oceanheat_scenario[!,:Year])
    update_param!(brick, :thermal_expansion, :ocean_heat_interior, oceanheat_scenario[oceanheat_idx, :"MAP Ocean Heat"])

    # ----- Landwater Storage ----- #

    update_param!(brick, :landwater_storage, :lws₀, 0.0)
    update_param!(brick, :landwater_storage, :first_projection_year, 2018)
    update_param!(brick, :landwater_storage, :lws_random_sample, rand(Normal(0.0003, 0.00018), length(start_year:end_year)))

    # ----- Set Parameters With Common Values Across Components ----- #

    add_shared_param!(brick, :model_seawater_freeze, -1.8)
    connect_param!(brick, :antarctic_icesheet, :seawater_freeze, :model_seawater_freeze)
    connect_param!(brick, :antarctic_ocean, :seawater_freeze, :model_seawater_freeze)

    temperature_idx = findall((in)(start_year:end_year), temperature_scenario[!,:Year])

    add_shared_param!(brick, :model_global_surface_temperature,  temperature_scenario[temperature_idx,:"MAP Temperature"], dims = [:time])
    connect_param!(brick, :antarctic_icesheet, :global_surface_temperature, :model_global_surface_temperature)
    connect_param!(brick, :antarctic_ocean, :global_surface_temperature, :model_global_surface_temperature)
    connect_param!(brick, :glaciers_small_icecaps, :global_surface_temperature, :model_global_surface_temperature)
    connect_param!(brick, :greenland_icesheet, :global_surface_temperature, :model_global_surface_temperature)

    #-----------------------------------------#
    #----- Create Component Connections ----- #
    #-----------------------------------------#

    # Set parameter connections (:component => :parameter).
    connect_param!(brick, :global_sea_level => :slr_glaciers_small_ice_caps, :glaciers_small_icecaps => :gsic_sea_level)
    connect_param!(brick, :global_sea_level => :slr_greeland_icesheet,       :greenland_icesheet     => :greenland_sea_level)
    connect_param!(brick, :global_sea_level => :slr_antartic_icesheet,       :antarctic_icesheet     => :ais_sea_level)
    connect_param!(brick, :global_sea_level => :slr_thermal_expansion,       :thermal_expansion      => :te_sea_level)
    connect_param!(brick, :global_sea_level => :slr_landwater_storage,       :landwater_storage      => :lws_sea_level)

    connect_param!(brick, :antarctic_icesheet => :antarctic_ocean_temperature, :antarctic_ocean  => :anto_temperature)
    connect_param!(brick, :antarctic_icesheet => :global_sea_level,            :global_sea_level => :sea_level_rise)

    # Return BRICK model.
    return brick
end




"""
    construct_run_brick(calibration_start_year::Int, calibration_end_year::Int)

Create a function to run the BRICK model over the historic period.
"""
function construct_run_brick(calibration_start_year::Int, calibration_end_year::Int)

    # Load an instance of DOECLIM+BRICK model.
    # WARNING: for general use, use `m = get_model!(...[arguments here]...)`  instead
    m = get_model(rcp_scenario="RCP85", start_year=calibration_start_year, end_year=calibration_end_year)

    # Get indices needed to normalize temperature anomalies relative to 1861-1880 mean (DOECLIM+BRICK starts in 1850 by default).
    temperature_norm_indices = findall((in)(1861:1880), 1850:calibration_end_year)

    # Get indices needed to normalize all sea level rise sources.
    sealevel_norm_indices_1961_1990 = findall((in)(1961:1990), 1850:calibration_end_year)
    sealevel_norm_indices_1992_2001 = findall((in)(1992:2001), 1850:calibration_end_year)

    # Given user settings, create a function to run BRICK and return model output used for calibration.
    function run_brick!(
        param::Array{Float64,1},
        modeled_glaciers::Vector{Float64},
        modeled_greenland::Vector{Float64},
        modeled_antarctic::Vector{Float64},
        modeled_thermal_expansion::Vector{Float64},
        modeled_gmsl::Vector{Float64})

        # Assign names to uncertain model and initial condition parameters for convenience.
        # Note: This assumes "param" is the full vector of uncertain parameters with the same ordering as in "create_log_posterior_brick.jl".
        thermal_s₀               = param[9]
        greenland_v₀             = param[10]
        glaciers_v₀              = param[11]
        glaciers_s₀              = param[12]
        antarctic_s₀             = param[13]
        thermal_α                = param[14]
        greenland_a              = param[15]
        greenland_b              = param[16]
        greenland_α              = param[17]
        greenland_β              = param[18]
        glaciers_β₀              = param[19]
        glaciers_n               = param[20]
        anto_α                   = param[21]
        anto_β                   = param[22]
        antarctic_γ              = param[23]
        antarctic_α              = param[24]
        antarctic_μ              = param[25]
        antarctic_ν              = param[26]
        antarctic_precip₀        = param[27]
        antarctic_κ              = param[28]
        antarctic_flow₀          = param[29]
        antarctic_runoff_height₀ = param[30]
        antarctic_c              = param[31]
        antarctic_bedheight₀     = param[32]
        antarctic_slope          = param[33]
        antarctic_λ              = param[34]
        antarctic_temp_threshold = param[35]

        #----------------------------------------------------------
        # Set BRICK to use sampled parameter values.
        #----------------------------------------------------------

        # ----- Antarctic Ocean ----- #
        update_param!(m,  :antarctic_ocean, :anto_α, anto_α)
        update_param!(m,  :antarctic_ocean, :anto_β, anto_β)

        # ----- Antarctic Ice Sheet ----- #
        update_param!(m, :antarctic_icesheet, :ais_sea_level₀,             antarctic_s₀)
        update_param!(m, :antarctic_icesheet, :ais_bedheight₀,             antarctic_bedheight₀)
        update_param!(m, :antarctic_icesheet, :ais_slope,                  antarctic_slope)
        update_param!(m, :antarctic_icesheet, :ais_μ,                      antarctic_μ)
        update_param!(m, :antarctic_icesheet, :ais_runoffline_snowheight₀, antarctic_runoff_height₀)
        update_param!(m, :antarctic_icesheet, :ais_c,                      antarctic_c)
        update_param!(m, :antarctic_icesheet, :ais_precipitation₀,         antarctic_precip₀)
        update_param!(m, :antarctic_icesheet, :ais_κ,                      antarctic_κ)
        update_param!(m, :antarctic_icesheet, :ais_ν,                      antarctic_ν)
        update_param!(m, :antarctic_icesheet, :ais_iceflow₀,               antarctic_flow₀)
        update_param!(m, :antarctic_icesheet, :ais_γ,                      antarctic_γ)
        update_param!(m, :antarctic_icesheet, :ais_α,                      antarctic_α)
        update_param!(m, :antarctic_icesheet, :temperature_threshold,      antarctic_temp_threshold)
        update_param!(m, :antarctic_icesheet, :λ,                          antarctic_λ)

        # ----- Glaciers & Small Ice Caps ----- #
        update_param!(m, :glaciers_small_icecaps, :gsic_β₀, glaciers_β₀)
        update_param!(m, :glaciers_small_icecaps, :gsic_v₀, glaciers_v₀)
        update_param!(m, :glaciers_small_icecaps, :gsic_s₀, glaciers_s₀)
        update_param!(m, :glaciers_small_icecaps, :gsic_n,  glaciers_n)

        # ----- Greenland Ice Sheet ----- #
        update_param!(m, :greenland_icesheet, :greenland_a,  greenland_a)
        update_param!(m, :greenland_icesheet, :greenland_b,  greenland_b)
        update_param!(m, :greenland_icesheet, :greenland_α,  greenland_α)
        update_param!(m, :greenland_icesheet, :greenland_β,  greenland_β)
        update_param!(m, :greenland_icesheet, :greenland_v₀, greenland_v₀)

        # ----- Thermal Expansion ----- #
        update_param!(m, :thermal_expansion, :te_α,  thermal_α)
        update_param!(m, :thermal_expansion, :te_s₀, thermal_s₀)

        # Run model.
        run(m)

        #----------------------------------------------------------
        # Calculate model output being compared to observations.
        #----------------------------------------------------------

        # Glaciers and small ice caps (normalized relative to 1961-1990 mean).
        modeled_glaciers[:] = m[:glaciers_small_icecaps, :gsic_sea_level] .- mean(m[:glaciers_small_icecaps, :gsic_sea_level][sealevel_norm_indices_1961_1990])

        # Greenland ice sheet (normalized relative to 1992-2001 ten year period to work with pooled data that includes IMBIE observations).
        modeled_greenland[:] = m[:greenland_icesheet, :greenland_sea_level] .- mean(m[:greenland_icesheet, :greenland_sea_level][sealevel_norm_indices_1961_1990])

        # Antarctic ice sheet (normalized relative to 1992-2001 ten year period to work with IMBIE data).
        modeled_antarctic[:] = m[:antarctic_icesheet, :ais_sea_level] .- mean(m[:antarctic_icesheet, :ais_sea_level][sealevel_norm_indices_1992_2001])

        # Sea level contribution from thermal expansion (calibrating to observed trends, so do not need to normalize).
        modeled_thermal_expansion[:] = m[:thermal_expansion, :te_sea_level]

		# Global mean sea level rise (normalize realtive to 1961-1990 mean).
		modeled_gmsl[:] = m[:global_sea_level, :sea_level_rise] .- mean(m[:global_sea_level, :sea_level_rise][sealevel_norm_indices_1961_1990])

        # Return results.
        return
    end

    # Return run model function.
    return run_brick!
end









"""
    construct_brick_log_posterior(f_run_model!; model_start_year::Int=1850, calibration_end_year::Int=2017, joint_antarctic_prior::Bool=false)

Calculate log posterior for brick.

Description: This creates a function that calculates the log-posterior probability of the uncertain model, initial
             condition, and statistical process parameters.

Function Arguments:

    f_run_model           = A function that runs the specific climate model version and returns the output being calibrated to observations.
    model_start_year      = First year to run the model (not necessarily first year of the calibration if model initializes earlier).
    end_year              = The final year to run the model calibration (defaults to 2017).
    joint_antarctic_prior = TRUE/FALSE check for whether to use a joint normal prior distribution (TRUE = option 1 described
                            above) or fitted marginal kernel density estimates (FLASE = option 2 described above).
"""
function construct_brick_log_posterior(f_run_model!; model_start_year::Int=1850, calibration_end_year::Int=2017, joint_antarctic_prior::Bool=false)

   # Create a vector of calibration years and calculate total number of years to run model.
    calibration_years = collect(model_start_year:calibration_end_year)
    n = length(calibration_years)

    # Get log-prior function.
    brick_log_prior = construct_brick_log_prior(joint_antarctic_prior)

    # Load calibration data/observations.
    calibration_data, obs_antarctic_trends, obs_thermal_trends = MimiBRICK.load_calibration_data(model_start_year, calibration_end_year, last_sea_level_norm_year=1990)

    # Calculate indices for each year that has an observation in calibration data sets.
    indices_glaciers_data      = findall(x-> !ismissing(x), calibration_data.glaciers_obs)
    indices_greenland_data     = findall(x-> !ismissing(x), calibration_data.merged_greenland_obs) # Use merged Greenland data.
    indices_antarctic_data     = findall(x-> !ismissing(x), calibration_data.antarctic_imbie_obs)
    indices_gmsl_data          = findall(x-> !ismissing(x), calibration_data.gmsl_obs)

    # Allocate arrays to store data-model residuals.
    glaciers_residual    = zeros(length(indices_glaciers_data))
    greenland_residual   = zeros(length(indices_greenland_data))
    antarctic_residual   = zeros(length(indices_antarctic_data))
    gmsl_residual        = zeros(length(indices_gmsl_data))

    # Allocate vectors to store model output being calibrated to the observations.
    modeled_glaciers          = zeros(n)
    modeled_greenland         = zeros(n)
    modeled_antarctic         = zeros(n)
    modeled_thermal_expansion = zeros(n)
    modeled_thermal_trend     = zeros(size(obs_thermal_trends, 1))
    modeled_gmsl              = zeros(n)

    # Allocate vectors to store log-likelihoods for individual thermal trends for convenience (assumes iid error structure).
    individual_llik_thermal_trend = zeros(size(obs_thermal_trends, 1))

    #---------------------------------------------------------------------------------------------------------------------------------------
    # Create a function to calculate the log-likelihood for the observations, assuming residual independence across calibration data sets.
    #---------------------------------------------------------------------------------------------------------------------------------------

    function brick_log_likelihood(p::Array{Float64,1})

        # Assign names to uncertain statistical process parameters used in log-likelihood calculations.
        σ_glaciers         = p[1]
        σ_greenland        = p[2]
        σ_antarctic        = p[3]
        σ_gmsl             = p[4]
        ρ_glaciers         = p[5]
        ρ_greenland        = p[6]
        ρ_antarctic        = p[7]
        ρ_gmsl             = p[8]

        # Run an instance of BRICK with sampled parameter set and return model output being compared to observations.
        f_run_model!(p, modeled_glaciers, modeled_greenland, modeled_antarctic, modeled_thermal_expansion, modeled_gmsl)

        #-----------------------------------------------------------------------
        # Glaciers and Small Ice Caps Log-Likelihood
        #-----------------------------------------------------------------------

        llik_glaciers = 0.0

        # Calculate glaciers and small ice caps residuals.
        for (i, index)=enumerate(indices_glaciers_data)
            glaciers_residual[i] = calibration_data[index, :glaciers_obs] - modeled_glaciers[index]
        end

        # Calculate sea level contribution from glaciers and small ice caps log-likelihood.
        llik_glaciers = hetero_logl_ar1(glaciers_residual, σ_glaciers, ρ_glaciers, calibration_data[indices_glaciers_data, :glaciers_sigma])

        #-------------------------------------------------------------------------------
        # Greenland Ice Sheet Merged Data (normalized to 1992_2001 mean) Log-Likelihood
        #-------------------------------------------------------------------------------

        llik_greenland = 0.0

        # Calculate greenland ice sheet residuals.
        for (i, index)=enumerate(indices_greenland_data)
            greenland_residual[i] = calibration_data[index, :merged_greenland_obs] - modeled_greenland[index]
        end

        # Calculate sea level contribution from Greenland ice sheet log-likelihood.
        llik_greenland = hetero_logl_ar1(greenland_residual, σ_greenland, ρ_greenland, calibration_data[indices_greenland_data, :merged_greenland_sigma])

        #------------------------------------------------------------------------------------
        # AIS (Antarctic Ice Sheet) IMBIE Data (normalized to 1992_2001 mean) Log-Likelihood
        #------------------------------------------------------------------------------------

        llik_antarctic = 0.0

        # Calculate Antarctic ice sheet residuals.
        for (i, index)=enumerate(indices_antarctic_data)
            antarctic_residual[i] = calibration_data[index, :antarctic_imbie_obs] - modeled_antarctic[index]
        end

        # Calculate sea level contribution from Antarctic ice sheet log-likelihood.
        llik_antarctic = hetero_logl_ar1(antarctic_residual, σ_antarctic, ρ_antarctic, calibration_data[indices_antarctic_data, :antarctic_imbie_sigma])

        #-----------------------------------------------------------------------
        # Thermal Expansion Trends for 1971-2009 & 1993-2009
        #-----------------------------------------------------------------------
        llik_thermal_trend = 0.0

        # Add a check for whether or not the calibration period covers the thermal trend period (some sensitivity tests will not), otherwise just return 0.0.
        if calibration_end_year >= 2009

            # Calculate the AIS trends (in milimeters) from the annual modeled output.
            modeled_thermal_trend[:] = calculate_trends(modeled_thermal_expansion, obs_thermal_trends, model_start_year, calibration_end_year)

            # Calculate thermal expansion trend residuals.
            for i = 1:length(modeled_thermal_trend)
                thermal_trend_residual = modeled_thermal_trend[i] - obs_thermal_trends.Trend[i]
                # Calculate σ for observed trends based on IPCC 90% trend window values.
                obs_trend_err = 0.5 * (obs_thermal_trends.Upper_90_Percent[i] - obs_thermal_trends.Lower_90_Percent[i])
                # Calculate sea level contribution from thermal expansion log-likelihood.
                individual_llik_thermal_trend[i] = logpdf(Normal(0.0, obs_trend_err), thermal_trend_residual)
            end

            # Calculate total log-likelihood of thermal expansion sea level trend as sum of individual log likelihoods.
            llik_thermal_trend = sum(individual_llik_thermal_trend)
        end

        #---------------------------------------------------------------------------
        # Global Mean Sea Level Rise (normalized to 1961-1990 mean) Log-Likelihood.
        #---------------------------------------------------------------------------

        llik_gmsl = 0.0

        # Calculate global mean sea level residuals.
        for (i, index)=enumerate(indices_gmsl_data)
            gmsl_residual[i] = calibration_data[index, :gmsl_obs] - modeled_gmsl[index]
        end

        # Calculate global mean sea level log-likelihood.
        llik_gmsl = hetero_logl_ar1(gmsl_residual, σ_gmsl, ρ_gmsl, calibration_data[indices_gmsl_data,:gmsl_sigma])

        #-----------------------------------------------------------------------
        # Total Log-Likelihood
        #-----------------------------------------------------------------------

        # Calculate the total log-likelihood (assuming residual independence across data sets).
        llik = llik_glaciers + llik_greenland + llik_antarctic + llik_thermal_trend + llik_gmsl

        return llik
    end

    #---------------------------------------------------------------------------------------------------------------
    # Create a function to calculate the log-posterior of uncertain parameters 'p' (posterior ∝ likelihood * prior)
    #---------------------------------------------------------------------------------------------------------------

    function brick_log_posterior(p)

        # Calculate log-prior
        log_prior = brick_log_prior(p)

        # In case a parameter sample leads to non-physical model outcomes, return -Inf rather than erroring out.
        try
            log_post = isfinite(log_prior) ? brick_log_likelihood(p) + log_prior : -Inf
        catch
            log_post = - Inf
        end
    end

    # Return log posterior function given user specifications.
    return brick_log_posterior
end









run_mymodel! = construct_run_brick(calibration_start_year, calibration_end_year)
log_posterior_mymodel = construct_brick_log_posterior(run_mymodel!, model_start_year=calibration_start_year, calibration_end_year=calibration_end_year, joint_antarctic_prior=false)


# Carry out Bayesian calibration using robust adaptive metropolis MCMC algorithm.
Random.seed!(42) # for reproducibility
@time chain_raw, accept_rate, cov_matrix, log_post = RAM_sample(log_posterior_mymodel, initial_parameters, 
                                                     initial_covariance_matrix, Int(total_chain_length), opt_α=0.234, output_log_probability_x=true)