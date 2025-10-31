import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
import pymc as pm
import pytensor
import pytensor.tensor as pt
import tensorflow as tf
pytensor.config.mode == 'NUMBA'
print(f"Running on PyMC v{pm.__version__}")

# %config InlineBackend.figure_format = 'retina'
# Initialize random number generator
RANDOM_SEED = 8927
rng = np.random.default_rng(RANDOM_SEED)
az.style.use("arviz-darkgrid")

# load and plot the data 
hay_frame = pd.read_csv("../../data/hay_sealevel_data_cleaned.csv")

#normalize the data to 1950-1981
hay_levels_mean = np.mean(hay_frame[(hay_frame["years"] >= 1950) & (hay_frame["years"] <= 1981)]["levels"])
hay_temps_mean = np.mean(hay_frame[(hay_frame["years"] >= 1950) & (hay_frame["years"] <= 1981)]["temps"])
hay_frame["levels"] -= hay_levels_mean
hay_frame["temps"] -= hay_temps_mean

hay_levels = hay_frame["levels"]

plt.plot(hay_levels)

hay_frame.head()

def rahmstorf(frame, alpha = None, s0 = None, t_eq = None, sigma = None, rho0 = None, n = None, noise = False):


    s_levels = np.zeros(shape = n, dtype = type(s0))
    s_levels[0] = s0
    
    for t in range(n-1):
        s_levels[t+1] = s_levels[t] + alpha*(frame["temps"][t] - t_eq)
        

    if (noise):
        # add AR1 noise 
        sigma_ar1_2 = math.sqrt((sigma**2)*(1 - rho0**2))
        noise = np.zeros(shape = n, dtype = type(s0))
        # initial value
        noise[0] = np.random.normal(mu = 0, sigma = sigma_ar1_2 / (1 - rho0**2), size = 1)

        for i in range(1,n-1):
            noise[i] = np.random.normal(mu = 0, sigma = sigma_ar1_2, size = 1)
        
        s_levels += noise
    
    part1 = (math.sqrt((sigma**2)*(1 - rho0**2))) / (1 - rho0**2)
    part2 = np.power(rho0, abs(np.arange(1, n+1).reshape(-1, 1) - np.arange(1, n+1)))

    cov_matrix = (part1 * part2) + np.diag(np.power(frame["stds"], 2))

    return s_levels, cov_matrix  


# 1. pick set of parameters: alpha, rho0, s0, sigma, Teq
alpha_exact = 2.5
t_eq_exact  = -1.5
rho0_exact  = 0.60
sigma_exact = 10.0
s0_exact = -100.0

# 2. make the covariance matrix using those stat. parameters, sample residuals
n = hay_frame.shape[0]
part1_exact = (math.sqrt((sigma_exact**2)*(1 - rho0_exact**2))) / (1 - rho0_exact**2)
part2_exact = np.power(rho0_exact, abs(np.arange(1, n+1).reshape(-1, 1) - np.arange(1, n+1)))

cov_matrix_hay_exact = (part1_exact * part2_exact) + np.diag(np.power(hay_frame["stds"], 2))

cov_matrix_hay_exact += 0.00001*np.identity(cov_matrix_hay_exact.shape[0])
cov_matrix_hay_exact = (1/2)*(cov_matrix_hay_exact + cov_matrix_hay_exact.T)

residuals = np.random.multivariate_normal(mean=np.zeros(n), cov=cov_matrix_hay_exact, size=1)


# 3. run the Rahmstorf model using alpha, s0, Teq
levels, dump = rahmstorf(hay_frame, alpha = alpha_exact, s0 = s0_exact, t_eq = t_eq_exact, sigma = sigma_exact, rho0 = rho0_exact, n = n, noise = False)

# 4. add those residuals to the model output to generate 2 synthetic data sets (Church first bunch, second bunch is Hay)\
synth_levels = levels + residuals


plt.plot(synth_levels[0])

hay_stds_diag = np.diag(np.power(hay_frame["stds"], 2))
temps = hay_frame["temps"]




with pm.Model() as model:
    alpha = pm.Normal("alpha", mu=2.5, sigma=0.5)
    t_eq  = pm.Normal("t_eq", mu=-1.5, sigma=0.5)
    s0    = pm.Normal("s0", mu=100, sigma=20)
    rho0  = pm.TruncatedNormal("rho0", mu=0.5, sigma=0.3, lower=-1, upper=1)
    sigma = pm.TruncatedNormal("sigma", mu=8, sigma=3, lower=0, upper=15)

    sea_levels = np.empty(shape=n, dtype = type(s0))
    sea_levels[0] = s0

    for i in range(n-1):
        sea_levels[i+1] = sea_levels[i] + alpha*(temps[i] - t_eq)
    
    part1 = (pt.sqrt((sigma**2)*(1 - rho0**2))) / (1 - rho0**2)
    part2 = np.power(rho0, abs(np.arange(1, n+1).reshape(-1, 1) - np.arange(1, n+1)))

    cov_matrix_hay = (part1 * part2) + hay_stds_diag

    cov_matrix_hay += 0.00001*np.identity(cov_matrix_hay.shape[0])
    cov_matrix_hay = (1/2)*(cov_matrix_hay + cov_matrix_hay.T)

    # transformed_mu = tf.convert_to_tensor(sea_levels)
    # transformed_cov = tf.convert_to_tensor(cov_matrix_hay)
    # observations = tf.convert_to_tensor(synth_levels).values
    # levels = pm.MvNormal("sea_levels", \
    #                      mu = transformed_mu, \
    #                      cov = transformed_cov, \
    #                      observed = observations)
    levels = pm.MvNormal(name = "sea_levels", \
                         mu = sea_levels, \
                         cov = cov_matrix_hay, \
                         observed = synth_levels)
    # residuals = np.random.multivariate_normal(mean=np.zeros(n), cov=cov_matrix_hay, size=1)
    # scores = pm.Normal("scores", beta0 + pt.dot(X.values, beta), sigma, observed=y.values)