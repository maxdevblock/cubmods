import sys                                   # module search path
sys.path.append("..")                        # use the local cubmods package

# import libraries
import numpy as np                           # arrays and random numbers
import pandas as pd                          # data frames
import matplotlib.pyplot as plt              # plots
from cubmods.general import expit, logit     # logistic function and its inverse
from cubmods.gem import draw, estimate       # GeM functions

# Draw a random sample
n = 2000                                     # sample size
np.random.seed(1)                            # seed for the covariates
df = pd.DataFrame({                          # data frame of the covariates
    "W1": np.random.randint(1, 10, n),       # quantitative covariate for the uncertainty
    "X1": np.random.binomial(1, .5, n),      # binary covariate for the shelter effect
})
drawn = draw(                                # random sample from a CUBSH2 model with covariates
    formula="ord ~ W1 | 1 | X1 | 1",         # covariates for pi and delta, constant only for xi and zeta
    df=df,                                   # data frame of the covariates
    m=7, sh=[1, 7],                          # categories and the two shelter choices
    beta=[logit(.8), -.2],                   # uncertainty: constant and W1
    gamma=[logit(.3)],                       # feeling: constant only
    omega=[logit(.15), 1.],                  # shelter effect: constant and X1
    psi=[logit(.4)],                         # 1st shelter choice: constant only
    seed=1,                                  # seed of the draw
)

# MLE estimation
fit = estimate(                              # EM estimation of the CUBSH2 model with covariates
    formula="ord ~ W1 | 1 | X1 | 1",         # same formula used to draw the sample
    df=drawn.df, sh=[1, 7],                  # data frame and the two shelter choices
    ass_pars={                               # assumed (true) coefficients
        "beta": [logit(.8), -.2],
        "gamma": [logit(.3)],
        "omega": [logit(.15), 1.],
        "psi": [logit(.4)],
    }
)
# Print MLE summary
print(fit.summary())                         # estimates, standard errors and fit statistics
# plot the results
fit.plot()                                   # observed vs average fitted distribution
plt.show()                                   # display the figure

# feeling and share of the 1st shelter choice from the constant terms
est_xi = expit(fit.estimates[2])             # xi = expit(gamma_0)
est_ze = expit(fit.estimates[5])             # zeta = expit(psi_0)
est_xi_se = expit(fit.estimates[2]+fit.stderrs[2]) - est_xi  # standard error of xi
est_ze_se = expit(fit.estimates[5]+fit.stderrs[5]) - est_ze  # standard error of zeta
print(                                       # estimates and standard errors
    "     estimates  stderr\n"
    f"xi      {est_xi:.4f}  {est_xi_se:.4f}"
    "\n"
    f"zeta    {est_ze:.4f}  {est_ze_se:.4f}"
)
