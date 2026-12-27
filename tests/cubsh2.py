import sys                                   # module search path
sys.path.append("..")                        # use the local cubmods package

# import libraries
import matplotlib.pyplot as plt              # plots
from cubmods.gem import draw, estimate       # GeM functions

# draw a sample
drawn = draw(                                # random sample from a CUBSH2 model
    formula="ord ~ 0 | 0 | 0 | 0",           # ordinal variable, no covariates (four components)
    m=7, sh=[1, 7],                          # categories and the two shelter choices
    pi=.7, xi=.3, delta=.25, zeta=.4,        # uncertainty, feeling, shelter weight, share of the 1st shelter
    n=1000, seed=7)                          # sample size and seed

print(drawn.as_dataframe())                  # parameters of the drawn sample

# inferential method on drawn sample
fit = estimate(                              # EM estimation of the CUBSH2 model
    df=drawn.df, sh=drawn.sh,                # data frame and the two shelter choices
    formula=drawn.formula,                   # formula of the sample
    ass_pars={                               # assumed (true) parameters, shown in the plot
        "pi1": drawn.pars[0],                # weight of the shifted Binomial
        "pi2": drawn.pars[1],                # weight of the discrete Uniform
        "pi3": drawn.pars[2],                # weight of the 1st shelter choice
        "xi": drawn.pars[3],                 # feeling parameter
    }
)
# print the summary of MLE
print(fit.summary())                         # estimates, standard errors and fit statistics
# show the plot of MLE
fit.plot(confell=True)                       # observed vs fitted, parameter space with confidence ellipse
plt.show()                                   # display the figure
