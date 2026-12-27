import sys                                   # module search path
sys.path.append("..")                        # use the local cubmods package

import pandas as pd                          # data frames
import matplotlib.pyplot as plt              # plots
from cubmods.gem import draw                 # random samples
from cubmods.multicub import multi           # joint plot of estimated models

# draw random samples with two shelter choices, c1=1 and c2=9
df = pd.DataFrame()                          # one column for each sample
for i, (pi, xi, delta, zeta) in enumerate(   # parameters of each sample
    zip([.9, .7, .5], [.3, .5, .7], [.2, .3, .15], [.5, .3, .7])
    ):
    drawn = draw(                            # CUBSH2 sample (sh is a pair)
        formula="ord ~ 0 | 0 | 0 | 0",
        m=9, model="cub", sh=[1, 9], n=1000,
        pi=pi, xi=xi, delta=delta, zeta=zeta,
        seed=1976
    )
    df[f"ord{i+1}"] = drawn.rv               # add the sample to the data frame

# MULTI-CUBSH2: a 2D list of shelter pairs (one pair, the same for all samples)
multi(
    ords=df, ms=9, model="cub", shs=[[1, 9]],
    pos=[2, 6, 2]                            # positions of the labels (see pos_kwargs)
)
plt.show()                                   # display the figure
