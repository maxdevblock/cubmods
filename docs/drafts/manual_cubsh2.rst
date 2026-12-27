.. DRAFT, NOT PART OF THE BUILT DOCUMENTATION (docs/drafts is outside docs/source).
.. To publish: insert the "CUBSH2 family" section below into docs/source/manual.rst,
.. just before the "CUSH family" section, and move the images from docs/drafts/img
.. to docs/source/img. The last part (MULTICUB) goes at the end of the MULTICUB section.
.. Code and outputs come from tests/cubsh2.py, tests/cubsh2ywxu.py and tests/multicubsh2.py.
.. After renaming the modules (no leading underscore) no change is needed here:
.. the examples use only cubmods.gem and cubmods.multicub.

CUBSH2 family
=============

Family of the class CUB with two shelter choices: a CUBSH model
(see `CUBSH family <#cubsh-family>`__) with a second shelter category.

.. TODO: add the references of the CUBSH2 paper once published

A CUBSH2 model is specified with ``model="cub"`` (the default value) and a list
of two shelter choices ``sh=[c1, c2]``. The *formula* has four components, for
:math:`\pi`, :math:`\xi`, :math:`\delta` and :math:`\zeta` respectively.

.. _cubsh2-without-covariates:

Without covariates
------------------

`Reference guide <cubmods.html#cubsh20000-module>`__

A model of the CUB family with two shelter choices :math:`c_1 \neq c_2`
for responses with :math:`m > 5` ordinal categories, without covariates, is specified as

.. math::
    \Pr(R=r|\boldsymbol{\theta}) = \delta \left[ \zeta D_r^{(c_1)} + (1-\zeta) D_r^{(c_2)} \right]
    + (1-\delta)\left(\pi b_r(\xi) + \frac{1-\pi}{m} \right)
    ,\; r=1,2,\ldots,m

where :math:`\pi` and :math:`\xi` are the parameters for respectively the *uncertainty* and the
*feeling* components, :math:`\delta` is the overall weight of the two shelter effects
and :math:`\zeta` is the share of :math:`\delta` of the first shelter choice :math:`c_1`.

The alternative parametrization used for inference is

.. math::
    \Pr(R=r|\boldsymbol{\theta}) = \pi_1 b_r(\xi) + \pi_2 /m + \pi_3 D_r^{(c_1)} + \pi_4 D_r^{(c_2)}

where :math:`\pi_4 = 1-\pi_1-\pi_2-\pi_3` and

.. math::
    \left\{
    \begin{array}{l}
        \pi_1 = (1-\delta)\pi
        \\
        \pi_2 = (1-\delta)(1-\pi)
        \\
        \pi_3 = \delta\zeta
        \\
        \pi_4 = \delta(1-\zeta)
    \end{array}
    \right.

In the next example, we'll draw an ordinal response
and then estimate the parameters given the sample.

.. code-block:: python
    :caption: Script
    :linenos:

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

.. code-block:: none

                component parameter  value
    0            Binomial       pi1  0.525
    1             Uniform       pi2  0.225
    2         1st Shelter       pi3  0.100
    3             Feeling        xi  0.300
    4         Uncertainty       *pi  0.700
    5     Shelter effects    *delta  0.250
    6  1st Shelter Choice     *zeta  0.400

Notice that:

- since ``"cub"`` is default value of the *kwarg* ``model``, we do not need to specify it

- the two shelter choices are passed as a list to the *kwarg* ``sh``

- we'll pass to ``estimate`` *kwarg* values taken from the object ``drawn``

The method ``.plot()`` (of the ``fit`` object) shows the observed and estimated
distributions, the estimate of :math:`(1-\pi, 1-\xi)` in the parameter space
together with the estimates of the nested CUB model and of the two CUBSH models
(one for each shelter choice), and the same panel magnified.
With ``confell=True`` the confidence ellipse of :math:`(\pi, \xi)` is drawn too;
it is computed from the :math:`(\pi, \xi)` block of the information matrix,
with :math:`\delta` and :math:`\zeta` treated as known (see ``varcov_pixi()``).

.. code-block:: python
    :caption: Script
    :linenos:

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

.. code-block:: none

    warnings.warn("No m given, max(ordinal) has been taken")
    =======================================================================
    =====>>> CUBSH2 model <<<===== ML-estimates
    =======================================================================
    m=7  Shelter=[1, 7]  Size=1000  Iterations=47  Maxiter=1000  Tol=1E-04
    -----------------------------------------------------------------------
    Alternative parametrization
           Estimates  StdErr    Wald  p-value
    pi1        0.504  0.0347  14.513   0.0000
    pi2        0.243  0.0451   5.396   0.0000
    pi3        0.094  0.0127   7.378   0.0000
    xi         0.308  0.0152  20.196   0.0000
    (pi4)      0.159  0.0182   8.733   0.0000
    -----------------------------------------------------------------------
    Uncertainty
           Estimates  StdErr    Wald  p-value
    pi         0.675  0.0542  12.450   0.0000
    -----------------------------------------------------------------------
    Feeling
           Estimates  StdErr    Wald  p-value
    xi         0.308  0.0152  20.196   0.0000
    -----------------------------------------------------------------------
    Shelter effects
           Estimates  StdErr    Wald  p-value
    delta      0.253  0.0236  10.722   0.0000
    -----------------------------------------------------------------------
    1st Shelter Choice
           Estimates  StdErr    Wald  p-value
    zeta       0.371  0.0385   9.633   0.0000
    =======================================================================
    Dissimilarity = 0.0229
    Loglik(sat)   = -1815.082
    Loglik(MOD)   = -1817.826
    Loglik(uni)   = -1945.910
    Mean-loglik   = -1.818
    Deviance      = 5.487
    -----------------------------------------------------------------------
    AIC = 3643.65
    BIC = 3663.28
    =======================================================================
    Elapsed time=0.06986 seconds =====>>> Sun Dec 27 14:16:39 2026
    =======================================================================

.. image:: /img/cubsh2mle.png
    :alt: CUBSH2 MLE

.. _cubsh2-with-covariates:

With covariates
---------------

`Reference guide <cubmods.html#cubsh2ywxu-module>`__

.. math::
    \Pr(R_i=r|\pmb\theta, \pmb y_i, \pmb w_i, \pmb x_i, \pmb u_i) =
    \delta_i \left[ \zeta_i D_r^{(c_1)} + (1-\zeta_i) D_r^{(c_2)} \right]
    + (1-\delta_i)\left(\pi_i b_r(\xi_i) + \frac{1-\pi_i}{m} \right)
    ,\; r=1,2,\ldots,m

.. math::
    \left\{
    \begin{array}{l}
        \pi_i = \dfrac{1}{1+\exp\{-\pmb y_i \pmb \beta\}}
        \\
        \xi_i = \dfrac{1}{1+\exp\{-\pmb w_i \pmb \gamma\}}
        \\
        \delta_i = \dfrac{1}{1+\exp\{-\pmb x_i \pmb \omega\}}
        \\
        \zeta_i = \dfrac{1}{1+\exp\{-\pmb u_i \pmb \psi\}}
    \end{array}
    \right.

Only the model with covariates for all components has been
currently defined and implemented.

Nevertheless, thanks to the symbol ``1`` provided by the
*formula*, we can specify a different combination
of covariates.

For example, we'll specify a CUBSH2 model with covariates for uncertainty and
for the shelter effect only. As for the CUBSH model, we'll use the function
``logit`` to have better 'control' of the parameters values,
because :math:`\gamma_0 = \mathrm{logit}(\xi)` and similarly for :math:`\zeta`.

.. code-block:: python
    :caption: Script
    :linenos:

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

.. code-block:: none

    warnings.warn("No m given, max(ordinal) has been taken")
    =======================================================================
    =====>>> CUBSH2(YWXU) model <<<===== ML-estimates
    =======================================================================
    m=7  Shelter=[1, 7]  Size=2000  Iterations=66  Maxiter=1000  Tol=1E-04
    -----------------------------------------------------------------------
    Uncertainty (beta)
              Estimates  StdErr     Wald  p-value
    constant      1.766  0.3849    4.589   0.0000
    W1           -0.241  0.0588   -4.104   0.0000
    -----------------------------------------------------------------------
    Feeling (gamma)
              Estimates  StdErr     Wald  p-value
    constant     -0.799  0.0536  -14.896   0.0000
    -----------------------------------------------------------------------
    Shelter effect (omega)
              Estimates  StdErr     Wald  p-value
    constant     -1.685  0.1609  -10.475   0.0000
    X1            1.032  0.1645    6.275   0.0000
    -----------------------------------------------------------------------
    1st shelter choice (psi)
              Estimates  StdErr     Wald  p-value
    constant     -0.426  0.1146   -3.719   0.0002
    =======================================================================
    Dissimilarity = 0.0081
    Loglik(MOD)   = -3642.579
    Loglik(uni)   = -3891.820
    Mean-loglik   = -1.821
    -----------------------------------------------------------------------
    AIC = 7297.16
    BIC = 7330.76
    =======================================================================
    Elapsed time=4.21331 seconds =====>>> Sun Dec 27 14:16:42 2026
    =======================================================================

.. image:: /img/cubsh2ywxumle.png
    :alt: CUBSH2 YWXU MLE

To get the estimated values of :math:`\hat\xi` and :math:`\hat\zeta`
we can use the function ``expit`` because :math:`\hat\xi = \mathrm{expit}(\hat\gamma_0)`
and similarly for :math:`\hat\zeta`. Then, as for the CUBSH model, we can use the delta-method
to compute the standard errors of both :math:`\hat\xi` and :math:`\hat\zeta`.

.. code-block:: python
    :caption: Script
    :linenos:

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

.. code-block:: none

         estimates  stderr
    xi      0.3102  0.0116
    zeta    0.3950  0.0277

which are close to the values used to draw the sample (:math:`\xi=0.3`, :math:`\zeta=0.4`).

.. ----------------------------------------------------------------------
.. MULTICUB: to be added at the end of the MULTICUB section
.. ----------------------------------------------------------------------

For CUBSH2 models, ``shs`` is a 2D list of shelter pairs: one pair for each
sample, or a single pair (as below) used for all the samples.

.. code-block:: python
    :caption: Script
    :linenos:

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

.. image:: /img/multicubsh2.png
    :alt: MULTICUBSH2
