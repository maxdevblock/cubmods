# pylint: disable=locally-disabled, multiple-statements, fixme, line-too-long, invalid-name, too-many-arguments, too-many-locals, too-many-statements, trailing-whitespace, invalid-unary-operand-type
r"""
.. _cubsh2ywxu-module:

CUB models in Python.
Module for CUBSH2 (Combination of Uniform
and Binomial with two Shelter Choices) with covariates.

Description:
============
    This module contains methods and classes
    for CUBSH2_YWXU model family.

Manual, Examples and References:
================================
    - `Models manual <manual.html#cubsh2-with-covariates>`__

List of TODOs:
==============
  - ...

Credits
==============
    :Author:      Massimo Pierini
    :Date:        2024-26
    :Credits:     Domenico Piccolo, Rosaria Simone
    :Contacts:    cub@maxpierini.it

Classes and Functions
=====================
"""

import datetime as dt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import scipy.stats as sps
import matplotlib.pyplot as plt
from .cub import (
    init_theta as inipixi
)
from .cub_0w import (
    init_gamma, bitgamma
)
from .general import (
    choices, freq, logis, colsof,
    addones, 
    #hadprod, 
    aic, bic,
    #lsat, 
    luni, dissimilarity,
    InvalidCategoriesError,  # raised by draw() when m <= 5
    #lsatcov
)
#TODO: change to .cubsh2 when production
from ._cubsh2 import (
    pmf as pmf_cubsh2,
    pdz_to_p123
)
from .smry import CUBres, CUBsample

def pmf(m, sh1, sh2, beta, gamma, omega,
    psi, Y, W, X, U):
    r"""Average probability distribution of a specified CUBSH2 model with covariates.

    :math:`\frac{1}{n} \sum_{i=1}^n \Pr(R_i=r|\pmb\theta; \pmb T_i),\; r=1 \ldots m`

    :math:`\pi_i=\mathrm{logit}^{-1}(\pmb y_i\pmb\beta)`, :math:`\xi_i=\mathrm{logit}^{-1}(\pmb w_i\pmb\gamma)`,
    :math:`\delta_i=\mathrm{logit}^{-1}(\pmb x_i\pmb\omega)` and :math:`\zeta_i=\mathrm{logit}^{-1}(\pmb u_i\pmb\psi)`,
    each covariate matrix with a column of ones for the intercept.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param beta: array :math:`\pmb \beta` of parameters for the uncertainty component :math:`\pi`, whose length equals
        ``Y.columns.size+1`` to include an intercept term in the model (first entry)
    :type beta: array of float
    :param gamma: array :math:`\pmb \gamma` of parameters for the feeling component :math:`\xi`, whose length equals
        ``W.columns.size+1`` to include an intercept term in the model (first entry)
    :type gamma: array of float
    :param omega: array :math:`\pmb \omega` of parameters for the shelter effect :math:`\delta`, whose length equals
        ``X.columns.size+1`` to include an intercept term in the model (first entry)
    :type omega: array of float
    :param psi: array :math:`\pmb \psi` of parameters for the first shelter choice :math:`\zeta`, whose length equals
        ``U.columns.size+1`` to include an intercept term in the model (first entry)
    :type psi: array of float
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :return: the average probability distribution
    :rtype: array
    """
    p = pmfi(m, sh1, sh2, beta, gamma, omega,
        psi, Y, W, X, U)
    pr = p.mean(axis=0)
    return pr

def pmfi(m, sh1, sh2, beta, gamma, omega,
    psi, Y, W, X, U):
    r"""Probability distribution for each subject of a specified CUBSH2 model with covariates.

    Auxiliary function of ``.draw()`` and ``.pmf()``.

    :math:`\Pr(R_i=r|\pmb\theta; \pmb T_i),\; i=1 \ldots n ,\; r=1 \ldots m`

    :math:`\pi_i=\mathrm{logit}^{-1}(\pmb y_i\pmb\beta)`, :math:`\xi_i=\mathrm{logit}^{-1}(\pmb w_i\pmb\gamma)`,
    :math:`\delta_i=\mathrm{logit}^{-1}(\pmb x_i\pmb\omega)` and :math:`\zeta_i=\mathrm{logit}^{-1}(\pmb u_i\pmb\psi)`,
    each covariate matrix with a column of ones for the intercept.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param beta: array :math:`\pmb \beta` of parameters for the uncertainty component :math:`\pi`, whose length equals
        ``Y.columns.size+1`` to include an intercept term in the model (first entry)
    :type beta: array of float
    :param gamma: array :math:`\pmb \gamma` of parameters for the feeling component :math:`\xi`, whose length equals
        ``W.columns.size+1`` to include an intercept term in the model (first entry)
    :type gamma: array of float
    :param omega: array :math:`\pmb \omega` of parameters for the shelter effect :math:`\delta`, whose length equals
        ``X.columns.size+1`` to include an intercept term in the model (first entry)
    :type omega: array of float
    :param psi: array :math:`\pmb \psi` of parameters for the first shelter choice :math:`\zeta`, whose length equals
        ``U.columns.size+1`` to include an intercept term in the model (first entry)
    :type psi: array of float
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :return: the probability distribution of each subject
    :rtype: numpy ndarray of shape (n, m)
    """
    pi = logis(Y, beta)
    xi = logis(W, gamma)
    delta = logis(X, omega)
    zeta = logis(U, psi)
    pi1, pi2, pi3 = pdz_to_p123(pi, delta, zeta)
    n = Y.shape[0]
    p = np.ndarray(shape=(n,m))
    for i in range(n):
        p[i,:] = pmf_cubsh2(
            m=m, sh1=sh1, sh2=sh2,
            pi1=pi1[i], pi2=pi2[i], pi3=pi3[i],
            xi=xi[i]
        )
    return p

def draw(m, n, sh1, sh2, beta, gamma, omega, psi,
    Y, W, X, U, df, formula, seed=None):
    r"""Draw a random sample from a CUBSH2 model with covariates.

    Each response :math:`R_i` is drawn from its own CUBSH2 distribution, with
    :math:`\pi_i`, :math:`\xi_i`, :math:`\delta_i` and :math:`\zeta_i` given by the
    logistic links of the covariates ``Y``, ``W``, ``X`` and ``U``. All draws come
    from a single ``numpy.random.Generator`` seeded with ``seed``.

    :param m: number of ordinal categories, greater than 5
    :type m: int
    :param n: number of ordinal responses (rows of the covariate matrices)
    :type n: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`, different from :math:`c_1`
    :type sh2: int
    :param beta: coefficients for the uncertainty parameter :math:`\pi` (intercept first)
    :type beta: array of float
    :param gamma: coefficients for the feeling parameter :math:`\xi` (intercept first)
    :type gamma: array of float
    :param omega: coefficients for the shelter weight :math:`\delta` (intercept first)
    :type omega: array of float
    :param psi: coefficients for the first shelter weight :math:`\zeta` (intercept first)
    :type psi: array of float
    :param Y: covariates for :math:`\pi`
    :type Y: DataFrame
    :param W: covariates for :math:`\xi`
    :type W: DataFrame
    :param X: covariates for :math:`\delta`
    :type X: DataFrame
    :param U: covariates for :math:`\zeta`
    :type U: DataFrame
    :param df: original DataFrame (the drawn sample is added as a column)
    :type df: DataFrame
    :param formula: the formula used
    :type formula: str
    :param seed: the seed to ensure reproducibility, defaults to None
    :type seed: int, optional
    :return: an instance of ``CUBsample`` with the drawn ordinal responses
    """
    if m <= 5:                                     # identifiability needs m > 5
        print("ERR: Number of ordered categories should be greater than 5")
        raise InvalidCategoriesError(m=m, model="cubsh2")
    if sh1 == sh2:                                 # two equal shelters give a CUBSH model
        raise ValueError("c1=c2: use cubsh_ywx instead")
    rng = np.random.default_rng(seed)              # one generator for all the draws
    theoric_i = pmfi(m=m, sh1=sh1, sh2=sh2,        # individual probabilities, n x m
        beta=beta, gamma=gamma, omega=omega, psi=psi,
        Y=Y, W=W, X=X, U=U)
    cum = theoric_i.cumsum(axis=1)                 # individual cumulative probabilities
    u = rng.random(n)                              # one uniform number per respondent
    rv = 1 + (u[:, None] > cum).sum(axis=1)        # inverse-CDF draw of each rating
    rv = np.minimum(rv, m)                         # guard against rounding at the last category
    f = freq(m=m, sample=rv)                       # observed frequencies
    theoric = theoric_i.mean(axis=0)               # average theoretical distribution
    diss = dissimilarity(f/n, theoric)             # dissimilarity sample vs model
    pars = np.concatenate((                        # assumed coefficients
        beta, gamma, omega, psi
    ))
    par_names = np.concatenate((                   # names of the coefficients
        ["constant"],
        Y.columns,
        ["constant"],
        W.columns,
        ["constant"],
        X.columns,
        ["constant"],
        U.columns,
    ))
    p_types = np.concatenate((                     # component of each coefficient
        ["Uncertainty"], [None for _ in Y.columns],
        ["Feeling"], [None for _ in W.columns],
        ["Shelter effects"], [None for _ in X.columns],
        ["1st Shelter Choice"], [None for _ in U.columns],
    ))
    sample = CUBsample(                            # sample object of the package
        model="CUBSH2(YWXU)",
        df=df, formula=formula,
        rv=rv.astype(int), m=m, sh=[sh1, sh2],
        pars=pars, par_names=par_names,
        p_types=p_types,                           # p_types was missing: TypeError
        seed=seed, diss=diss,
        theoric=theoric
    )
    return sample                                  # drawn sample

def init_theta(m, sample, p_y, p_x, p_u, W):
    r"""Preliminary estimators for CUBSH2 models with covariates.

    Computes preliminary parameter estimates of a CUBSH2 model with covariates for given ordinal
    responses. These preliminary estimators are used within the package code to start the E-M algorithm:
    the intercept of :math:`\pmb\beta` from the preliminary estimator of :math:`\pi` of a CUB model
    without covariates (the other coefficients set to 0), :math:`\pmb\gamma` by least squares of
    :math:`\log[(m+0.5-r_i)/(r_i-0.5)]` on the covariates :math:`\pmb w_i`, and all the coefficients
    of :math:`\pmb\omega` and :math:`\pmb\psi` set to 0.1.

    :param m: number of ordinal categories
    :type m: int
    :param sample: array of ordinal responses
    :type sample: array of int
    :param p_y: number of covariates for the uncertainty component
    :type p_y: int
    :param p_x: number of covariates for the shelter effect
    :type p_x: int
    :param p_u: number of covariates for the first shelter choice
    :type p_u: int
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :return: a tuple :math:`(\pmb \beta^{(0)}, \pmb \gamma^{(0)}, \pmb \omega^{(0)}, \pmb \psi^{(0)})` of preliminary estimates
    :rtype: tuple of arrays
    """
    f = freq(m=m, sample=sample)
    pi, _ = inipixi(f=f, m=m)
    beta0 = np.log(pi/(1-pi))
    beta = np.concatenate((
        [beta0], np.repeat(0., p_y)
    ))
    # rank = pd.Series(sample).rank(method="dense")
    # rank = rank.astype(int).values
    gamma = init_gamma(sample=sample,
        m=m, W=W)
    omega = np.repeat(.1, p_x+1)
    psi = np.repeat(.1, p_u+1)
    return beta, gamma, omega, psi

def prob(m, sample, sh1, sh2, Y, W, X, U,
    beta, gamma, omega, psi):
    r"""Probability distribution of a CUBSH2 model with covariates.

    Compute the probability of each observed response of a CUBSH2 model with covariates.

    :math:`\Pr(R_i=r_i|\pmb\theta;\pmb T_i),\; i=1 \ldots n`

    :param m: number of ordinal categories
    :type m: int
    :param sample: array of ordinal responses
    :type sample: array of int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :param beta: array :math:`\pmb \beta` of parameters for the uncertainty component :math:`\pi`, whose length equals
        ``Y.columns.size+1`` to include an intercept term in the model (first entry)
    :type beta: array of float
    :param gamma: array :math:`\pmb \gamma` of parameters for the feeling component :math:`\xi`, whose length equals
        ``W.columns.size+1`` to include an intercept term in the model (first entry)
    :type gamma: array of float
    :param omega: array :math:`\pmb \omega` of parameters for the shelter effect :math:`\delta`, whose length equals
        ``X.columns.size+1`` to include an intercept term in the model (first entry)
    :type omega: array of float
    :param psi: array :math:`\pmb \psi` of parameters for the first shelter choice :math:`\zeta`, whose length equals
        ``U.columns.size+1`` to include an intercept term in the model (first entry)
    :type psi: array of float
    :return: the array of the probabilities of the observed responses
    :rtype: array
    """
    pi = logis(Y, beta)
    delta = logis(X, omega)
    zeta = logis(U, psi)
    pi1, pi2, pi3 = pdz_to_p123(pi, delta, zeta)
    pi4 = 1 - pi1 - pi2 - pi3
    D1 = (sample==sh1).astype(int)
    D2 = (sample==sh2).astype(int)
    bg = bitgamma(sample=sample, m=m, 
        W=W, gamma=gamma)
    p = pi1*bg + pi2/m + pi3*D1 + pi4*D2
    return p

def varcov(sample, m, sh1, sh2, Y, W, X, U,
    beta, gamma, omega, psi):
    r"""Variance-covariance matrix of a CUBSH2 model with covariates.

    Compute the variance-covariance matrix of the parameter estimates as the inverse of the
    observed information matrix, the negative Hessian of the log-likelihood computed analytically.

    :param sample: array of ordinal responses
    :type sample: array of int
    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :param beta: array :math:`\pmb \beta` of parameters for the uncertainty component :math:`\pi`, whose length equals
        ``Y.columns.size+1`` to include an intercept term in the model (first entry)
    :type beta: array of float
    :param gamma: array :math:`\pmb \gamma` of parameters for the feeling component :math:`\xi`, whose length equals
        ``W.columns.size+1`` to include an intercept term in the model (first entry)
    :type gamma: array of float
    :param omega: array :math:`\pmb \omega` of parameters for the shelter effect :math:`\delta`, whose length equals
        ``X.columns.size+1`` to include an intercept term in the model (first entry)
    :type omega: array of float
    :param psi: array :math:`\pmb \psi` of parameters for the first shelter choice :math:`\zeta`, whose length equals
        ``U.columns.size+1`` to include an intercept term in the model (first entry)
    :type psi: array of float
    :return: the variance-covariance matrix, in the order :math:`(\pmb\beta, \pmb\gamma, \pmb\omega, \pmb\psi)` (``nan`` if the information matrix is not positive definite)
    :rtype: numpy ndarray
    """
    # Pr(R=ri|theta,covariates)
    P = prob(m, sample, sh1, sh2, Y, W, X, U,
        beta, gamma, omega, psi)
    if isinstance(P, pd.Series):
        P = P.values
    # c_vartheta
    c_bet = logis(Y, beta)
    c_gam = logis(W, gamma)
    c_ome = logis(X, omega)
    c_psi = logis(U, psi)
    # tildec_vartheta
    tildec_bet = c_bet*(1-c_bet)
    tildec_gam = c_gam*(1-c_gam)
    tildec_ome = c_ome*(1-c_ome)
    tildec_psi = c_psi*(1-c_psi)
    # brevec_vartheta
    brevec_bet = tildec_bet*(1 - 2*c_bet)
    brevec_ome = tildec_ome*(1 - 2*c_ome)
    brevec_psi = tildec_psi*(1 - 2*c_psi)
    # binomial component
    B = bitgamma(sample=sample, m=m,
        W=W, gamma=gamma)
    if isinstance(B, pd.Series):
        B = B.values
    a = (sample-1) - (m-1)*(1-c_gam)
    d = B*((m-1)*tildec_gam - a**2)
    # Shelter Choices
    D1 = (sample==sh1).astype(int)
    D2 = (sample==sh2).astype(int)
    # addones
    YY = addones(Y)
    WW = addones(W)
    XX = addones(X)
    UU = addones(U)
    # f()
    f_bet = (1-c_ome)*tildec_bet*(B-1/m)
    f_gam = (c_ome-1)*c_bet*a*B
    f_psi = c_ome*tildec_psi*(D1-D2)
    f_ome = tildec_ome*(c_psi*(D1-D2)+D2-c_bet*(B-1/m)-1/m)
    # g()
    g_betbet = (1-c_ome)*brevec_bet*(B-1/m)
    g_betome = tildec_ome*tildec_bet*(1/m-B)
    g_betpsi = 0
    g_betgam = (c_ome-1)*tildec_bet*a*B
    g_gamgam = (c_ome-1)*c_bet*d
    g_gampsi = 0
    g_gamome = tildec_ome*c_bet*a*B
    g_psipsi = c_ome*brevec_psi*(D1-D2)
    g_psiome = tildec_ome*tildec_psi*(D1-D2)
    g_omeome = brevec_ome*(c_psi*(D1-D2)+D2-c_bet*(B-1/m)-1/m)
    # h()
    h_betbet = (g_betbet*P - f_bet*f_bet)/(P**2)
    h_betome = (g_betome*P - f_bet*f_ome)/(P**2)
    h_betpsi = (g_betpsi*P - f_bet*f_psi)/(P**2)
    h_betgam = (g_betgam*P - f_bet*f_gam)/(P**2)
    h_gamgam = (g_gamgam*P - f_gam*f_gam)/(P**2)
    h_gampsi = (g_gampsi*P - f_gam*f_psi)/(P**2)
    h_gamome = (g_gamome*P - f_gam*f_ome)/(P**2)
    h_psipsi = (g_psipsi*P - f_psi*f_psi)/(P**2)
    h_psiome = (g_psiome*P - f_psi*f_ome)/(P**2)
    h_omeome = (g_omeome*P - f_ome*f_ome)/(P**2)
    # infmat structure
    # | be0be0 | :: | be0ga0 | :: | be0om0 | :: | be0ps0 | :: |
    # |   ::   |    |   ::   |    |   ::   |    |   ::   |    |
    # | ga0be0 | :: | ga0ga0 | :: | ga0om0 | :: | ga0ps0 | :: |
    # |   ::   |    |   ::   |    |   ::   |    |   ::   |    |
    # | om0be0 | :: | om0ga0 | :: | om0om0 | :: | om0ps0 | :: |
    # |   ::   |    |   ::   |    |   ::   |    |   ::   |    |
    # | ps0be0 | :: | ps0ga0 | :: | ps0om0 | :: | ps0ps0 | :: |
    # |   ::   |    |   ::   |    |   ::   |    |   ::   |    |
    # infmat diagonal
    i11 = YY.T @ (YY * h_betbet.reshape(h_betbet.size,1))
    i22 = WW.T @ (WW * h_gamgam.reshape(h_gamgam.size,1))
    i33 = XX.T @ (XX * h_omeome.reshape(h_omeome.size,1))
    i44 = UU.T @ (UU * h_psipsi.reshape(h_psipsi.size,1))
    # others
    i12 = YY.T @ (WW * h_betgam.reshape(h_betgam.size,1))
    i13 = YY.T @ (XX * h_betome.reshape(h_betome.size,1))
    i14 = YY.T @ (UU * h_betpsi.reshape(h_betpsi.size,1))
    i23 = WW.T @ (XX * h_gamome.reshape(h_gamome.size,1))
    i24 = WW.T @ (UU * h_gampsi.reshape(h_gampsi.size,1))
    i34 = XX.T @ (UU * h_psiome.reshape(h_psiome.size,1))
    i21 = i12.T
    i31 = i13.T
    i41 = i14.T
    i32 = i23.T
    i42 = i24.T
    i43 = i34.T

    matinf = -np.r_[
        np.c_[i11, i12, i13, i14],
        np.c_[i21, i22, i23, i24],
        np.c_[i31, i32, i33, i34],
        np.c_[i41, i42, i43, i44],
    ]
    #print(matinf)
    varmat = np.ndarray(shape=matinf.shape)
    varmat[:] = np.nan
    if np.any(np.isnan(matinf)):
        print("WARNING: NAs produced in information matrix")
    elif np.linalg.det(matinf) <= 0:
        print("ATTENTION: information matrix NOT positive definite")
    else:
        #TODO: check the sign of inverted matinf
        varmat = np.linalg.inv(matinf)
    return varmat

def loglik(m, sample, sh1, sh2, Y, W, X, U,
    beta, gamma, omega, psi):
    r"""Log-likelihood function of a CUBSH2 model with covariates.

    Compute the log-likelihood function of a CUBSH2 model for ordinal responses,
    with covariates for explaining all the four parameters.

    :param m: number of ordinal categories
    :type m: int
    :param sample: array of ordinal responses
    :type sample: array of int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :param beta: array :math:`\pmb \beta` of parameters for the uncertainty component :math:`\pi`, whose length equals
        ``Y.columns.size+1`` to include an intercept term in the model (first entry)
    :type beta: array of float
    :param gamma: array :math:`\pmb \gamma` of parameters for the feeling component :math:`\xi`, whose length equals
        ``W.columns.size+1`` to include an intercept term in the model (first entry)
    :type gamma: array of float
    :param omega: array :math:`\pmb \omega` of parameters for the shelter effect :math:`\delta`, whose length equals
        ``X.columns.size+1`` to include an intercept term in the model (first entry)
    :type omega: array of float
    :param psi: array :math:`\pmb \psi` of parameters for the first shelter choice :math:`\zeta`, whose length equals
        ``U.columns.size+1`` to include an intercept term in the model (first entry)
    :type psi: array of float
    :return: the log-likelihood value
    :rtype: float
    """
    p = prob(m, sample, sh1, sh2, Y, W, X,
        U, beta, gamma, omega, psi)
    l = np.sum(np.log(p))
    return l

def Q1(param, tau1, tau2, tau3, Y, X, U,
    bb, oo):
    r"""Auxiliary function for the log-likelihood estimation of CUBSH2 models with covariates.

    Minus the part of the expected complete-data log-likelihood that depends on the weights
    :math:`(\pi_{1i}, \pi_{2i}, \pi_{3i}, \pi_{4i})`, as a function of
    :math:`(\pmb\beta, \pmb\omega, \pmb\psi)`; it is minimized in the M-step of the E-M algorithm.

    :param param: array of the coefficients :math:`(\pmb\beta, \pmb\omega, \pmb\psi)`, concatenated in this order
    :type param: array of float
    :param tau1: posterior probabilities of the shifted Binomial component
    :type tau1: array of float
    :param tau2: posterior probabilities of the discrete Uniform component
    :type tau2: array of float
    :param tau3: posterior probabilities of the first shelter choice
    :type tau3: array of float
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :param bb: number of covariates for the uncertainty component (columns of ``Y``)
    :type bb: int
    :param oo: number of covariates for the shelter effect (columns of ``X``)
    :type oo: int
    :return: the value of the function to be minimized
    :rtype: float
    """
    #TODO: check indexes
    beta = param[:(bb+1)]
    omega = param[(bb+1):(bb+1+oo+1)]
    psi = param[(bb+1+oo+1):]
    #print(beta, omega, psi)
    tau4 = 1 - tau1 - tau2 - tau3
    pi = logis(Y, beta)
    delta = logis(X, omega)
    zeta = logis(U, psi)
    pi1, pi2, pi3 = pdz_to_p123(pi, delta, zeta)
    pi4 = 1 - pi1 - pi2 - pi3
    esse1 = (tau1*np.log(pi1)).sum()
    esse2 = (tau2*np.log(pi2)).sum()
    esse3 = (tau3*np.log(pi3)).sum()
    esse4 = (tau4*np.log(pi4)).sum()
    esse = -(esse1+esse2+esse3+esse4)
    return esse

def Q2(param, dati2, m):
    r"""Auxiliary function for the log-likelihood estimation of CUBSH2 models with covariates.

    Minus the part of the expected complete-data log-likelihood that depends on the feeling
    parameters, as a function of :math:`\pmb\gamma`; it is minimized in the M-step of the
    E-M algorithm.

    :param param: array :math:`\pmb\gamma` of parameters for the feeling component (intercept first)
    :type param: array of float
    :param dati2: list of the posterior probabilities of the shifted Binomial component, the array of ordinal responses and the dataframe ``W`` of covariates for the feeling component
    :type dati2: list
    :param m: number of ordinal categories
    :type m: int
    :return: the value of the function to be minimized
    :rtype: float
    """
    tau2 = dati2[0]
    sample = dati2[1]
    W = dati2[2]
    bg = bitgamma(sample=sample, m=m, 
        W=W, gamma=param)
    return -(tau2*np.log(bg)).sum()

def mle(m, sample, sh1, sh2, Y, W, X, U,
    df, formula,
    ass_pars=None,
    maxiter=1000, tol=1e-4):
    r"""Main function for CUBSH2 models with covariates for all the components

    Function to estimate and validate a CUBSH2 model for given ordinal responses, with covariates for
    explaining all the four parameters through logistic links. The E-M algorithm minimizes
    numerically, at each M-step, the functions :func:`Q1` and :func:`Q2`; the standard errors come
    from the observed information matrix (:func:`varcov`).

    :math:`\pi_i=\mathrm{logit}^{-1}(\pmb y_i\pmb\beta)`, :math:`\xi_i=\mathrm{logit}^{-1}(\pmb w_i\pmb\gamma)`,
    :math:`\delta_i=\mathrm{logit}^{-1}(\pmb x_i\pmb\omega)` and :math:`\zeta_i=\mathrm{logit}^{-1}(\pmb u_i\pmb\psi)`,
    each covariate matrix with a column of ones for the intercept.

    :param m: number of ordinal categories
    :type m: int
    :param sample: array of ordinal responses
    :type sample: array of int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param Y: dataframe of covariates for explaining the uncertainty component
    :type Y: pandas dataframe
    :param W: dataframe of covariates for explaining the feeling component
    :type W: pandas dataframe
    :param X: dataframe of covariates for explaining the shelter effect
    :type X: pandas dataframe
    :param U: dataframe of covariates for explaining the first shelter choice
    :type U: pandas dataframe
    :param df: original DataFrame
    :type df: DataFrame
    :param formula: the formula used
    :type formula: str
    :param ass_pars: dictionary of hypothesized parameters, defaults to None
    :type ass_pars: dictionary, optional
    :param maxiter: maximum number of iterations allowed for running the optimization algorithm, defaults to 1000
    :type maxiter: int
    :param tol: fixed error tolerance for final estimates, defaults to 1e-4
    :type tol: float
    :return: an instance of ``CUBresCUBSH2YWXU`` (see the Class for details)
    :rtype: object
    :raises InvalidCategoriesError: if :math:`m \leq 5`
    :raises ValueError: if :math:`c_1=c_2`
    """
    if m <= 5:                                     # identifiability needs m > 5
        print("ERR: Number of ordered categories should be greater than 5")
        raise InvalidCategoriesError(m=m, model="cubsh2")
    if sh1 == sh2:                                 # two equal shelters give a CUBSH model
        raise ValueError("c1=c2: use cubsh_ywx instead")
    sample = np.array(sample)                      # gem passes a pandas Series: use a numpy array
    start = dt.datetime.now()
    n = sample.size
    # rank = pd.Series(sample).rank(method="dense")
    # rank = rank.astype(int).values
    py = colsof(Y)
    pw = colsof(W)
    px = colsof(X)
    pu = colsof(U)
    beta, gamma, omega, psi = init_theta(m=m, sample=sample, p_y=py, p_x=px, p_u=pu, W=W)
    betomepsi = np.concatenate((beta, omega, psi))
    #print(betomepsi)
    l = loglik(m, sample, sh1, sh2, Y, W, X, U,
               beta, gamma, omega, psi)
    
    niter = 1
    while niter < maxiter:
        lold = l
        pi = logis(Y, beta)
        delta = logis(X, omega)
        zeta = logis(U, psi)

        pi1, pi2, pi3 = pdz_to_p123(pi, delta, zeta)
        pi4 = 1 - pi1 - pi2 - pi3
        
        P1 = bitgamma(sample=sample, m=m, 
            W=W, gamma=gamma)
        P2 = 1/m
        P3 = (sample==sh1).astype(int)
        P4 = (sample==sh2).astype(int)
        
        tau1 = pi1*P1
        tau2 = pi2*P2
        tau3 = pi3*P3
        tau4 = pi4*P4
        den = tau1+tau2+tau3+tau4
        
        tau1 /= den
        tau2 /= den
        tau3 /= den
        tau4 /= den
        
        dati1 = (tau1,tau2,tau3,Y,X,U,py,px)
        dati2 = [tau1,sample,W]
        
        optim1 = minimize(
            Q1, x0=betomepsi,
            args=dati1
        )
        optim2 = minimize(
            Q2, x0=gamma,
            args=(dati2, m)
        )
        
        betomepsi = optim1.x
        beta = betomepsi[:beta.size]
        omega = betomepsi[beta.size:beta.size+omega.size]
        psi = betomepsi[-psi.size:]
        gamma = optim2.x
        
        l = loglik(m, sample, sh1, sh2, Y, W, X, U,
               beta, gamma, omega, psi)
        testl = abs(l-lold)
        if testl <= tol:
            break
        niter += 1
    muloglik = l/n
    varmat = varcov(sample=sample, m=m,
        sh1=sh1, sh2=sh2, Y=Y, W=W, X=X, U=U,
        beta=beta, gamma=gamma, omega=omega, psi=psi)
    stderrs = np.sqrt(np.diag(varmat))
    estimates = np.concatenate((
        beta, gamma, omega, psi
    ))
    wald = estimates/stderrs
    pval = 2*(sps.norm().sf(abs(wald)))
    AIC = aic(l=l, p=wald.size)
    BIC = bic(l=l, p=wald.size, n=n)
    loglikuni = luni(m=m, n=n)
    f = freq(sample=sample, m=m)
    #logliksat = lsat(n=n, f=f)
    #logliksatcov = lsatcov(
    #    sample=sample,
    #    covars=[Y,W,X]
    #)
    #dev = 2*(logliksat-l)
    theoric = pmf(m, sh1, sh2, beta, gamma, omega, psi, Y, W, X, U)
    diss = dissimilarity(f/n, theoric)
    est_names = np.concatenate((
        ["constant"],
        Y.columns,
        ["constant"],
        W.columns,
        ["constant"],
        X.columns,
        ["constant"],
        U.columns
    ))
    e_types = np.concatenate((
        ["Uncertainty (beta)"],
        [None for _ in range(py)],
        ["Feeling (gamma)"],
        [None for _ in range(pw)],
        ["Shelter effect (omega)"],
        [None for _ in range(px)],
        ["1st shelter choice (psi)"],
        [None for _ in range(pu)]
    ))
    end = dt.datetime.now()
    
    return CUBresCUBSH2YWXU(
        model="CUBSH2(YWXU)",
        df=df, formula=formula,
        m=m, n=n, sh=[sh1,sh2], sample=sample,
        f=f, theoric=theoric,
        niter=niter, maxiter=maxiter,
        tol=tol, stderrs=stderrs,
        est_names=est_names,
        e_types=e_types,
        estimates=estimates,
        wald=wald, pval=pval,
        loglike=l, muloglik=muloglik,
        #logliksat=logliksat,
        #logliksatcov=logliksatcov,
        loglikuni=loglikuni,
        diss=diss, varmat=varmat,
        #dev=dev,
        AIC=AIC, BIC=BIC,
        seconds=(end-start).total_seconds(),
        time_exe=start, ass_pars=ass_pars
    )
    
class CUBresCUBSH2YWXU(CUBres):
    r"""Object returned by ``.mle()`` function.
    See `here <cubmods.html#cubmods.smry.CUBres>`__ the Base for details.
    """
    def plot_ordinal(self,
        figsize=(7, 5),
        ax=None, kind="bar",
        saveas=None
        ):
        r"""Plots relative frequencies of observed sample and average estimated probability distribution.

        :param figsize: tuple of ``(length, height)`` for the figure (useful only if ``ax`` is None)
        :type figsize: tuple of float
        :param ax: matplotlib axis, if None a new figure will be created, defaults to None
        :type ax: matplolib ax, optional
        :param kind: choose a barplot (``'bar'`` default) of a scatterplot (``'scatter'``)
        :type kind: str
        :param saveas: if provided, name of the file to save the plot
        :type saveas: str
        :return: a tuple ``(fig, ax)``; ``fig`` is None if ``ax`` was provided
        """
        if ax is None:
            fig, ax = plt.subplots(
                figsize=figsize
            )
        else:
            fig = None
        #pi = self.estimates[0]
        #xi = self.estimates[1]
        #phi = self.estimates[2]
        title = "AVERAGE ESTIMATED PROBABILITY\n"
        title += f"{self.model} model    "
        title += f"$n={self.n}$\n"
        #title += fr"Estim($\pi={pi:.3f}$ , $\xi={xi:.3f}$ , $\phi={phi:.3f}$)"
        title += f"    Dissim(est,obs)={self.diss:.3f}"
        #TODO: add dissimilarity from generating model
        # if self.diss_gen is not None:
        #     title += "\n"
        #     title += fr"Assumed($\pi={self.pi_gen:.3f}$ , $\xi={self.xi_gen:.3f}$)"
        #     title += f"    Dissim(est,gen)={self.diss_gen:.6f}"
        ax.set_title(title)

        R = choices(self.m)
        ax.set_xticks(R)
        ax.set_xlabel("Ordinal")
        ax.set_ylabel("Probability")

        ax.plot(R, self.theoric, ".b:",
            label="estimated", ms=10)
        if kind == "bar":
            ax.bar(R, self.f/self.n,
                facecolor="None",
                edgecolor="k",
                label="observed")
        else:
            if kind != "scatter":
                print(f"WARNING: kind `{kind}` unknown. Using `scatter` instead.")
            ax.scatter(R, self.f/self.n,
                facecolor="None",
                edgecolor="k", s=200,
                label="observed")
        # if self.ass_pars is not None:
        #     pi_gen = self.ass_pars["pi"]
        #     gamma_gen = self.ass_pars["gamma"]
        #     phi_gen = self.ass_pars["phi"]
        #     p_gen = pmf(m=self.m, pi=pi_gen,
        #         gamma=gamma_gen, phi=phi_gen,
        #         W=self.W)
        #     ax.stem(R, p_gen, linefmt="--r",
        #     markerfmt="none", label="assumed")

        ax.set_ylim((0, ax.get_ylim()[1]))
        ax.legend(loc="upper left",
            bbox_to_anchor=(1,1))

        if fig is not None:
            if saveas is not None:
                fig.savefig(saveas, bbox_inches='tight')
        return fig, ax
    
    def plot(self,
        #ci=.95,
        saveas=None,
        figsize=(7, 5)
        ):
        r"""Main function to plot an object of the Class.

        :param saveas: if provided, name of the file to save the plot
        :type saveas: str
        :param figsize: tuple of ``(length, height)`` for the figure
        :type figsize: tuple of float
        :return: a tuple ``(fig, ax)``
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        self.plot_ordinal(ax=ax)
        #self.plot_confell(ci=ci, ax=ax[1])
        #self.plot_confell(
        #    ci=ci, ax=ax[2],
        #    magnified=True, equal=False)
        #plt.subplots_adjust(hspace=.25)
        if saveas is not None:
            fig.savefig(saveas, bbox_inches='tight')
        return fig, ax