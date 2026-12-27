# pylint: disable=locally-disabled, multiple-statements, fixme, line-too-long, invalid-name, too-many-arguments, too-many-locals, too-many-statements, trailing-whitespace
r"""
.. _cubsh20000-module:

CUB models in Python.
Module for CUBSH2 (Combination of Uniform
and Binomial with two Shelter Choices).

Description:
============
    This module contains methods and classes
    for CUBSH2 model family.

Manual, Examples and References:
================================
    - `Models manual <manual.html#cubsh2-without-covariates>`__

List of TODOs:
==============
  - TODO: test all ``def _*():`` (optional functions)

Credits
==============
    :Author:      Massimo Pierini
    :Date:        2024-26
    :Credits:     Domenico Piccolo, Rosaria Simone
    :Contacts:    cub@maxpierini.it

Classes and Functions
=====================
"""
#import pickle
import datetime as dt
import numpy as np
import pandas as pd
from scipy.special import binom
import scipy.stats as sps
import matplotlib.pyplot as plt
from .general import (
    choices, freq, probbit, dissimilarity,
    conf_ell, plot_ellipsoid,
    #chisquared,
    InvalidCategoriesError,
    lsat, luni, aic, bic,
)
from . import cub
from . import cubsh
from .smry import CUBres, CUBsample

###################################################################
# FUNCTIONS
###################################################################

def pdz_to_p123(pi, delta, zeta):
    r"""Alternative parametrization of a CUBSH2 model from the canonical one.

    :math:`\pi_1=(1-\delta)\pi`, :math:`\pi_2=(1-\delta)(1-\pi)` and
    :math:`\pi_3=\delta\zeta`; the fourth weight is
    :math:`\pi_4=\delta(1-\zeta)=1-\pi_1-\pi_2-\pi_3`.

    :param pi: uncertainty parameter :math:`\pi`
    :type pi: float or array
    :param delta: weight of the shelter component :math:`\delta`
    :type delta: float or array
    :param zeta: weight of the first shelter choice within the shelter component :math:`\zeta`
    :type zeta: float or array
    :return: a tuple :math:`(\pi_1, \pi_2, \pi_3)`
    :rtype: tuple of float (or of arrays)
    """
    pi1 = (1-delta)*pi
    pi2 = (1-delta)*(1-pi)
    pi3 = delta*zeta
    return pi1, pi2, pi3

def p123_to_pdz(pi1, pi2, pi3):
    r"""Canonical parametrization of a CUBSH2 model from the alternative one.

    :math:`\pi=\pi_1/(\pi_1+\pi_2)`, :math:`\delta=1-\pi_1-\pi_2` and
    :math:`\zeta=\pi_3/\delta`.

    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float or array
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float or array
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float or array
    :return: a tuple :math:`(\pi, \delta, \zeta)`
    :rtype: tuple of float (or of arrays)
    """
    pi = pi1/(pi1+pi2)
    delta = 1 - pi1 - pi2
    zeta = pi3/delta
    return pi, delta, zeta

def pmf(m, sh1, sh2, pi1, pi2, pi3, xi):
    r"""Probability distribution of a specified CUBSH2 model,
    using alternative parametrization :math:`(\pi_1, \pi_2, \pi_3)`.

    :math:`\Pr(R = r | \pmb\theta) = \pi_1 b_r(\xi) + \pi_2/m + \pi_3 D_r^{(c_1)} + \pi_4 D_r^{(c_2)},\; r=1 \ldots m`

    with :math:`\pi_4=1-\pi_1-\pi_2-\pi_3`, :math:`b_r(\xi)` the shifted Binomial
    probabilities and :math:`D_r^{(c)}` the degenerate distribution at :math:`c`.
    In canonical parametrization (see :func:`pdz_to_p123`)

    :math:`\Pr(R = r | \pmb\theta) = \delta\left[\zeta D_r^{(c_1)} + (1-\zeta) D_r^{(c_2)}\right] + (1-\delta)\left[\pi b_r(\xi) + \frac{1-\pi}{m}\right]`

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :return: the probability distribution
    :rtype: array
    """
    R = choices(m)
    D1 = (R==sh1).astype(int)
    D2 = (R==sh2).astype(int)
    p = (pi1*probbit(m, xi)
        + pi2/m + pi3*D1
        + (1-pi1-pi2-pi3)*D2)
    return p

def prob(m, sh1, sh2, pi1, pi2, pi3, xi, r):
    r"""Probability of a single ordinal response of a specified CUBSH2 model,
    using alternative parametrization :math:`(\pi_1, \pi_2, \pi_3)`.

    :math:`\Pr(R = r | \pmb\theta)`

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :param r: ordinal response :math:`r \in [1,m]`
    :type r: int
    :return: the probability of the response
    :rtype: float
    """
    p = pmf(m, sh1, sh2, pi1, pi2, pi3, xi)
    return p[r-1]

def cmf(m, sh1, sh2, pi1, pi2, pi3, xi):
    r"""Cumulative probability of a specified CUBSH2 model,
    using alternative parametrization :math:`(\pi_1, \pi_2, \pi_3)`.

    :math:`\Pr(R \leq r | \pmb\theta),\; r=1 \ldots m`

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :return: the cumulative probability distribution
    :rtype: array
    """
    return pmf(m, sh1, sh2, pi1, pi2, pi3, xi).cumsum()

def mean(m, sh1, sh2, pi1, pi2, pi3, xi):
    r"""Expected value of a specified CUBSH2 model,
    using alternative parametrization :math:`(\pi_1, \pi_2, \pi_3)`.

    :math:`\mathbb{E}(R) = \delta\left[\zeta c_1 + (1-\zeta) c_2\right] + (1-\delta)\mu`

    where :math:`\mu` is the expected value of the CUB component.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :return: the expected value of the model
    :rtype: float
    """
    pi, delta, zeta = p123_to_pdz(pi1,pi2,pi3)
    mu = cub.mean(m, pi, xi)
    mi = (delta*(zeta*sh1 + (1-zeta)*sh2)
        + (1-delta)*mu
    )
    return mi

def var(m, sh1, sh2, pi1, pi2, pi3, xi):
    r"""Variance of a CUBSH2 model.

    The model is a two-component mixture: the shelter component, with weight
    :math:`\delta`, and the CUB component, with weight :math:`1-\delta`. By the
    law of total variance

    .. math::
        \sigma^2_{c_1,c_2} = (1-\delta)\sigma^2 + \delta\zeta(1-\zeta)(c_1-c_2)^2
        + \delta(1-\delta)(\mu_S-\mu)^2

    where :math:`\mu` and :math:`\sigma^2` are the mean and variance of the CUB
    component and :math:`\mu_S=\zeta c_1+(1-\zeta)c_2` is the mean of the shelter
    component. The variance can be larger than :math:`\sigma^2`, for instance with
    shelter choices at the extremes of the scale.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :return: the variance of the CUBSH2 model
    :rtype: float
    """
    pi, delta, zeta = p123_to_pdz(pi1, pi2, pi3)   # parameters of the (pi, delta, zeta) form
    mu = cub.mean(m, pi, xi)                       # mean of the CUB component
    s2 = cub.var(m, pi, xi)                        # variance of the CUB component
    mu_s = zeta*sh1 + (1-zeta)*sh2                 # mean of the shelter component
    s2_s = zeta*(1-zeta)*(sh1-sh2)**2              # variance of the shelter component
    v = ((1-delta)*s2                              # within-component variance (CUB part)
        + delta*s2_s                               # within-component variance (shelter part)
        + delta*(1-delta)*(mu_s-mu)**2)            # between-component variance
    return v                                       # variance of the mixture

def std(m, sh1, sh2, pi1, pi2, pi3, xi):
    r"""Standard deviation of a CUBSH2 model.

    Square root of :func:`var`; see its documentation for the formula.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :return: the standard deviation of the CUBSH2 model
    :rtype: float
    """
    s = np.sqrt(var(                               # square root of the variance
        m, sh1, sh2, pi1, pi2, pi3, xi))           # computed with the corrected formula
    return s                                       # standard deviation

#TODO: skew
def _skew(pi, xi):
    """
    skewness normalized eta index
    """
    return None #pi*(1/2-xi)

#TODO: test mean_diff
def _mean_diff(m, sh1, sh2, pi1, pi2, pi3, xi):
    R = choices(m)
    S = choices(m)
    mu = 0
    for r in R:
        for s in S:
            mu += abs(r-s)*prob(m,sh1,sh2,pi1,pi2,pi3,xi,r)*prob(m,sh1,sh2,pi1,pi2,pi3,xi,s)
    return mu

#TODO: test median
def _median(m, sh1, sh2, pi1, pi2, pi3, xi):
    R = choices(m)
    cp = cmf(m, sh1, sh2, pi1, pi2, pi3, xi)
    M = R[cp>.5][0]
    if M > R.max():
        M = R.max()
    return M

#TODO: test gini
def _gini(m, sh1, sh2, pi1, pi2, pi3, xi):
    ssum = 0
    for r in choices(m):
        ssum += prob(m, sh1, sh2, pi1, pi2, pi3, xi, r)**2
    return m*(1-ssum)/(m-1)

#TODO: test laakso
def _laakso(m, sh1, sh2, pi1, pi2, pi3, xi):
    g = _gini(m, sh1, sh2, pi1, pi2, pi3, xi)
    return g/(m - (m-1)*g)

def loglik(m, sh1, sh2, pi1, pi2, pi3, xi, f):
    r"""Log-likelihood of a CUBSH2 model

    Compute the log-likelihood of a CUBSH2 model, using alternative parametrization
    :math:`(\pi_1, \pi_2, \pi_3)`, for the given absolute frequency distribution.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :param f: Vector of the absolute frequency distribution
    :type f: array
    :return: the log-likehood value
    :rtype: float
    """
    L = pmf(m=m, sh1=sh1, sh2=sh2,
        pi1=pi1, pi2=pi2, pi3=pi3, xi=xi)
    #TODO: check log invalid value from mle
    l = (f*np.log(L)).sum()
    return l

def varcov(m, sh1, sh2, pi1, pi2, pi3, xi, n):
    r"""Variance-covariance matrix for CUBSH2 models,
    using alternative parametrization :math:`(\pi_1, \pi_2, \pi_3)`.

    Compute the asymptotic variance-covariance matrix of the estimates of
    :math:`(\pi_1, \pi_2, \pi_3, \xi)` as the inverse of the expected information
    matrix for grouped data (Rao's formula). The standard errors of
    :math:`(\pi, \xi, \delta, \zeta)` and of :math:`\pi_4` are then obtained in
    :func:`mle` with the delta method.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :param n: number of ordinal responses
    :type n: int
    :return: the :math:`4 \times 4` variance-covariance matrix (``nan`` if the information matrix is not positive definite)
    :rtype: numpy ndarray
    """
    R = choices(m)
    #f = freq(sample=sa)
    pr = pmf(m, sh1, sh2, pi1, pi2, pi3, xi)
    D1 = (R==sh1).astype(int)
    D2 = (R==sh2).astype(int)
    bb = probbit(m, xi)
    uu = 1/m

    bbb = pi1*bb*(m-R - xi*(m-1))/(xi*(1-xi))

    # infmat structure
    # | pi1pi1 | pi1pi2 | pi1pi3 | pi1xi |
    # | pi2pi1 | pi2pi2 | pi2pi3 | pi2xi |
    # | pi3pi1 | pi3pi2 | pi3pi3 | pi3xi |
    # | xi pi1 | xi pi2 | xi pi3 | xi xi |

    d11 = np.sum((bb-D2)**2/pr)
    d12 = np.sum((bb-D2)*(uu-D2)/pr)
    d13 = np.sum((bb-D2)*(D1-D2)/pr)
    d14 = np.sum((bb-D2)*bbb/pr)
    d22 = np.sum((uu-D2)**2/pr)
    d23 = np.sum((uu-D2)*(D1-D2)/pr)
    d24 = np.sum((uu-D2)*bbb/pr)
    d33 = np.sum((D1-D2)**2/pr)
    d34 = np.sum((D1-D2)*bbb/pr)
    d44 = np.sum((bbb**2)/pr)

    #TODO: infmat in R style?
    infmat = np.ndarray(shape=(4,4))
    infmat[0,0] = d11
    infmat[0,1] = d12
    infmat[0,2] = d13
    infmat[0,3] = d14
    infmat[1,0] = d12
    infmat[1,1] = d22
    infmat[1,2] = d23
    infmat[1,3] = d24
    infmat[2,0] = d13
    infmat[2,1] = d23
    infmat[2,2] = d33
    infmat[2,3] = d34
    infmat[3,0] = d14
    infmat[3,1] = d24
    infmat[3,2] = d34
    infmat[3,3] = d44
    #print(infmat)

    varmat = np.ndarray(shape=(4,4))
    varmat[:] = np.nan
    if np.any(np.isnan(infmat)):
        print("WARNING: NAs produced in information matrix")
    elif np.linalg.det(infmat) <= 0:
        print("ATTENTION: information matrix NOT positive definite")
    else:
        # varmat = np.linalg.inv(infmat)/n
        varmat = np.linalg.inv(infmat)/n
    return varmat

def init_theta(f, m, sh1, sh2,
    verbose=False):
    r"""Initial values of the EM algorithm for CUBSH2 models.

    :math:`(\pi_1^{(0)}, \xi^{(0)})` are the preliminary estimators of a CUB model
    (Iannario, 2012) computed on the frequencies with the two shelter categories
    replaced by the mean frequency of the other :math:`m-2` categories,
    :math:`\pi_3^{(0)}` and :math:`\pi_4^{(0)}` are the ML estimators of a 2-CUSH
    model (floored at 0.01) and the Uniform weight is
    :math:`\pi_2^{(0)}=1-\pi_1^{(0)}-\pi_3^{(0)}-\pi_4^{(0)}`.

    Imputation: the preliminary estimator of :math:`\xi` is based on the mode of
    the frequencies. When a shelter category is the mode, as often happens with
    shelter choices at the ends of the scale, :math:`\xi^{(0)}` starts close to 0
    or 1 and the EM algorithm can stall near the boundary :math:`\pi=0` (a 2-CUSH
    model), far from the maximum. Replacing the two shelter frequencies by the
    mean of the others gives :math:`(\pi_1^{(0)}, \xi^{(0)})` that describe the
    CUB component only.

    Safeguard: :math:`\pi_2^{(0)}` can be negative, typically when a shelter
    choice lies close to the mode of the CUB component (both the CUB and the
    2-CUSH estimators absorb the same excess of responses) and a negative weight
    makes the E-step meaningless. Hence :math:`\pi_2^{(0)}` is floored at 0.01 and
    the four weights are rescaled to sum to one. When :math:`\pi_2^{(0)}\geq 0.01`
    the initial values are unchanged.

    :param f: absolute frequencies of the observed ordinal responses
    :type f: array of int
    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`
    :type sh2: int
    :param verbose: if True, print the initial values, defaults to False
    :type verbose: bool, optional
    :return: a tuple of :math:`(\pi_1^{(0)}, \pi_2^{(0)}, \pi_3^{(0)}, \xi^{(0)})`
    :rtype: tuple of float
    """
    g = np.array(f, dtype=float)                   # copy of the frequencies as floats
    others = np.ones(m, dtype=bool)                # mask of the non-shelter categories
    others[[sh1-1, sh2-1]] = False                 # exclude the two shelter choices
    g[~others] = g[others].mean()                  # impute the mean of the other categories
    pi1, xi = cub.init_theta(g, m)                 # preliminary CUB estimators on the imputed frequencies
    fc1 = f[sh1-1]/f.sum()                         # relative frequency at c1
    fc2 = f[sh2-1]/f.sum()                         # relative frequency at c2
    d1 = (fc1*(m-1)+fc2-1)/(m-2)                   # 2-CUSH estimator of the 1st shelter weight
    pi3 = max([.01, d1])                           # floored at 0.01
    d2 = (fc2*(m-1)+fc1-1)/(m-2)                   # 2-CUSH estimator of the 2nd shelter weight
    pi4 = max([.01, d2])                           # floored at 0.01
    pi2 = 1-pi1-pi3-pi4                            # remaining weight for the Uniform
    w = np.array([pi1, max([.01, pi2]), pi3, pi4]) # safeguard: Uniform weight at least 0.01
    w = w/w.sum()                                  # rescale the four weights to sum to one
    pi1, pi2, pi3 = w[0], w[1], w[2]               # safeguarded initial weights
    if verbose:
        print("#########")
        print("init")
        print(f"pi1 = {pi1:.3f}")
        print(f"pi2 = {pi2:.3f}")
        print(f"pi3 = {pi3:.3f}")
        print(f"xi  = {xi:.3f}")
    return pi1, pi2, pi3, xi

###################################################################
# RANDOM SAMPLE
###################################################################

def check_shelters(m, sh1, sh2):
    r"""Check the number of categories and the two shelter choices of a CUBSH2 model.

    CUBSH2 models require :math:`m>5` (four free parameters for given shelter
    choices) and two distinct shelter choices in :math:`\{1,\ldots,m\}`.

    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`
    :type sh2: int
    :raises InvalidCategoriesError: if :math:`m\leq 5`
    :raises ValueError: if a shelter choice is outside :math:`[1,m]` or if :math:`c_1=c_2`
    """
    if m <= 5:                                     # identifiability needs m > 5
        print("ERR: Number of ordered categories should be greater than 5")
        raise InvalidCategoriesError(m=m, model="cubsh2")
    for sh in (sh1, sh2):                          # each shelter must be a valid category
        if sh not in range(1, m+1):                # outside the support 1..m
            raise ValueError(f"Shelter choice {sh} not in [1, {m}]")
    if sh1 == sh2:                                 # two equal shelters give a CUBSH model
        raise ValueError("c1=c2: use cubsh instead")

def draw2(m, sh1, sh2, pi1, pi2, pi3, xi,
    n, df=None, formula=None, seed=None):
    r"""Draw a random sample from a CUBSH2 model, alternative parametrization.

    The parametrization is :math:`(\pi_1, \pi_2, \pi_3, \xi)` with
    :math:`\pi_4=1-\pi_1-\pi_2-\pi_3` (same convention as ``cubsh.draw2``).

    :param m: number of ordinal categories, greater than 5
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`, different from :math:`c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :param n: number of ordinal responses to draw
    :type n: int
    :param df: original DataFrame; if None an empty DataFrame is used, defaults to None
    :type df: DataFrame, optional
    :param formula: the formula used; if None ``"ordinal~0|0|0|0"`` is used, defaults to None
    :type formula: str, optional
    :param seed: the seed to ensure reproducibility, defaults to None
    :type seed: int, optional
    :return: an instance of ``CUBsample`` with the drawn ordinal responses
    """
    check_shelters(m, sh1, sh2)                    # validate m and the shelter choices
    if df is None:                                 # CUBsample needs a DataFrame
        df = pd.DataFrame()                        # empty DataFrame for direct calls
    if formula is None:                            # CUBsample needs a formula
        formula = "ordinal~0|0|0|0"                # CUBSH2 formula without covariates
    np.random.seed(seed)                           # reproducibility, as in the other modules
    theoric = pmf(m=m, sh1=sh1, sh2=sh2,           # theoretical distribution
        pi1=pi1, pi2=pi2, pi3=pi3, xi=xi)
    rv = np.random.choice(                         # draw the ordinal responses
        choices(m=m),                              # support 1..m
        size=n,                                    # sample size
        replace=True,                              # independent draws
        p=theoric                                  # CUBSH2 probabilities
        )
    pi, delta, zeta = p123_to_pdz(                 # parameters of the (pi, delta, zeta) form
        pi1, pi2, pi3)
    pars = np.array([pi1, pi2, pi3, xi,            # assumed parameters, both forms
        pi, delta, zeta])
    par_names = np.array([                         # their names; * marks derived values
        "pi1", "pi2", "pi3", "xi",
        "*pi", "*delta", "*zeta"
    ])
    p_types = [                                    # component of each parameter
        "Binomial",                                # pi1: weight of the shifted Binomial
        "Uniform",                                 # pi2: weight of the Uniform
        "1st Shelter",                             # pi3: weight of the first shelter
        "Feeling",                                 # xi
        "Uncertainty",                             # pi
        "Shelter effects",                         # delta
        "1st Shelter Choice",                      # zeta
    ]
    f = freq(m=m, sample=rv)                       # observed frequencies
    diss = dissimilarity(f/n, theoric)             # dissimilarity sample vs model
    sample = CUBsample(                            # sample object of the package
        model="CUBSH2", df=df, formula=formula,
        rv=rv, m=m, sh=[sh1, sh2],
        pars=pars, par_names=par_names,
        p_types=p_types, seed=seed,                # p_types was missing: TypeError
        theoric=theoric, diss=diss
    )
    return sample                                  # drawn sample

def draw(m, sh1, sh2, pi, xi, delta, zeta,
    n, df=None, formula=None, seed=None):
    r"""Draw a random sample from a CUBSH2 model, parametrization :math:`(\pi,\xi,\delta,\zeta)`.

    Converts the parameters with :func:`pdz_to_p123` and calls :func:`draw2`
    (same convention as ``cubsh.draw``).

    :param m: number of ordinal categories, greater than 5
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`, different from :math:`c_1`
    :type sh2: int
    :param pi: uncertainty parameter :math:`\pi`
    :type pi: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :param delta: weight of the shelter component :math:`\delta`
    :type delta: float
    :param zeta: weight of the first shelter choice :math:`\zeta`
    :type zeta: float
    :param n: number of ordinal responses to draw
    :type n: int
    :param df: original DataFrame; if None an empty DataFrame is used, defaults to None
    :type df: DataFrame, optional
    :param formula: the formula used; if None ``"ordinal~0|0|0|0"`` is used, defaults to None
    :type formula: str, optional
    :param seed: the seed to ensure reproducibility, defaults to None
    :type seed: int, optional
    :return: an instance of ``CUBsample`` with the drawn ordinal responses
    """
    pi1, pi2, pi3 = pdz_to_p123(pi, delta, zeta)   # alternative parametrization
    sample = draw2(m, sh1, sh2, pi1, pi2, pi3, xi, # draw with the alternative form
        n, df=df, formula=formula, seed=seed)
    return sample                                  # drawn sample

###################################################################
# INFERENCE
###################################################################

def mle(sample, m, sh1, sh2,
    df, formula,
    maxiter=1000, tol=1e-4,
    ass_pars=None
    ):
    r"""Maximum likelihood estimation of a CUBSH2 model without covariates.

    Estimates :math:`(\pi_1, \pi_2, \pi_3, \xi)` with the EM algorithm (closed-form
    M-step) started from :func:`init_theta`, then derives :math:`(\pi, \delta, \zeta)`
    and :math:`\pi_4` with their asymptotic standard errors (Rao's formula for
    grouped data and delta method).

    :param sample: array of observed ordinal responses
    :type sample: array of int
    :param m: number of ordinal categories, greater than 5
    :type m: int
    :param sh1: first shelter choice :math:`c_1`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2`, different from :math:`c_1`
    :type sh2: int
    :param df: original DataFrame (stored in the result object)
    :type df: DataFrame
    :param formula: the formula used (stored in the result object)
    :type formula: str
    :param maxiter: maximum number of EM iterations, defaults to 1000
    :type maxiter: int, optional
    :param tol: tolerance on the absolute change of the log-likelihood, defaults to 1e-4
    :type tol: float, optional
    :param ass_pars: assumed parameters (dict with keys pi1, pi2, pi3, xi), defaults to None
    :type ass_pars: dict, optional
    :return: an instance of ``CUBresCUBSH2`` (see the Class for details)
    :rtype: object
    :raises InvalidCategoriesError: if :math:`m \leq 5`
    :raises ValueError: if a shelter choice is outside :math:`[1,m]` or if :math:`c_1=c_2`
    """
    check_shelters(m, sh1, sh2)                    # validate m and the shelter choices

    start = dt.datetime.now()
    R = choices(m)
    f = freq(sample=sample, m=m)
    n = sample.size
    dd1 = (R==sh1).astype(int)
    dd2 = (R==sh2).astype(int)
    pi1, pi2, pi3, xi = init_theta(f=f, m=m, sh1=sh1, sh2=sh2)
    l = loglik(m=m, sh1=sh1, sh2=sh2,
        pi1=pi1, pi2=pi2, pi3=pi3, xi=xi,
        f=f)
    niter = 1
    while niter <= maxiter:
        lold = l
        bb = probbit(m=m, xi=xi)
        tau1 = pi1*bb
        tau2 = pi2/m
        tau3 = pi3*dd1
        tau4 = (1-pi1-pi2-pi3)*dd2
        denom = tau1+tau2+tau3+tau4
        tau1 /= denom
        tau2 /= denom
        tau3 /= denom
        tau4 /= denom
        taut = tau1+tau2+tau3+tau4
        pi41 = 1 - pi2 - pi3
        pi42 = 1 - pi1 - pi3
        pi43 = 1 - pi1 - pi2
        #tau3 = 1-tau1-tau2
        numaver = np.sum(R*f*tau1)
        denaver = np.sum(f*tau1)
        averpo = numaver/denaver
        # updated estimates
        pi1 = (f*tau1).sum()/n
        pi2 = (f*tau2).sum()/n
        pi3 = (f*tau3).sum()/n
        xi = (m-averpo)/(m-1)
        if xi < .001:
            xi = .001
            niter = maxiter-1
        l = loglik(m=m, sh1=sh1, sh2=sh2,
            pi1=pi1, pi2=pi2, pi3=pi3,
            xi=xi, f=f)
        lnew = l
        testll = np.abs(lnew-lold)
        if testll < tol:
            break
        else:
            l = lnew
        niter += 1

    #return (pi1, pi2, pi3, xi)

    if xi > .999: xi = .99
    if xi < .001: xi = .01
    if pi1 < .001: pi1 = .01
    #TODO: other adjustments to final estimates?

    varmat = varcov(m=m, sh1=sh1, sh2=sh2,
        pi1=pi1, pi2=pi2, pi3=pi3, xi=xi,
        n=n)
    end = dt.datetime.now()
    durata = (end-start).total_seconds()

    pi4 = 1 - pi1 - pi2 - pi3
    espi4 = np.sqrt(
        varmat[0,0] + varmat[1,1] +
        varmat[2,2] + 2*varmat[0,1]
        + 2*varmat[0,2] + 2*varmat[1,2]
    )
    waldpi4 = pi4 / espi4
    pvalpi4 = np.round(2*abs(sps.norm.sf(waldpi4)), 20)

    pi, delta, zeta = p123_to_pdz(
        pi1, pi2, pi3)

    espi = np.sqrt(
        pi2**2 * varmat[0,0]
        +
        pi1**2 * varmat[1,1]
        -
        2*pi1*pi2 * varmat[0,1]
    )/( (pi1+pi2)**2 )
    waldpi = pi / espi
    pvalpi = np.round(2*abs(sps.norm.sf(waldpi)), 20)

    esdelta = np.sqrt(
        varmat[0,0] + varmat[1,1]
        + 2*varmat[0,1]
    )
    walddelta = delta / esdelta
    pvaldelta = np.round(2*abs(sps.norm.sf(walddelta)), 20)

    eszeta = np.sqrt(
        (1-pi1-pi2)**2 * varmat[2,2] +
        pi3**2 * varmat[0,0] +
        pi3**2 * varmat[1,1] +
        2*(1-pi1-pi2)*pi3 * varmat[0,2] +
        2*(1-pi1-pi2)*pi3 * varmat[1,2] +
        2*pi3**2 * varmat[0,1]
    ) / ((1-pi1-pi2)**2)
    waldzeta = zeta / eszeta
    pvalzeta = np.round(2*abs(sps.norm.sf(waldzeta)), 20)

    stime = np.array([pi1, pi2, pi3, xi])
    errstd = np.sqrt(np.diag(varmat))
    wald = stime/errstd
    pval = np.round(2*abs(sps.norm.sf(wald)), 20)

    estimates = np.concatenate((
        [pi1, pi2, pi3, xi, pi4],
        [pi, xi, delta, zeta]
    ))
    est_names = np.array([
        "pi1", "pi2", "pi3", "xi", "(pi4)",
        "pi", "xi", "delta", "zeta"
    ])
    e_types = np.array([
        "Alternative parametrization",
        None, None, None, None,
        "Uncertainty", "Feeling",
        "Shelter effects", "1st Shelter Choice"
    ])
    stderrs = np.concatenate((
        errstd, [espi4],
        [espi], [errstd[-1]],
        [esdelta], [eszeta]
    ))
    wald = np.concatenate((
        wald, [waldpi4],
        [waldpi], [wald[-1]],
        [walddelta], [waldzeta]
    ))
    pval = np.concatenate((
        pval, [pvalpi4],
        [pvalpi], [pval[-1]],
        [pvaldelta], [pvalzeta]
    ))

    theoric = pmf(m=m, sh1=sh1, sh2=sh2,
        pi1=pi1, pi2=pi2, pi3=pi3, xi=xi)
    diss = dissimilarity(f/n, theoric)
    loglikuni = luni(m=m, n=n)
    #xisb = (m-aver)/(m-1)
    #llsb = cub.loglik(m, 1, xisb, f)
    #TODO: use nonzero in lsat?
    #nonzero = np.nonzero(f)
    logliksat = lsat(f=f, n=n)
    # mean loglikelihood
    muloglik = l/n
    # deviance from saturated model
    dev = 2*(logliksat-l)

    #pearson = (f-n*theorpr)/np.sqrt(n*theorpr)
    #X2 = np.sum(pearson**2)
    #relares = (f/n-theorpr)/theorpr

    #LL2 = 1/(1+np.mean((f/(n*theoric)-1)**2))
    #ll2 = (l-llunif)/(logsat-llunif)
    # FF2 is the overall fraction of correct responses, as predicted by the estimated model
    #FF2 = 1-dissim
    AIC = aic(l=l, p=4)
    BIC = bic(l=l, p=4, n=n)

    return CUBresCUBSH2(
        model="CUBSH2", df=df, formula=formula,
        m=m, sh=[sh1,sh2], n=n,
        niter=niter, maxiter=maxiter,
        tol=tol, theoric=theoric,
        estimates=estimates,
        est_names=est_names,
        e_types=e_types,
        stderrs=stderrs,
        wald=wald, pval=pval,
        loglike=l, loglikuni=loglikuni,
        logliksat=logliksat,
        muloglik=muloglik, dev=dev,
        AIC=AIC, BIC=BIC,
        seconds=durata, time_exe=start,
        sample=sample, f=f, varmat=varmat,
        diss=diss,
        ass_pars=ass_pars,
    )

def varcov_pixi(n, m,
    sh1, sh2, pi1, pi2, pi3, xi,
    debug=False):
    r"""Variance-covariance matrix of the estimates of :math:`(\pi, \xi)` of a CUBSH2 model.

    Inverse of the :math:`(\pi, \xi)` block of the expected information matrix,
    that is, with :math:`\delta` and :math:`\zeta` treated as known. Used by
    ``CUBresCUBSH2.plot_confell()`` to draw the confidence ellipse in the
    parameter space.

    :param n: number of ordinal responses
    :type n: int
    :param m: number of ordinal categories
    :type m: int
    :param sh1: first shelter choice :math:`c_1 \in [1,m]`
    :type sh1: int
    :param sh2: second shelter choice :math:`c_2 \in [1,m]`, :math:`c_2 \neq c_1`
    :type sh2: int
    :param pi1: weight of the shifted Binomial component :math:`\pi_1`
    :type pi1: float
    :param pi2: weight of the discrete Uniform component :math:`\pi_2`
    :type pi2: float
    :param pi3: weight of the first shelter choice :math:`\pi_3`
    :type pi3: float
    :param xi: feeling parameter :math:`\xi`
    :type xi: float
    :param debug: if True, print the standard errors of :math:`\pi` and :math:`\xi`, defaults to False
    :type debug: bool, optional
    :return: the :math:`2 \times 2` variance-covariance matrix (``nan`` if the information matrix is not positive definite)
    :rtype: numpy ndarray
    """
    R = choices(m=m)
    br = probbit(m=m, xi=xi)
    ur = 1/m
    pi, delta, _ = p123_to_pdz(
        pi1=pi1, pi2=pi2, pi3=pi3)
    pr = pmf(m=m, sh1=sh1, sh2=sh2,
        pi1=pi1, pi2=pi2, pi3=pi3,
        xi=xi)
    p_pi = (1-delta)*(br-ur)
    p_xi = (1-delta)*pi*br*(m-R-xi*(m-1))/(xi*(1-xi))
    d11 = n*(p_pi**2/pr).sum()
    d12 = n*(p_pi*p_xi/pr).sum()
    d22 = n*(p_xi**2/pr).sum()
    infmat = np.ndarray(shape=(2,2))
    infmat[0,0] = d11
    infmat[0,1] = d12
    infmat[1,0] = d12
    infmat[1,1] = d22

    varmat = np.ndarray(shape=(2,2))
    varmat[:] = np.nan
    if np.any(np.isnan(infmat)):
        print("WARNING: NAs produced in information matrix")
    elif np.linalg.det(infmat) <= 0:
        print("ATTENTION: information matrix NOT positive definite")
    else:
        # varmat = np.linalg.inv(infmat)/n
        varmat = np.linalg.inv(infmat)
        if debug:
            print(f"es(pi)={np.sqrt(varmat[0,0]):.3f}")
            print(f"es(xi)={np.sqrt(varmat[1,1]):.3f}")
    return varmat

class CUBresCUBSH2(CUBres):
    r"""Object returned by ``.mle()`` function.
    See `here <cubmods.html#cubmods.smry.CUBres>`__ the Base for details.
    """

    def plot_ordinal(self,
        figsize=(7, 5),
        ax=None, kind="bar",
        saveas=None, fig=None
        ):
        r"""Plots relative frequencies of observed sample, estimated probability distribution and,
        if provided, probability distribution of a known model.

        :param figsize: tuple of ``(length, height)`` for the figure (useful only if ``ax`` is None)
        :type figsize: tuple of float
        :param ax: matplotlib axis, if None a new figure will be created, defaults to None
        :type ax: matplolib ax, optional
        :param kind: choose a barplot (``'bar'`` default) of a scatterplot (``'scatter'``)
        :type kind: str
        :param saveas: if provided, name of the file to save the plot
        :type saveas: str
        :param fig: not used (the figure is created when ``ax`` is None)
        :type fig: matplotlib figure, optional
        :return: a tuple ``(fig, ax)``; ``fig`` is None if ``ax`` was provided
        """
        if ax is None:
            fig, ax = plt.subplots(
                figsize=figsize
            )
        else:
            fig = None
        pi1 = self.estimates[0]
        pi2 = self.estimates[1]
        pi3 = self.estimates[2]
        xi = self.estimates[3]
        genpi1 = None
        genpi2 = None
        genpi3 = None
        genxi  = None
        #pi = self.estimates[3]
        #xi = self.estimates[4]
        #delta = self.estimates[5]
        title = "CUBSH2 model    "
        title += f"$n={self.n}$ , "
        title += f"$m={self.m}$ , "
        title += f"$c_1={self.sh[0]}$ , "
        title += f"$c_2={self.sh[1]}$\n"
        title += fr"Estim($\pi_1={pi1:.3f}$ , $\pi_2={pi2:.3f}$ , $\pi_3={pi3:.3f}$ , $\xi={xi:.3f}$)"
        title += f"\nDissim(est,obs)={self.diss:.4f}"
        if self.ass_pars is not None:
            #pass
            genpi1 = self.ass_pars['pi1']
            genpi2 = self.ass_pars['pi2']
            genpi3 = self.ass_pars['pi3']
            genxi  = self.ass_pars['xi']
            title += "\n"
            title += fr"Assumed($\pi_1={genpi1:.3f}$ , "
            title += fr"$\pi_2={genpi2:.3f}$ , "
            title += fr"$\pi_3={genpi3:.3f}$ , "
            title += fr"$\xi={genxi:.3f}$ , "
            
        #TODO: add diss_gen
        # if self.diss_gen is not None:
        #     title += "\n"
        #     title += fr"Assumed($\pi={self.pi_gen:.3f}$ , $\xi={self.xi_gen:.3f}$)"
        #     title += f"    Dissim(est,gen)={self.diss_gen:.6f}"
        ax.set_title(title)

        R = choices(self.m)
        ax.set_xticks(R)
        ax.set_xlabel("Ordinal")
        ax.set_ylabel("Probability")

        #p = pmf(m=self.m, pi1=self.pi1, pi2=self.pi2, xi=self.xi, sh=self.sh)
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
        if self.ass_pars is not None:
            p_gen = pmf(m=self.m,
                pi1=genpi1, pi2=genpi2,
                pi3=genpi3, xi=genxi,
                sh1=self.sh[0],
                sh2=self.sh[1])
            ax.stem(R, p_gen, linefmt="--r",
                markerfmt="none", label="assumed")

        ax.set_ylim((0, ax.get_ylim()[1]))
        ax.legend(loc="upper left",
            bbox_to_anchor=(1,1))

        if fig is not None:
            if saveas is not None:
                print(f"Saving plot as `{saveas}`")
                fig.savefig(saveas, bbox_inches='tight')
        return fig, ax

    #TODO: add displacement from CUB with no shelter effect
    def plot_confell(self,
        figsize=(7, 5),
        ci=.95,
        equal=True,
        magnified=False,
        ax=None,
        saveas=None,
        confell=False,
        debug=False,
        cubdisp=True
        ):
        r"""Plots the estimated parameter values :math:`(1-\pi, 1-\xi)` in the parameter space and,
        if requested, the confidence ellipse and the estimates of the nested CUB and CUBSH models.

        :param figsize: tuple of ``(length, height)`` for the figure (useful only if ``ax`` is None)
        :type figsize: tuple of float
        :param ci: level :math:`(1-\alpha/2)` for the confidence ellipse
        :type ci: float
        :param equal: if True, the axes have equal scale, defaults to True
        :type equal: bool
        :param magnified: if False, the axes cover the whole unit square, defaults to False
        :type magnified: bool
        :param ax: matplotlib axis, if None a new figure will be created, defaults to None
        :type ax: matplolib ax, optional
        :param saveas: if provided, name of the file to save the plot
        :type saveas: str
        :param confell: if True, draw the confidence ellipse of :math:`(\pi, \xi)` (see :func:`varcov_pixi`), defaults to False
        :type confell: bool
        :param debug: not used, defaults to False
        :type debug: bool
        :param cubdisp: if True (and ``magnified`` is False), add the estimates of the CUB model and of the CUBSH models with shelter :math:`c_1` or :math:`c_2`, defaults to True
        :type cubdisp: bool
        :return: a tuple ``(fig, ax)``; ``fig`` is None if ``ax`` was provided
        """
        if ax is None:
            fig, ax = plt.subplots(
                figsize=figsize
            )
        else:
            fig = None

        if equal:
            ax.set_aspect("equal")

        pi = self.estimates[5]
        xi = self.estimates[6]
        #delta = self.estimates[5]
        ax.set_xlabel(r"$(1-\pi)$  uncertainty")
        ax.set_ylabel(r"$(1-\xi)$  feeling")

        # change all spines
        for axis in ['left','bottom']:
            ax.spines[axis].set_linewidth(2)
            # increase tick width
            ax.tick_params(width=2)

        ax.plot(1-pi, 1-xi, 
            ".b",ms=20, alpha=.5,
            mfc="none",
            label="estimated")
        #ax.text(1-pi, 1-xi,
        #    fr"  $\delta = {delta:.3f}$" "\n",
        #    ha="left", va="bottom")
        if self.ass_pars is not None:
            gpi1 = self.ass_pars["pi1"]
            gpi2 = self.ass_pars["pi2"]
            gpi3 = self.ass_pars["pi3"]
            gxi = self.ass_pars["xi"]
            gpi,_,_ = p123_to_pdz(
                gpi1, gpi2, gpi3
            )
            ax.plot(1-gpi, 1-gxi, 
                "*r",ms=9, alpha=.5,
                mfc="none",
                label="assumed")

        # Confidence Ellipse
        if confell:
            Vpx = varcov_pixi(n=self.n,
                m=self.m, sh1=self.sh[0],
                sh2=self.sh[1],
                pi1=self.estimates[0],
                pi2=self.estimates[1],
                pi3=self.estimates[2],
                xi=self.estimates[3])

            conf_ell(
                 Vpx,
                 1-pi, 1-xi,
                 ci, ax
            )

        if cubdisp and not magnified:
            cubest = cub.mle(
                sample=self.sample,
                m=self.m, df=self.df,
                formula=self.formula
            )
            cubpi = cubest.estimates[0]
            cubxi = cubest.estimates[1]
            ax.plot(1-cubpi, 1-cubxi,
                "sg", ms=9, alpha=.75,
                mfc="none",
                label="CUB model")
            ax.annotate(
                "", (1-pi, 1-xi),
                (1-cubpi, 1-cubxi),
                arrowprops=dict(
                    facecolor="black",
                    arrowstyle="-",
                    #alpha=.25,
                    #shrink=.05,
                    #width=1,
                    zorder=np.inf
                )
            )

            for shi in [0,1]:
                cubshest = cubsh.mle(
                    sample=self.sample,
                    m=self.m, sh=self.sh[shi],
                    df=self.df, formula=self.formula
                )
                cubshpi = cubshest.estimates[3]   # pi of the CUBSH model (estimates: pi1, pi2, xi, pi, xi, delta)
                cubshxi = cubshest.estimates[4]   # xi of the CUBSH model
                ax.plot(1-cubshpi, 1-cubshxi,
                    "s", ms=9, alpha=.75,
                    mfc="none", color=f"C{shi+3}",
                    label=f"CUBSH $c={self.sh[shi]}$")
                ax.annotate(
                    "", (1-pi, 1-xi),
                    (1-cubshpi, 1-cubshxi),
                    arrowprops=dict(
                        facecolor="black",
                        arrowstyle="-",
                        #alpha=.25,
                        #shrink=.05,
                        #width=1,
                        zorder=np.inf
                    )
                )

        if not magnified:
            ax.set_xlim((0,1))
            ax.set_ylim((0,1))
            ticks = np.arange(0, 1.05, .1)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
        else:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            if xlim[0] < 0:
                ax.set_xlim((0, xlim[1]))
                xlim = ax.get_xlim()
            if xlim[1] > 1:
                ax.set_xlim((xlim[0], 1))
            if ylim[0] < 0:
                ax.set_ylim((0, ylim[1]))
                ylim = ax.get_ylim()
            if ylim[1] > 1:
                ax.set_ylim((ylim[0], 1))
            # ax.axline(
            #     [1-self.pi, 1-self.xi],
            #     slope=self.rho, ls="--"
            # )

        ax.legend(loc="upper left",
            bbox_to_anchor=(1,1))
        ax.grid(visible=True)

        if fig is not None:
            if saveas is not None:
                fig.savefig(saveas,
                    bbox_inches='tight')
        return fig, ax

    def plot(self,
        ci=.95,
        saveas=None,
        confell=False,
        debug=False,
        figsize=(7, 15)
        ):
        r"""Plot a CUBSH2 model fitted from a sample.

        Three panels: observed and fitted distributions, estimate of
        :math:`(1-\pi, 1-\xi)` in the parameter space with the nested CUB and
        CUBSH estimates, and the same panel magnified.

        :param ci: level of the confidence ellipse, defaults to .95
        :type ci: float, optional
        :param saveas: if provided, name of the file to save the plot
        :type saveas: str, optional
        :param confell: if True, draw the confidence ellipse of :math:`(\pi,\xi)`, defaults to False
        :type confell: bool, optional
        :param debug: passed to ``plot_confell``, defaults to False
        :type debug: bool, optional
        :param figsize: size of the figure, defaults to (7, 15)
        :type figsize: tuple of float, optional
        :return: a tuple ``(fig, ax)``
        """
        fig, ax = plt.subplots(3, 1,               # three stacked panels
            figsize=figsize,
            constrained_layout=True)
        self.plot_ordinal(ax=ax[0])                # observed vs fitted distribution
        self.plot_confell(ci=ci, ax=ax[1],         # parameter space
            confell=confell, debug=debug)
        self.plot_confell(ci=ci, ax=ax[2],         # parameter space, magnified
            confell=confell, debug=debug,
            magnified=True)
        if saveas is not None:                     # optionally save the figure
            fig.savefig(saveas, bbox_inches='tight')
        return fig, ax                             # figure and axes
