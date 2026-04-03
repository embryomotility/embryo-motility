"""
@name: embryo_motility.models.gamma.py
@description:
    Gamma motility model: fits a sum of a gamma-like rise-and-fall term
    and a power-law term to the proportion-pixel-change trace.

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import numpy as np
from scipy.optimize import curve_fit


def convert_time(time):
    """Rescale time array to [0, 1]."""
    t = time - time.min()
    return t / t.max()


def motion_fit_params(motion, time=None):
    """Fit gamma motility model to *motion* and return parameters.

    Parameters
    ----------
    motion : array-like, shape (N,)
        Motility trace (proportion pixel change, baseline-subtracted).
    time : array-like, shape (N,), optional
        Corresponding time values.  If None, uses a uniform [0, 1] grid.

    Returns
    -------
    params : np.ndarray, shape (5,)
        Fitted parameters ``[A, alpha, beta, B, gamma]``.
        Returns ``[0, 0, 0, 0, 0]`` if the fit fails.
    """
    bounds = (np.array([0, 0, 0, 0, 0]), np.array([np.inf, np.inf, np.inf, np.inf, np.inf]))
    if time is None:
        time = np.linspace(0, 1, len(motion))
    else:
        time = convert_time(time)
    try:
        return curve_fit(motion_func, time, motion, bounds=bounds, max_nfev=5000)[0]
    except RuntimeError:
        return np.array([0, 0, 0, 0, 0])


def motion_fit(t, params):
    """Evaluate the fitted motility curve at times *t*."""
    _t = convert_time(t)
    return motion_func(_t, *params)


def motion_derivative(t, params):
    """Evaluate the derivative of the fitted curve at times *t*."""
    _t = convert_time(t)
    return motion_dfunc(_t, *params)


def motion_critical_points(t, params, epps=1e-5):
    """Return real-time locations of critical points (sign changes in derivative).

    Parameters
    ----------
    t : np.ndarray
        Time values (real units, e.g. minutes).
    params : array-like, length 5
        Model parameters ``[A, alpha, beta, B, gamma]``.
    epps : float
        Small offset to avoid division by zero at t=0.

    Returns
    -------
    cpts : np.ndarray
        Time values where the derivative changes sign, in the same units as *t*.
    """
    _t = convert_time(t)
    _t[0] = max(epps, _t[0])
    sign_changes = np.where(np.diff(np.sign(motion_dfunc(_t, *params))) != 0)[0] + 1
    return np.array([t[idx] for idx in sign_changes])


def motion_func(x, A, alpha1, beta, B, alpha2):
    """Gamma motility model: ``A * x^alpha1 * exp(-beta*x) + B * x^alpha2``."""
    return A * (x ** alpha1) * np.exp(-beta * x) + B * x ** alpha2


def motion_dfunc(x, A, alpha1, beta, B, alpha2):
    """Derivative of :func:`motion_func` with respect to *x*."""
    return (A * np.exp(-beta * x) * (alpha1 * x ** (alpha1 - 1) - beta * x ** alpha1)
            + B * alpha2 * x ** (alpha2 - 1))
