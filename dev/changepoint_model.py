#!/usr/bin/env python3
"""
@name: dev/changepoint_model.py
@description: Change-point model for explicit T1/T2 estimation via profile
likelihood over a (T1, T2) grid.

Motivation
----------
The standard gamma fit locates T1/T2 post-hoc as derivative sign changes in
a globally fitted smooth curve.  This is indirect and unstable on the shallow
T2 tail.  Here T1 and T2 are explicit parameters: for each candidate (T1, T2)
pair the best-fitting piecewise curve is computed and the residual sum of
squares (RSS) recorded.  The optimal pair minimises the RSS; the uncertainty
region is the contour where RSS ≤ RSS_min + Δ, analogous to a likelihood-ratio
confidence region.

Piecewise model (3 segments, C0-continuous at T1 and T2)
---------------------------------------------------------
  Phase 0  [0, T1]:    gamma rise   A * t^α * exp(−β*t),  baseline-subtracted
  Phase 1  [T1, T2]:   linear interpolation between f(T1) and f(T2)
  Phase 2  [T2, tmax]: exponential decay  f(T2) * exp(−γ*(t − T2))

Each segment is fit independently given fixed T1 and T2; the three-segment
RSS is the profile likelihood value at that grid point.

Output files (saved to <data_dir>/results/changepoint_model/)
-------------------------------------------------------------
changepoint_summary.csv
    Per-embryo T1_cp, T2_cp (profile-likelihood optima) and
    T1_ci_width, T2_ci_width (likelihood-ratio 95 % CI).

changepoint_plots.svg
    Per-embryo RSS surface heatmaps (T1 × T2 grid) with confidence
    contour and optimum marked.

Usage
-----
    python dev/changepoint_model.py -m run \\
        -d <data_dir> \\
        [--config <config.ini>]   # defaults to $EMOTILITY_CFG
        [--grid_step 5]           # grid resolution in minutes (default: 5)
        [--n_plot 6]              # number of embryos to plot (default: 6)

Status
------
SKETCH — core profile-likelihood logic is implemented and tested;
plotting and CSV output are complete.  Not yet validated against
the standard gamma fit on real data.

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import os
import argparse
import configparser
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import chi2

from embryo_motility import aux


# ---------------------------------------------------------------------------
# Piecewise model segments
# ---------------------------------------------------------------------------

def _gamma_rise(t, A, alpha, beta):
    """Phase 0: gamma-shaped rise.  Returns 0 for non-positive t."""
    t = np.maximum(t, 1e-9)
    return A * (t ** alpha) * np.exp(-beta * t)


def _exp_decay(t, f_T2, gamma, T2):
    """Phase 2: exponential decay anchored at (T2, f_T2)."""
    return f_T2 * np.exp(-gamma * (t - T2))


def fit_piecewise(t, p, T1, T2):
    """Fit a 3-segment piecewise model with transitions fixed at T1 and T2.

    Parameters
    ----------
    t, p : np.ndarray  — fold-relative time (min) and baseline-subtracted motility.
    T1, T2 : float     — fixed transition times (fold-relative minutes).

    Returns
    -------
    rss   : float      — residual sum of squares over all three segments.
    pfit  : np.ndarray — fitted curve evaluated at t (NaN on fit failure).
    """
    mask0 = t <= T1
    mask1 = (t > T1) & (t <= T2)
    mask2 = t > T2

    pfit = np.full_like(p, np.nan)

    # --- Phase 0: gamma rise -------------------------------------------------
    try:
        t0, p0 = t[mask0], p[mask0]
        if len(t0) < 3:
            return np.inf, pfit
        p0_max = p0.max() if p0.max() > 0 else 1.0
        popt0, _ = curve_fit(
            _gamma_rise, t0, p0,
            p0=[p0_max, 2.0, 2.0 / max(T1, 1)],
            bounds=([0, 0.5, 1e-4], [np.inf, 10, np.inf]),
            maxfev=2000)
        pfit[mask0] = _gamma_rise(t0, *popt0)
        f_T1 = float(_gamma_rise(np.array([T1]), *popt0)[0])
    except RuntimeError:
        return np.inf, pfit

    # --- Phase 2: exponential decay ------------------------------------------
    try:
        t2, p2 = t[mask2], p[mask2]
        if len(t2) < 2:
            # No phase-2 data: skip segment, use phase-0 value as anchor
            f_T2 = f_T1
            pfit[mask2] = f_T1  # flat; penalised if data exists
        else:
            f_T2_init = float(p2[0]) if p2[0] > 0 else f_T1 * 0.5
            popt2, _ = curve_fit(
                lambda t, f_T2, gamma: _exp_decay(t, f_T2, gamma, T2),
                t2, p2,
                p0=[f_T2_init, 0.01],
                bounds=([0, 1e-6], [np.inf, np.inf]),
                maxfev=2000)
            pfit[mask2] = _exp_decay(t2, *popt2, T2)
            f_T2 = float(popt2[0])
    except RuntimeError:
        return np.inf, pfit

    # --- Phase 1: linear interpolation between f(T1) and f(T2) ---------------
    t1_seg = t[mask1]
    if len(t1_seg) > 0 and T2 > T1:
        frac = (t1_seg - T1) / (T2 - T1)
        pfit[mask1] = f_T1 + frac * (f_T2 - f_T1)

    rss = float(np.nansum((p - pfit) ** 2))
    return rss, pfit


# ---------------------------------------------------------------------------
# Profile likelihood over (T1, T2) grid
# ---------------------------------------------------------------------------

def profile_likelihood(t, p, T1_grid, T2_grid):
    """Compute RSS surface over all valid (T1, T2) grid pairs.

    Returns
    -------
    rss_surface : np.ndarray  shape (len(T1_grid), len(T2_grid))
        RSS at each grid point; np.inf where T2 <= T1.
    """
    rss_surface = np.full((len(T1_grid), len(T2_grid)), np.inf)
    for i, T1 in enumerate(T1_grid):
        for j, T2 in enumerate(T2_grid):
            if T2 <= T1:
                continue
            rss, _ = fit_piecewise(t, p, T1, T2)
            rss_surface[i, j] = rss
    return rss_surface


def ci_from_surface(rss_surface, T1_grid, T2_grid, n_obs, ci=0.95):
    """Extract T1/T2 point estimates and marginal CIs from the RSS surface.

    Uses a likelihood-ratio threshold:
        RSS_threshold = RSS_min * (1 + chi2(2, ci) / (n_obs - 2))

    Parameters
    ----------
    rss_surface : np.ndarray  — shape (len(T1_grid), len(T2_grid)).
    T1_grid, T2_grid : np.ndarray — grid values in minutes.
    n_obs : int  — number of observations (for threshold scaling).
    ci : float   — confidence level (default 0.95).

    Returns
    -------
    T1_hat, T2_hat : float  — grid-point optima.
    T1_ci, T2_ci   : tuple  — (lo, hi) marginal confidence intervals.
    """
    rss_min = np.nanmin(rss_surface)
    if not np.isfinite(rss_min):
        return np.nan, np.nan, (np.nan, np.nan), (np.nan, np.nan)

    # Index of optimum
    idx = np.unravel_index(np.nanargmin(rss_surface), rss_surface.shape)
    T1_hat = float(T1_grid[idx[0]])
    T2_hat = float(T2_grid[idx[1]])

    # Likelihood-ratio CI threshold (2 parameters)
    delta = rss_min * chi2.ppf(ci, df=2) / max(n_obs - 2, 1)
    threshold = rss_min + delta
    in_region = rss_surface <= threshold

    # Marginal CI: range of T1 (T2) values with any point in the region
    T1_in = T1_grid[in_region.any(axis=1)]
    T2_in = T2_grid[in_region.any(axis=0)]

    T1_ci = (float(T1_in.min()), float(T1_in.max())) if len(T1_in) else (T1_hat, T1_hat)
    T2_ci = (float(T2_in.min()), float(T2_in.max())) if len(T2_in) else (T2_hat, T2_hat)

    return T1_hat, T2_hat, T1_ci, T2_ci


# ---------------------------------------------------------------------------
# Main mode
# ---------------------------------------------------------------------------

def run(
        data_dir: str,
        config: str,
        grid_step: int = 5,
        n_plot: int = 6,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Fit change-point model to all embryos; save summary and RSS surface plots."""
    if logger is None:
        logger = aux.setup_logging(data_dir, 'changepoint-model')

    cfg = configparser.ConfigParser()
    cfg.read(config)
    s = cfg['motility_fit']
    dt         = float(s['minutes_between_bursts'])
    fold_time  = int(s['fold_time_min'])
    cpt_thresh = int(s['cpt_thresh_min'])
    trange     = list(map(int, s['fit_time_range'].split(',')))

    fit_tmax_config = trange[1] - fold_time
    cpt_thresh_rel  = max(0, cpt_thresh - fold_time)

    P = np.load(aux.path_pixel_proportion(data_dir))
    n_burst = P.shape[1]
    Pmean = P.mean(axis=2)

    df = pd.read_csv(aux.path_fold_stage(data_dir))
    hatch_df = pd.read_csv(aux.path_hatch_index(data_dir))
    hatch_col = ('corr_hatch_burst_index'
                 if 'corr_hatch_burst_index' in hatch_df.columns
                 else 'hatch_burst_index')
    hatch_idx = hatch_df[hatch_col].to_numpy(dtype=int)
    fold_col  = ('corr_t_fold_burst'
                 if 'corr_t_fold_burst' in df.columns
                 else 't_fold_burst')

    COLS = ['embryo_idx',
            'T1_cp', 'T1_ci_lo', 'T1_ci_hi', 'T1_ci_width',
            'T2_cp', 'T2_ci_lo', 'T2_ci_hi', 'T2_ci_width']
    rows = []

    # Collect (embryo, surface, grids) for plotting
    plot_data = []

    for _, row in df.iterrows():
        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col])
        hdx = int(hatch_idx[idx])

        t_from_fold = dt * np.arange(n_burst - fdx)
        p_from_fold = Pmean[idx, fdx:].copy()
        hatch_time_rel = dt * (hdx - fdx)
        fit_tmax = min(fit_tmax_config, hatch_time_rel)

        tmax_cands = np.where(t_from_fold < fit_tmax)[0]
        if len(tmax_cands) == 0:
            logger.warning(f'Embryo {idx}: degenerate fit window, skipping')
            continue
        tmax_idx = int(tmax_cands[-1]) + 1
        t = t_from_fold[:tmax_idx]
        p = p_from_fold[:tmax_idx].copy()
        p = p - p.min()

        # Build grid from cpt_thresh to fit_tmax
        T1_grid = np.arange(cpt_thresh_rel, fit_tmax - grid_step, grid_step,
                            dtype=float)
        T2_grid = np.arange(cpt_thresh_rel + grid_step, fit_tmax, grid_step,
                            dtype=float)

        if len(T1_grid) < 2 or len(T2_grid) < 2:
            logger.warning(f'Embryo {idx}: grid too coarse for fit window, skipping')
            continue

        logger.info(f'Embryo {idx}: profile likelihood ({len(T1_grid)}×{len(T2_grid)} grid)')
        rss_surface = profile_likelihood(t, p, T1_grid, T2_grid)

        T1_hat, T2_hat, T1_ci, T2_ci = ci_from_surface(
            rss_surface, T1_grid, T2_grid, n_obs=len(t))

        logger.info(
            f'  T1={T1_hat:.1f} [{T1_ci[0]:.1f}, {T1_ci[1]:.1f}]  '
            f'T2={T2_hat:.1f} [{T2_ci[0]:.1f}, {T2_ci[1]:.1f}]'
        )

        rows.append([idx,
                     T1_hat, T1_ci[0], T1_ci[1], T1_ci[1] - T1_ci[0],
                     T2_hat, T2_ci[0], T2_ci[1], T2_ci[1] - T2_ci[0]])

        if len(plot_data) < n_plot:
            plot_data.append((idx, t, p, rss_surface, T1_grid, T2_grid,
                              T1_hat, T2_hat, T1_ci, T2_ci))

    if not rows:
        logger.warning('No embryos processed.')
        return

    summary = pd.DataFrame(rows, columns=COLS)

    # --- comparison summary --------------------------------------------------
    logger.info(
        f'T1: median={summary.T1_cp.median():.1f}  '
        f'median CI width={summary.T1_ci_width.median():.1f} min')
    logger.info(
        f'T2: median={summary.T2_cp.median():.1f}  '
        f'median CI width={summary.T2_ci_width.median():.1f} min')

    # --- figure: RSS surface heatmaps for first n_plot embryos ---------------
    ncols = min(n_plot, 3)
    nrows = int(np.ceil(len(plot_data) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4 * nrows),
                             squeeze=False)

    for k, (idx, t, p, surf, T1g, T2g, T1h, T2h, T1ci, T2ci) in enumerate(plot_data):
        ax = axes[k // ncols][k % ncols]
        finite_surf = np.where(np.isfinite(surf), surf, np.nan)
        im = ax.pcolormesh(T2g, T1g, finite_surf, shading='auto', cmap='viridis_r')
        plt.colorbar(im, ax=ax, label='RSS')

        # Confidence contour
        rss_min = np.nanmin(finite_surf)
        delta = rss_min * chi2.ppf(0.95, df=2) / max(len(t) - 2, 1)
        try:
            ax.contour(T2g, T1g, finite_surf,
                       levels=[rss_min + delta],
                       colors='white', linewidths=1.2)
        except Exception:
            pass

        ax.scatter([T2h], [T1h], color='red', s=40, zorder=5, label='optimum')
        ax.set_xlabel('T2 (min from fold)')
        ax.set_ylabel('T1 (min from fold)')
        ax.set_title(f'Embryo {idx}  T1={T1h:.0f} T2={T2h:.0f}')
        ax.legend(fontsize=7)

    # Hide unused axes
    for k in range(len(plot_data), nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    fig.suptitle('Change-point model: RSS surface (lower = better fit)\n'
                 'White contour = 95% likelihood-ratio CI', fontsize=12)
    fig.tight_layout()

    out_dir = Path(data_dir) / 'results' / 'changepoint_model'
    out_dir.mkdir(parents=True, exist_ok=True)

    fout_csv = out_dir / 'changepoint_summary.csv'
    summary.round(2).to_csv(fout_csv, index=False)
    logger.info(f'Saved: {fout_csv}')

    fout_svg = out_dir / 'changepoint_plots.svg'
    plt.savefig(fout_svg)
    logger.info(f'Saved: {fout_svg}')
    plt.close()
    print(fout_svg)


if __name__ == '__main__':
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__], isfunction)
             if not name.startswith('_')}

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('-m', '--mode',
                        choices=list(MODES.keys()),
                        required=True,
                        help='Function call')
    parser.add_argument('-d', '--data_dir',
                        dest='data_dir',
                        required=True,
                        help='Data directory')
    parser.add_argument('--config',
                        dest='config',
                        default=os.getenv('EMOTILITY_CFG'),
                        required=os.getenv('EMOTILITY_CFG') is None,
                        help='Path to .ini config file (default: $EMOTILITY_CFG)')
    parser.add_argument('--grid_step',
                        dest='grid_step',
                        type=int,
                        default=5,
                        help='Grid resolution in minutes (default: 5)')
    parser.add_argument('--n_plot',
                        dest='n_plot',
                        type=int,
                        default=6,
                        help='Number of embryos to include in surface plot (default: 6)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
