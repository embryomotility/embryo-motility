#!/usr/bin/env python3
"""
@name: test/motility_fit_fold_uncertainty.py
@description: Tests how sensitive fitted critical time points T1 and T2 are
to small perturbations of the fold time point.

For each embryo, the gamma model is fit five times — once at the annotated
fold burst index (reference) and once at each of four perturbed fold indices:

  PERTURBATIONS = [-2, -1, +1, +2]  bursts  (equivalent to -10, -5, +5, +10 min)

All five fits use identical logic; the only thing that changes is the burst
index used to anchor t = 0.

ΔT1 = T1(perturbed) − T1(reference)
ΔT2 = T2(perturbed) − T2(reference)

Output
------
<data_dir>/results/test_fold_uncertainty/fold_uncertainty.svg
    2 × 4 figure: rows = T1, T2; columns = each perturbation.
    Each panel shows a histogram of ΔT across embryos.

Usage
-----
    python test/motility_fit_fold_uncertainty.py -m run \\
        -d <data_dir> \\
        [--config <config.ini>]   # defaults to $EMOTILITY_CFG

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
import configparser
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from embryo_motility import aux
from embryo_motility.models import gamma


# ---------------------------------------------------------------------------
# Fold perturbation — THE ONLY THING that differs between the five fits
# ---------------------------------------------------------------------------

PERTURBATIONS = [-2, -1, +1, +2]   # in bursts; 1 burst = 5 min


def shift_fold(Pmean, idx, fdx, delta, n_burst, dt):
    """Return fold-anchored (t, p) arrays with fold shifted by *delta* bursts.

    Parameters
    ----------
    Pmean    : np.ndarray  — (N_embryos, N_bursts) mean motility array.
    idx      : int         — embryo index.
    fdx      : int         — original fold burst index.
    delta    : int         — burst offset applied to the fold (negative = earlier).
    n_burst  : int         — total number of bursts.
    dt       : float       — minutes per burst.

    Returns
    -------
    t_from_fold : np.ndarray  — time (minutes) with t=0 at perturbed fold.
    p_from_fold : np.ndarray  — motility trace starting at perturbed fold.
    valid       : bool        — False if the shifted index is out of bounds.
    """
    fdx_new = fdx + delta
    if fdx_new < 0 or fdx_new >= n_burst:
        return None, None, False
    t_from_fold = dt * np.arange(n_burst - fdx_new)
    p_from_fold = Pmean[idx, fdx_new:].copy()
    return t_from_fold, p_from_fold, True


# ---------------------------------------------------------------------------
# Core fitting — identical logic regardless of fold anchor
# ---------------------------------------------------------------------------

def fit_embryo(t, p, fit_tmax, cpt_thresh):
    """Fit gamma model and return (T1, T2, fit_flag).

    Parameters
    ----------
    t         : np.ndarray — time in minutes with fold at t[0] == 0.
    p         : np.ndarray — mean proportion pixel change, same length as *t*.
    fit_tmax  : float      — upper time limit of fit window (minutes from fold).
    cpt_thresh: float      — ignore critical points at or below this time (minutes).

    Returns
    -------
    T1, T2    : float      — critical time points (0.0 if not found).
    fit_flag  : int        — 0 = both found, 1 = one or both missing.
    """
    tmax_candidates = np.where(t < fit_tmax)[0]
    if len(tmax_candidates) == 0:
        return 0.0, 0.0, 1
    tmax_idx = int(tmax_candidates[-1]) + 1

    tfit = t[:tmax_idx]
    pfit = p[:tmax_idx]
    pfit = pfit - pfit.min()

    params = gamma.motion_fit_params(pfit, time=tfit)
    cpt    = gamma.motion_critical_points(tfit, params)
    cpt    = cpt[cpt > cpt_thresh]

    T1 = float(cpt[0]) if len(cpt) > 0 else 0.0
    T2 = float(cpt[1]) if len(cpt) > 1 else 0.0
    fit_flag = 0 if len(cpt) >= 2 else 1

    return T1, T2, fit_flag


# ---------------------------------------------------------------------------
# Main mode
# ---------------------------------------------------------------------------

def run(
        data_dir: str,
        config: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Fit at reference and perturbed fold times; plot ΔT1/ΔT2 histograms."""
    if logger is None:
        logger = aux.setup_logging(data_dir, 'motility-fit-fold-uncertainty')

    cfg = configparser.ConfigParser()
    cfg.read(config)
    s = cfg['motility_fit']
    dt         = float(s['minutes_between_bursts'])
    fold_time  = int(s['fold_time_min'])
    cpt_thresh = int(s['cpt_thresh_min'])
    trange     = list(map(int, s['fit_time_range'].split(',')))

    # Convert absolute-time config values to fold-relative minutes (fold = 0)
    fit_tmax_config = trange[1] - fold_time
    cpt_thresh      = max(0, cpt_thresh - fold_time)

    proportion_path = aux.path_pixel_proportion(data_dir)
    logger.info(f'Loading proportion pixel change: {proportion_path}')
    P = np.load(proportion_path)
    n_burst = P.shape[1]
    Pmean = P.mean(axis=2)

    fold_path = aux.path_fold_stage(data_dir)
    logger.info(f'Loading fold stage: {fold_path}')
    df = pd.read_csv(fold_path)

    hatch_path = aux.path_hatch_index(data_dir)
    logger.info(f'Loading hatch index: {hatch_path}')
    hatch_df = pd.read_csv(hatch_path)
    hatch_col = ('corr_hatch_burst_index'
                 if 'corr_hatch_burst_index' in hatch_df.columns
                 else 'hatch_burst_index')
    hatch_idx = hatch_df[hatch_col].to_numpy(dtype=int)
    fold_col = ('corr_t_fold_burst'
                if 'corr_t_fold_burst' in df.columns
                else 't_fold_burst')

    # results[delta] = list of (dT1, dT2) pairs
    delta_results = {d: [] for d in PERTURBATIONS}

    for _, row in df.iterrows():
        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col])
        hdx = int(hatch_idx[idx])

        # ----- REFERENCE FIT (delta = 0) ------------------------------------
        t_ref = dt * np.arange(n_burst - fdx)
        p_ref = Pmean[idx, fdx:].copy()
        hatch_time_rel = dt * (hdx - fdx)
        fit_tmax = min(fit_tmax_config, hatch_time_rel)

        if fit_tmax <= 0:
            logger.warning(f'Embryo {idx}: fit window <= 0, skipping')
            continue

        T1_ref, T2_ref, flag_ref = fit_embryo(t_ref, p_ref, fit_tmax, cpt_thresh)
        if flag_ref != 0:
            logger.info(f'Embryo {idx}: reference fit failed, skipping')
            continue

        logger.info(f'Embryo {idx}: T1_ref={T1_ref:.1f}  T2_ref={T2_ref:.1f}')

        # ----- PERTURBED FITS -----------------------------------------------
        for delta in PERTURBATIONS:
            t_pert, p_pert, valid = shift_fold(Pmean, idx, fdx, delta, n_burst, dt)
            if not valid:
                logger.warning(f'Embryo {idx}: delta={delta:+d} out of bounds, skipping')
                continue

            # Hatch time is fixed in real time; recalculate relative to new fold
            hatch_time_pert = dt * (hdx - (fdx + delta))
            fit_tmax_pert = min(fit_tmax_config, hatch_time_pert)

            if fit_tmax_pert <= 0:
                logger.warning(f'Embryo {idx}: delta={delta:+d} fit window <= 0, skipping')
                continue

            T1_pert, T2_pert, flag_pert = fit_embryo(
                t_pert, p_pert, fit_tmax_pert, cpt_thresh)

            if flag_pert != 0:
                logger.info(f'Embryo {idx}: delta={delta:+d} perturbed fit failed, skipping')
                continue

            dT1 = T1_pert - T1_ref
            dT2 = T2_pert - T2_ref
            delta_results[delta].append((dT1, dT2))

            logger.info(
                f'  delta={delta:+d}: T1={T1_pert:.1f} (Δ{dT1:+.1f})  '
                f'T2={T2_pert:.1f} (Δ{dT2:+.1f})'
            )

    # --- figure: 2 rows (T1, T2) × 4 columns (perturbations) ----------------
    BIN_WIDTH = 5  # minutes
    fig, axes = plt.subplots(2, len(PERTURBATIONS), figsize=(14, 7),
                             sharey='row')

    for col, delta in enumerate(PERTURBATIONS):
        pairs = delta_results[delta]
        dT1_arr = np.array([x[0] for x in pairs])
        dT2_arr = np.array([x[1] for x in pairs])
        label   = f'{delta:+d} bursts ({delta * dt:+.0f} min)'

        for row, (diff, tp) in enumerate([(dT1_arr, 'T1'), (dT2_arr, 'T2')]):
            ax = axes[row, col]
            if len(diff) == 0:
                ax.set_visible(False)
                continue

            d_min = np.floor(diff.min() / BIN_WIDTH) * BIN_WIDTH
            d_max = np.ceil(diff.max()  / BIN_WIDTH) * BIN_WIDTH
            # Ensure at least one bin even when all differences are zero
            if d_min == d_max:
                d_min -= BIN_WIDTH
                d_max += BIN_WIDTH
            bins = np.arange(d_min, d_max + BIN_WIDTH, BIN_WIDTH)

            ax.hist(diff, bins=bins, color='steelblue',
                    edgecolor='white', linewidth=0.5)
            ax.axvline(0, color='k', linestyle='--', linewidth=0.8)
            ax.axvline(float(np.mean(diff)), color='tomato',
                       linestyle='--', linewidth=1.2,
                       label=f'mean={np.mean(diff):+.1f}')
            ax.set_xlabel(f'Δ{tp} (min)', fontsize=10)
            if col == 0:
                ax.set_ylabel('count', fontsize=10)
            ax.set_title(f'{tp}  fold {label}\n(n={len(diff)})', fontsize=9)
            ax.legend(fontsize=8)

    fig.suptitle(
        'Effect of fold-time perturbation on T1 and T2\n'
        '(ΔT = T(perturbed) − T(reference))',
        fontsize=12)
    fig.tight_layout()

    out_dir = Path(data_dir) / 'results' / 'test_fold_uncertainty'
    out_dir.mkdir(parents=True, exist_ok=True)
    fout = out_dir / 'fold_uncertainty.svg'
    plt.savefig(fout)
    logger.info(f'Saved: {fout}')
    plt.close()
    print(fout)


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

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
