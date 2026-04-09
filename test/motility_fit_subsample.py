#!/usr/bin/env python3
"""
@name: test/motility_fit_subsample.py
@description: Tests whether subsampling the motility trace from 5-min to
10-min intervals significantly changes fitted critical time points T1 and T2.

For each embryo, the gamma model is fit twice using identical logic — the
only difference is the temporal resolution of the input trace:

  FULL_STEP = 1  →  every burst   (5-min intervals)
  SUB_STEP  = 2  →  every 2nd burst (10-min intervals)

Both fits use burst arrays anchored at the fold time point (t = 0).

Output
------
<data_dir>/results/test_subsample/subsample_comparison.svg
    Two paired-plot subplots (T1, T2).  Left column = 5-min fit,
    right column = 10-min fit.  Lines connect the same embryo across
    sampling rates.

Usage
-----
    python test/motility_fit_subsample.py -m run \\
        -d <data_dir> \\
        --config <config.ini>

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
# Subsampling — THE ONLY THING that differs between the two fits
# ---------------------------------------------------------------------------

FULL_STEP = 1   # 5-min intervals  (every burst)
SUB_STEP  = 2   # 10-min intervals (every other burst)


def subsample(t, p, step):
    """Downsample burst arrays by *step*.

    Parameters
    ----------
    t, p : np.ndarray   — time (minutes from fold) and mean motility trace,
                          both starting at the fold burst (t[0] == 0).
    step : int          — 1 = full resolution, 2 = every other burst, etc.

    Returns
    -------
    t[::step], p[::step]
    """
    return t[::step], p[::step]


# ---------------------------------------------------------------------------
# Core fitting — identical logic regardless of sampling rate
# ---------------------------------------------------------------------------

def fit_embryo(t, p, fit_tmax, cpt_thresh):
    """Fit gamma model and return (T1, T2, fit_flag).

    Parameters
    ----------
    t : np.ndarray   — time in minutes with fold at t[0] == 0.
    p : np.ndarray   — mean proportion pixel change, same length as *t*.
    fit_tmax : float — upper time limit of the fit window (minutes from fold).
    cpt_thresh : int — ignore critical points at or below this time (minutes).

    Returns
    -------
    T1, T2 : float   — critical time points (0 if not found).
    fit_flag : int   — 0 = both found, 1 = one or both missing.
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
    """Fit at full and subsampled resolution; plot paired T1/T2 comparison."""
    if logger is None:
        logger = aux.setup_logging(data_dir, 'motility-fit-subsample')

    cfg = configparser.ConfigParser()
    cfg.read(config)
    s = cfg['motility_fit']
    dt         = float(s['minutes_between_bursts'])
    fold_time  = int(s['fold_time_min'])
    cpt_thresh = int(s['cpt_thresh_min'])
    trange     = list(map(int, s['fit_time_range'].split(',')))

    # Convert config values to fold-relative minutes (fold = 0)
    fit_tmax_config = trange[1] - fold_time
    cpt_thresh = max(0, cpt_thresh - fold_time)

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
    hatch_col = 'corr_hatch_burst_index' if 'corr_hatch_burst_index' in hatch_df.columns else 'hatch_burst_index'
    hatch_idx = hatch_df[hatch_col].to_numpy(dtype=int)

    fold_col = 'corr_t_fold_burst' if 'corr_t_fold_burst' in df.columns else 't_fold_burst'

    results = []  # (embryo_idx, T1_full, T2_full, T1_sub, T2_sub)

    for _, row in df.iterrows():
        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col])
        hdx = int(hatch_idx[idx])

        # Build fold-anchored time/motility arrays (t=0 at fold burst)
        n_post_fold = n_burst - fdx
        t_from_fold = dt * np.arange(n_post_fold)          # 0, dt, 2dt, ...
        p_from_fold = Pmean[idx, fdx:].copy()

        hatch_time_rel = dt * (hdx - fdx)
        fit_tmax = min(fit_tmax_config, hatch_time_rel)

        if fit_tmax <= 0:
            logger.warning(f'Embryo {idx}: fit window <= 0, skipping')
            continue

        # ----- FULL RESOLUTION (5 min) — FULL_STEP = 1 ---------------------
        T1_full, T2_full, flag_full = fit_embryo(
            *subsample(t_from_fold, p_from_fold, FULL_STEP),
            fit_tmax, cpt_thresh
        )

        # ----- SUBSAMPLED (10 min) — SUB_STEP = 2 --------------------------
        T1_sub, T2_sub, flag_sub = fit_embryo(
            *subsample(t_from_fold, p_from_fold, SUB_STEP),
            fit_tmax, cpt_thresh
        )

        logger.info(
            f'Embryo {idx}: '
            f'T1={T1_full:.1f}/{T1_sub:.1f}  '
            f'T2={T2_full:.1f}/{T2_sub:.1f}  '
            f'flags={flag_full}/{flag_sub}'
        )

        if flag_full == 0 and flag_sub == 0:
            results.append((idx, T1_full, T2_full, T1_sub, T2_sub))

    if not results:
        logger.warning('No embryos with successful fits at both resolutions.')
        return

    results = np.array(results)
    T1_full_arr = results[:, 1]
    T2_full_arr = results[:, 2]
    T1_sub_arr  = results[:, 3]
    T2_sub_arr  = results[:, 4]

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    BIN_WIDTH = 5  # minutes

    for col, (y_full, y_sub, title) in enumerate(zip(
            [T1_full_arr, T2_full_arr],
            [T1_sub_arr,  T2_sub_arr],
            ['T1', 'T2'])):

        ax_pair = axes[0, col]
        ax_hist = axes[1, col]

        # --- paired plot ---
        for yf, ys in zip(y_full, y_sub):
            ax_pair.plot([0, 1], [yf, ys], color='gray', alpha=0.4, linewidth=0.8)
        ax_pair.scatter(np.zeros(len(y_full)), y_full, color='steelblue',
                        zorder=3, label=f'5 min (n={len(y_full)})')
        ax_pair.scatter(np.ones(len(y_sub)),  y_sub,  color='tomato',
                        zorder=3, label='10 min')
        ax_pair.set_xticks([0, 1])
        ax_pair.set_xticklabels(['5 min', '10 min'])
        ax_pair.set_ylabel(f'{title} (min from fold)')
        ax_pair.set_title(title)
        ax_pair.legend(fontsize=9)

        # --- histogram of differences (10 min − 5 min) ---
        diff = y_sub - y_full
        diff_min = np.floor(diff.min() / BIN_WIDTH) * BIN_WIDTH
        diff_max = np.ceil(diff.max() / BIN_WIDTH) * BIN_WIDTH
        bins = np.arange(diff_min, diff_max + BIN_WIDTH, BIN_WIDTH)
        ax_hist.hist(diff, bins=bins, color='steelblue', edgecolor='white', linewidth=0.5)
        ax_hist.axvline(0, color='k', linestyle='--', linewidth=0.8)
        ax_hist.set_xlabel(f'\u0394{title} (10 min \u2212 5 min) [min]')
        ax_hist.set_ylabel('count')

    fig.suptitle('Effect of subsampling on critical time points\n'
                 f'(5 min vs 10 min intervals, n={len(results)} embryos)')
    fig.tight_layout()

    out_dir = Path(data_dir) / 'results' / 'test_subsample'
    out_dir.mkdir(parents=True, exist_ok=True)
    fout = out_dir / 'subsample_comparison.svg'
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
                        help='Path to .ini config file (default: $EMOTIVITY_CFG)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
