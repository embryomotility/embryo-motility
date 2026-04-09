#!/usr/bin/env python3
"""
@name: dev/transition_point_uncertainty.py
@description: Estimates per-embryo uncertainty of fitted transition points T1
and T2 via bootstrap resampling of (time, motility) pairs within each
embryo's fit window.  Aggregates bootstrap CIs across embryos and compares
the typical measurement uncertainty against the across-embryo population
spread.

Strategy
--------
For each embryo:
  1. Extract the (time, motility) pairs in the fit window [fold, min(hatch, tmax)].
  2. Draw B bootstrap resamples (with replacement), sort each by time.
  3. Refit the gamma model and locate T1/T2 for each resample.
  4. Report the per-embryo median and 95 % CI of T1/T2.

Aggregate:
  - CI width distribution across embryos (measurement uncertainty).
  - Population SD of median T1/T2 (biological + measurement variability).
  - Ratio: population SD / median CI width — if >> 1, biology dominates;
    if ~ 1, measurement noise dominates.

Output files (saved to <data_dir>/results/transition_point_uncertainty/)
------------------------------------------------------------------------
uncertainty_summary.csv   — per-embryo median, ci_lo, ci_hi for T1 and T2
uncertainty_plots.svg     — four-panel figure (see below)

Figure panels
-------------
  [0,0] T1 per-embryo median ± 95 % CI (sorted by median)
  [0,1] T2 per-embryo median ± 95 % CI (sorted by median)
  [1,0] T1 CI-width histogram vs population SD
  [1,1] T2 CI-width histogram vs population SD

Usage
-----
    python dev/transition_point_uncertainty.py -m run \\
        -d <data_dir> \\
        [--config <config.ini>]   # defaults to $EMOTILITY_CFG

    Optional:
        --n_boot  Number of bootstrap replicates (default: 1000)
        --ci      Confidence interval percentage (default: 95)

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

from embryo_motility import aux
from embryo_motility.models import gamma


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_transition_points(t, p, cpt_thresh, n_boot, rng):
    """Bootstrap T1 and T2 by resampling (t, p) pairs with replacement.

    Parameters
    ----------
    t, p : np.ndarray   — time (minutes from fold) and baseline-subtracted
                          motility, covering the fit window only.
    cpt_thresh : float  — minimum critical-point time (fold-relative minutes).
    n_boot : int        — number of bootstrap replicates.
    rng : np.random.Generator

    Returns
    -------
    T1_samples, T2_samples : np.ndarray
        Arrays of length <= n_boot; failed fits are excluded.
    """
    n = len(t)
    T1_samples, T2_samples = [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_b = t[idx]
        p_b = p[idx]

        # Sort by time so the model sees a plausible trace
        order = np.argsort(t_b)
        t_b, p_b = t_b[order], p_b[order]
        p_b = p_b - p_b.min()

        params = gamma.motion_fit_params(p_b, time=t_b)
        if np.all(params == 0):
            continue

        cpt = gamma.motion_critical_points(t_b, params)
        cpt = cpt[cpt > cpt_thresh]

        if len(cpt) >= 1:
            T1_samples.append(float(cpt[0]))
        if len(cpt) >= 2:
            T2_samples.append(float(cpt[1]))

    return np.array(T1_samples), np.array(T2_samples)


# ---------------------------------------------------------------------------
# Per-embryo fit window (mirrors run_embryo_motility_fit.py logic)
# ---------------------------------------------------------------------------

def extract_fit_window(t_from_fold, p_from_fold, fit_tmax, cpt_thresh):
    """Return (t, p, fit_flag) over the fitting window.

    Parameters
    ----------
    t_from_fold : np.ndarray  — time in minutes with fold at t[0] == 0.
    p_from_fold : np.ndarray  — mean motility starting at fold burst.
    fit_tmax : float          — upper time bound (fold-relative minutes).
    cpt_thresh : float        — minimum critical-point time (fold-relative).

    Returns
    -------
    t, p : np.ndarray   — fit-window arrays, baseline-subtracted.
    fit_flag : int      — 1 if window is degenerate, else 0.
    """
    tmax_candidates = np.where(t_from_fold < fit_tmax)[0]
    if len(tmax_candidates) == 0:
        return None, None, 1
    tmax_idx = int(tmax_candidates[-1]) + 1

    t = t_from_fold[:tmax_idx]
    p = p_from_fold[:tmax_idx].copy()
    p = p - p.min()
    return t, p, 0


def summarise_samples(samples, ci_pct):
    """Return (median, ci_lo, ci_hi) or (nan, nan, nan) if too few samples."""
    if len(samples) < 10:
        return np.nan, np.nan, np.nan
    lo = (100 - ci_pct) / 2
    hi = 100 - lo
    return (float(np.median(samples)),
            float(np.percentile(samples, lo)),
            float(np.percentile(samples, hi)))


# ---------------------------------------------------------------------------
# Main mode
# ---------------------------------------------------------------------------

def run(
        data_dir: str,
        config: str,
        n_boot: int = 1000,
        ci: float = 95,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Bootstrap T1/T2 uncertainty for all embryos and save summary + plots."""
    if logger is None:
        logger = aux.setup_logging(data_dir, 'transition-point-uncertainty')

    cfg = configparser.ConfigParser()
    cfg.read(config)
    s = cfg['motility_fit']
    dt         = float(s['minutes_between_bursts'])
    fold_time  = int(s['fold_time_min'])
    cpt_thresh = int(s['cpt_thresh_min'])
    trange     = list(map(int, s['fit_time_range'].split(',')))

    fit_tmax_config = trange[1] - fold_time          # fold-relative
    cpt_thresh_rel  = max(0, cpt_thresh - fold_time)  # fold-relative

    rng = np.random.default_rng(seed=0)

    P = np.load(aux.path_pixel_proportion(data_dir))
    n_burst = P.shape[1]
    Pmean = P.mean(axis=2)

    df = pd.read_csv(aux.path_fold_stage(data_dir))
    hatch_df = pd.read_csv(aux.path_hatch_index(data_dir))
    hatch_col = ('corr_hatch_burst_index'
                 if 'corr_hatch_burst_index' in hatch_df.columns
                 else 'hatch_burst_index')
    hatch_idx = hatch_df[hatch_col].to_numpy(dtype=int)
    fold_col = ('corr_t_fold_burst'
                if 'corr_t_fold_burst' in df.columns
                else 't_fold_burst')

    COLS = ['embryo_idx',
            'T1_median', 'T1_ci_lo', 'T1_ci_hi',
            'T2_median', 'T2_ci_lo', 'T2_ci_hi',
            'T1_ci_width', 'T2_ci_width']
    rows = []

    for _, row in df.iterrows():
        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col])
        hdx = int(hatch_idx[idx])

        t_from_fold = dt * np.arange(n_burst - fdx)
        p_from_fold = Pmean[idx, fdx:].copy()
        hatch_time_rel = dt * (hdx - fdx)
        fit_tmax = min(fit_tmax_config, hatch_time_rel)

        t, p, flag = extract_fit_window(t_from_fold, p_from_fold,
                                        fit_tmax, cpt_thresh_rel)
        if flag:
            logger.warning(f'Embryo {idx}: degenerate fit window, skipping')
            continue

        logger.info(f'Embryo {idx}: bootstrapping (n_boot={n_boot})')
        T1_samp, T2_samp = bootstrap_transition_points(
            t, p, cpt_thresh_rel, n_boot, rng)

        T1_med, T1_lo, T1_hi = summarise_samples(T1_samp, ci)
        T2_med, T2_lo, T2_hi = summarise_samples(T2_samp, ci)

        T1_width = T1_hi - T1_lo if np.isfinite(T1_hi) else np.nan
        T2_width = T2_hi - T2_lo if np.isfinite(T2_hi) else np.nan

        logger.info(
            f'  T1={T1_med:.1f} [{T1_lo:.1f}, {T1_hi:.1f}]  '
            f'T2={T2_med:.1f} [{T2_lo:.1f}, {T2_hi:.1f}]'
        )
        rows.append([idx, T1_med, T1_lo, T1_hi, T2_med, T2_lo, T2_hi,
                     T1_width, T2_width])

    if not rows:
        logger.warning('No embryos processed.')
        return

    summary = pd.DataFrame(rows, columns=COLS).dropna(
        subset=['T1_median', 'T2_median'])

    # --- population SDs (biological + measurement) --------------------------
    pop_sd_T1 = float(summary['T1_median'].std())
    pop_sd_T2 = float(summary['T2_median'].std())
    med_ci_T1 = float(summary['T1_ci_width'].median())
    med_ci_T2 = float(summary['T2_ci_width'].median())

    logger.info(f'Population SD  — T1: {pop_sd_T1:.1f} min  T2: {pop_sd_T2:.1f} min')
    logger.info(f'Median CI width — T1: {med_ci_T1:.1f} min  T2: {med_ci_T2:.1f} min')
    logger.info(f'Pop-SD / CI     — T1: {pop_sd_T1/med_ci_T1:.2f}  T2: {pop_sd_T2/med_ci_T2:.2f}')

    # --- figure -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for col, (tp, med_col, lo_col, hi_col, width_col, pop_sd, med_ci) in enumerate([
        ('T1', 'T1_median', 'T1_ci_lo', 'T1_ci_hi', 'T1_ci_width', pop_sd_T1, med_ci_T1),
        ('T2', 'T2_median', 'T2_ci_lo', 'T2_ci_hi', 'T2_ci_width', pop_sd_T2, med_ci_T2),
    ]):
        sub = summary.dropna(subset=[med_col]).sort_values(med_col).reset_index(drop=True)
        xs  = np.arange(len(sub))
        med = sub[med_col].to_numpy()
        lo  = sub[lo_col].to_numpy()
        hi  = sub[hi_col].to_numpy()

        # Panel: per-embryo CI
        ax = axes[0, col]
        ax.errorbar(xs, med,
                    yerr=[med - lo, hi - med],
                    fmt='o', markersize=4, color='steelblue',
                    ecolor='steelblue', elinewidth=1, capsize=2,
                    label=f'{ci:.0f}% CI')
        ax.set_xlabel('embryo (sorted by median)')
        ax.set_ylabel(f'{tp} (min from fold)')
        ax.set_title(f'{tp} — per-embryo bootstrap {ci:.0f}% CI  (n={len(sub)})')
        ax.legend(fontsize=9)

        # Panel: CI-width histogram vs population SD
        ax = axes[1, col]
        widths = sub[width_col].dropna().to_numpy()
        bin_min = np.floor(widths.min() / 5) * 5
        bin_max = np.ceil(widths.max() / 5) * 5
        bins = np.arange(bin_min, bin_max + 5, 5)
        ax.hist(widths, bins=bins, color='steelblue',
                edgecolor='white', linewidth=0.5, label='CI width')
        ax.axvline(med_ci, color='steelblue', linestyle='--', linewidth=1.5,
                   label=f'median CI = {med_ci:.1f} min')
        ax.axvline(pop_sd, color='tomato', linestyle='--', linewidth=1.5,
                   label=f'pop SD = {pop_sd:.1f} min')
        ratio = pop_sd / med_ci if med_ci > 0 else float('inf')
        ax.set_xlabel(f'{tp} CI width (min)')
        ax.set_ylabel('count')
        ax.set_title(f'{tp} — CI width distribution  (pop SD / med CI = {ratio:.2f})')
        ax.legend(fontsize=9)

    fig.suptitle(
        f'Transition-point bootstrap uncertainty  '
        f'({ci:.0f}% CI, B={n_boot}, n={len(summary)} embryos)',
        fontsize=13)
    fig.tight_layout()

    out_dir = Path(data_dir) / 'results' / 'transition_point_uncertainty'
    out_dir.mkdir(parents=True, exist_ok=True)

    fout_csv = out_dir / 'uncertainty_summary.csv'
    summary.round(2).to_csv(fout_csv, index=False)
    logger.info(f'Saved: {fout_csv}')

    fout_svg = out_dir / 'uncertainty_plots.svg'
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
    parser.add_argument('--n_boot',
                        dest='n_boot',
                        type=int,
                        default=1000,
                        help='Number of bootstrap replicates (default: 1000)')
    parser.add_argument('--ci',
                        dest='ci',
                        type=float,
                        default=95,
                        help='Confidence interval percentage (default: 95)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
