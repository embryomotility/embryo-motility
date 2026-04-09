#!/usr/bin/env python3
"""
@name: dev/hierarchical_transition_points.py
@description: Two-stage empirical Bayes shrinkage estimator for T1 and T2.

Stage 1 (prerequisite): run dev/transition_point_uncertainty.py to produce
    <data_dir>/results/transition_point_uncertainty/uncertainty_summary.csv

Stage 2 (this script): treat each embryo's bootstrap median as a noisy
    observation of its true T1/T2 and apply the Gaussian conjugate update
    with a population-level prior estimated from the data (empirical Bayes).

    posterior_mean_i  = w_i * T_bootstrap_i + (1 − w_i) * mu_pop
    posterior_var_i   = 1 / (1/sigma_pop² + 1/sigma_i²)
    w_i               = sigma_pop² / (sigma_pop² + sigma_i²)

    sigma_i    ≈ CI_width_i / 3.92         (95 % CI ↔ ±1.96σ)
    sigma_pop² = max(0, Var(medians) − mean(sigma_i²))   [method of moments]

Embryos with wide bootstrap CIs (noisy fits) are shrunk strongly toward
the population mean; embryos with tight CIs retain their individual estimates.

Output files (saved to <data_dir>/results/hierarchical_transition_points/)
--------------------------------------------------------------------------
hierarchical_summary.csv
    Per-embryo columns: embryo_idx, T1/T2 bootstrap median + CI width,
    posterior mean + SD, shrinkage weight w, and flag for high-shrinkage
    embryos (w < 0.2).

hierarchical_plots.svg
    2 × 2 figure:
      [0,0] T1 — per-embryo bootstrap CI (grey) vs posterior CI (blue),
                  sorted by bootstrap median.
      [0,1] T2 — same.
      [1,0] T1 — shrinkage weight w histogram.
      [1,1] T2 — shrinkage weight w histogram.

Usage
-----
    python dev/hierarchical_transition_points.py -m run \\
        -d <data_dir> \\
        [--ci 95]          # CI percentage used in bootstrap (default: 95)

    Requires: <data_dir>/results/transition_point_uncertainty/uncertainty_summary.csv

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import os
import argparse
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from embryo_motility import aux


# ---------------------------------------------------------------------------
# Empirical Bayes core
# ---------------------------------------------------------------------------

def method_of_moments_sigma_pop(medians: np.ndarray,
                                 sigma_i: np.ndarray) -> float:
    """Estimate population SD using method-of-moments correction.

    Var(observed medians) = sigma_pop² + mean(sigma_i²)
    so: sigma_pop² = max(0, Var(medians) − mean(sigma_i²))

    The max(0, …) clamp handles the case where measurement noise alone
    accounts for all observed spread.
    """
    var_obs   = float(np.var(medians, ddof=1))
    var_noise = float(np.mean(sigma_i ** 2))
    return float(np.sqrt(max(0.0, var_obs - var_noise)))


def gaussian_posterior(medians: np.ndarray,
                        sigma_i: np.ndarray,
                        mu_pop: float,
                        sigma_pop: float):
    """Compute posterior means, SDs, and shrinkage weights.

    Parameters
    ----------
    medians  : per-embryo bootstrap medians (likelihood means).
    sigma_i  : per-embryo likelihood SDs (≈ CI_width / 3.92).
    mu_pop   : population prior mean.
    sigma_pop: population prior SD (from method-of-moments).

    Returns
    -------
    post_mean, post_sd, w : np.ndarray
        Posterior means, posterior SDs, shrinkage weights.
        When sigma_pop == 0 all embryos collapse to mu_pop.
    """
    if sigma_pop == 0.0:
        post_mean = np.full_like(medians, mu_pop)
        post_sd   = np.zeros_like(medians)
        w         = np.zeros_like(medians)
        return post_mean, post_sd, w

    var_pop  = sigma_pop ** 2
    var_i    = sigma_i ** 2

    # shrinkage weight toward individual estimate
    w = var_pop / (var_pop + var_i)

    post_mean = w * medians + (1.0 - w) * mu_pop
    post_var  = 1.0 / (1.0 / var_pop + 1.0 / var_i)
    post_sd   = np.sqrt(post_var)

    return post_mean, post_sd, w


# ---------------------------------------------------------------------------
# Main mode
# ---------------------------------------------------------------------------

HIGH_SHRINKAGE_THRESHOLD = 0.2   # flag embryos with w < this value


def run(
        data_dir: str,
        ci: float = 95,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Apply empirical Bayes shrinkage to bootstrap T1/T2 estimates."""
    if logger is None:
        logger = aux.setup_logging(data_dir, 'hierarchical-transition-points')

    bootstrap_csv = (Path(data_dir) / 'results'
                     / 'transition_point_uncertainty' / 'uncertainty_summary.csv')
    if not bootstrap_csv.exists():
        raise FileNotFoundError(
            f'Bootstrap summary not found: {bootstrap_csv}\n'
            'Run dev/transition_point_uncertainty.py first.')

    df = pd.read_csv(bootstrap_csv).dropna(subset=['T1_median', 'T2_median'])
    logger.info(f'Loaded bootstrap summary: {bootstrap_csv}  (n={len(df)})')

    # CI width → per-embryo likelihood SD
    # 95% CI ≈ ±1.96σ → width ≈ 3.92σ  (divisor = 2 * z_{ci/2})
    from scipy.stats import norm
    divisor = 2 * float(norm.ppf(0.5 + ci / 200))

    rows = []

    for tp, med_col, width_col in [
        ('T1', 'T1_median', 'T1_ci_width'),
        ('T2', 'T2_median', 'T2_ci_width'),
    ]:
        medians  = df[med_col].to_numpy(dtype=float)
        ci_width = df[width_col].to_numpy(dtype=float)
        sigma_i  = ci_width / divisor

        mu_pop    = float(np.mean(medians))
        sigma_pop = method_of_moments_sigma_pop(medians, sigma_i)

        logger.info(
            f'{tp}: mu_pop={mu_pop:.1f}  sigma_pop(MoM)={sigma_pop:.1f}  '
            f'mean(sigma_i)={np.mean(sigma_i):.1f}'
        )

        post_mean, post_sd, w = gaussian_posterior(
            medians, sigma_i, mu_pop, sigma_pop)

        post_ci_width = 2 * divisor / 2 * post_sd   # approximate posterior 95% CI
        # More precisely: posterior CI width = 2 * z_half * post_sd
        # Use same z as input CI
        z_half = divisor / 2
        post_ci_width = 2 * z_half * post_sd

        logger.info(
            f'  Median bootstrap CI: {np.median(ci_width):.1f} min  →  '
            f'Median posterior CI: {np.median(post_ci_width):.1f} min'
        )

        high_shrinkage = (w < HIGH_SHRINKAGE_THRESHOLD).astype(int)
        n_flagged = int(high_shrinkage.sum())
        if n_flagged:
            flagged_idx = df['embryo_idx'].to_numpy()[high_shrinkage.astype(bool)]
            logger.warning(
                f'{tp}: {n_flagged} embryo(s) with w < {HIGH_SHRINKAGE_THRESHOLD} '
                f'(high shrinkage): {flagged_idx.tolist()}'
            )

        for i, row in enumerate(df.itertuples(index=False)):
            rows.append({
                'embryo_idx':         int(row.embryo_idx),
                'tp':                 tp,
                'bootstrap_median':   float(medians[i]),
                'bootstrap_ci_width': float(ci_width[i]),
                'sigma_i':            float(sigma_i[i]),
                'mu_pop':             mu_pop,
                'sigma_pop':          sigma_pop,
                'post_mean':          float(post_mean[i]),
                'post_sd':            float(post_sd[i]),
                'post_ci_width':      float(post_ci_width[i]),
                'shrinkage_w':        float(w[i]),
                'high_shrinkage':     int(high_shrinkage[i]),
            })

    summary = pd.DataFrame(rows)

    # --- figure ---------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for col, tp in enumerate(['T1', 'T2']):
        sub = summary[summary['tp'] == tp].copy()
        sub = sub.sort_values('bootstrap_median').reset_index(drop=True)
        xs  = np.arange(len(sub))

        # Panel [0, col]: bootstrap CI vs posterior CI
        ax = axes[0, col]
        z_half = divisor / 2

        # Bootstrap CI (grey)
        bmed = sub['bootstrap_median'].to_numpy()
        bw   = sub['bootstrap_ci_width'].to_numpy()
        ax.errorbar(xs - 0.15, bmed,
                    yerr=bw / 2,
                    fmt='o', markersize=4,
                    color='grey', ecolor='grey',
                    elinewidth=1, capsize=2, label='Bootstrap 95% CI')

        # Posterior CI (blue)
        pmed = sub['post_mean'].to_numpy()
        pw   = sub['post_ci_width'].to_numpy()
        ax.errorbar(xs + 0.15, pmed,
                    yerr=pw / 2,
                    fmt='s', markersize=4,
                    color='steelblue', ecolor='steelblue',
                    elinewidth=1, capsize=2, label='Posterior 95% CI')

        # Flag high-shrinkage embryos
        flagged = sub[sub['high_shrinkage'] == 1]
        if len(flagged):
            ax.scatter(flagged.index, flagged['post_mean'],
                       marker='*', s=80, color='tomato', zorder=5,
                       label=f'high shrinkage (w<{HIGH_SHRINKAGE_THRESHOLD})')

        ax.set_xlabel('embryo (sorted by bootstrap median)')
        ax.set_ylabel(f'{tp} (min from fold)')
        mu  = sub['mu_pop'].iloc[0]
        sig = sub['sigma_pop'].iloc[0]
        ax.set_title(
            f'{tp} — bootstrap vs posterior  '
            f'(μ_pop={mu:.0f}, σ_pop={sig:.0f} min,  n={len(sub)})'
        )
        ax.legend(fontsize=9)

        # Panel [1, col]: shrinkage weight histogram
        ax = axes[1, col]
        w_vals = sub['shrinkage_w'].to_numpy()
        ax.hist(w_vals, bins=np.arange(0, 1.05, 0.05),
                color='steelblue', edgecolor='white', linewidth=0.5)
        ax.axvline(HIGH_SHRINKAGE_THRESHOLD, color='tomato',
                   linestyle='--', linewidth=1.2,
                   label=f'high-shrinkage threshold (w={HIGH_SHRINKAGE_THRESHOLD})')
        ax.set_xlabel('shrinkage weight  w  (1 = individual, 0 = pop mean)')
        ax.set_ylabel('count')
        ax.set_title(f'{tp} — shrinkage weight distribution')
        ax.legend(fontsize=9)

    fig.suptitle(
        f'Empirical Bayes shrinkage: bootstrap → posterior  '
        f'({ci:.0f}% CI,  n={len(sub)} embryos)',
        fontsize=13)
    fig.tight_layout()

    out_dir = Path(data_dir) / 'results' / 'hierarchical_transition_points'
    out_dir.mkdir(parents=True, exist_ok=True)

    fout_csv = out_dir / 'hierarchical_summary.csv'
    summary.round(3).to_csv(fout_csv, index=False)
    logger.info(f'Saved: {fout_csv}')

    fout_svg = out_dir / 'hierarchical_plots.svg'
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
    parser.add_argument('--ci',
                        dest='ci',
                        type=float,
                        default=95,
                        help='CI percentage used in the bootstrap summary (default: 95)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
