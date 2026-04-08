#!/usr/bin/env python3
"""
@name: run_embryo_motility_fit.py
@description: Fits gamma motility curves to per-embryo proportion-pixel-change
traces. For each embryo in fold_stage.csv, bins the trace into per-burst
means, fits the gamma model, extracts critical time points T1/T2, and
computes coefficient-of-variation across motion phases. Saves per-embryo
fit plots and a model_fit.csv to disk.

Modes
-----
run : Fit all embryos and save results to disk.

Usage
-----
    python run_embryo_motility_fit.py -m run \\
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
from typing import Optional
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from embryo_motility import aux
from embryo_motility.models import gamma


def run(
        data_dir: str,
        config: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Fit gamma motility curves for all embryos.

    For each embryo not flagged for QC, fits the gamma model over the
    fold→hatch interval, extracts critical time points T1/T2 and
    phase-averaged CVs, saves a diagnostic plot, and writes all fit
    parameters to model_fit.csv.

    Output files
    ------------
    * ``<data_dir>/results/motility_fit/mfit_<idx>.svg`` — per-embryo fit plot.
    * ``<data_dir>/processing/model_fit.csv`` — one row per embryo with columns:
      ``embryo_idx``, ``hatch_time``, ``A``, ``alpha``, ``beta``, ``B``,
      ``gamma``, ``T1``, ``T2``, ``cv0``, ``cv1``, ``cv2``, ``fit_flag``.
    """
    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-motility-fit')

    cfg = configparser.ConfigParser()
    cfg.read(config)
    s = cfg['motility_fit']
    dt          = float(s['minutes_between_bursts'])
    fold_time   = int(s['fold_time_min'])
    cpt_thresh  = int(s['cpt_thresh_min'])
    trange      = list(map(int, s['fit_time_range'].split(',')))
    plot_trange = list(map(int, s['plot_time_range'].split(',')))
    burst_size  = int(cfg['embryo_bf']['num_frames_per_burst'])
    period = burst_size - 1  # P-array frames per burst

    proportion_path = aux.path_pixel_proportion(data_dir)
    logger.info(f'Loading proportion pixel change: {proportion_path}')
    P = np.load(proportion_path)  # (N_embryos, N_bursts, N_frames_per_burst)

    n_burst = P.shape[1]
    Pmean = P.mean(axis=2)
    Pstd = P.std(axis=2)

    fold_path = aux.path_fold_stage(data_dir)
    logger.info(f'Loading fold stage: {fold_path}')
    df = pd.read_csv(fold_path)

    hatch_path = aux.path_hatch_index(data_dir)
    logger.info(f'Loading hatch index: {hatch_path}')
    hatch_df = pd.read_csv(hatch_path)
    col = 'corr_hatch_burst_index' if 'corr_hatch_burst_index' in hatch_df.columns else 'hatch_burst_index'
    hatch_idx = hatch_df[col].to_numpy(dtype=int)

    FIT_COLS = ['embryo_idx', 'hatch_time', 'A', 'alpha', 'beta', 'B', 'gamma',
                'T1', 'T2', 'cv0', 'cv1', 'cv2', 'fit_flag']
    rows = []
    fold_col = 'corr_t_fold_burst' if 'corr_t_fold_burst' in df.columns else 't_fold_burst'

    for _, row in df.iterrows():
        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col])
        hdx = int(hatch_idx[idx])

        logger.info(f'Fitting embryo {idx}')

        tmean = np.arange(n_burst)
        pmean = Pmean[idx]
        pstd  = Pstd[idx]

        tmean = dt * (tmean - fdx) + fold_time
        hatch_time = dt * (hdx - fdx) + fold_time

        rec = {c: 0.0 for c in FIT_COLS}
        rec['embryo_idx'] = idx
        rec['hatch_time'] = hatch_time

        tmin_candidates = np.where(tmean >= fold_time)[0]
        tmax_candidates = np.where(tmean < min(hatch_time, trange[1]))[0]
        if len(tmin_candidates) == 0 or len(tmax_candidates) == 0:
            logger.warning(f'Embryo {idx}: no valid fitting window, skipping')
            rec['fit_flag'] = 1
            rows.append(rec)
            continue
        tmin = int(tmin_candidates[0])
        tmax = int(tmax_candidates[-1]) + 1

        if tmin >= tmax:
            logger.warning(f'Embryo {idx}: fitting window is empty (tmin={tmin}, tmax={tmax}), skipping')
            rec['fit_flag'] = 1
            rows.append(rec)
            continue

        try:
            thatch = int(np.min(np.where(tmean >= hatch_time)[0]))
        except ValueError:
            thatch = len(tmean)

        pcv = pstd / np.maximum(pmean, 1e-10)

        p = pmean[tmin:tmax]
        pmean = pmean - p.min()
        p = p - p.min()
        tfit = tmean[tmin:tmax]

        params = gamma.motion_fit_params(p, time=tfit)
        pfit   = gamma.motion_fit(tfit, params)
        cpt    = gamma.motion_critical_points(tfit, params)
        cpt    = cpt[cpt > cpt_thresh]

        rec['A']     = params[0]
        rec['alpha'] = params[1]
        rec['beta']  = params[2]
        rec['B']     = params[3]
        rec['gamma'] = params[4]

        fit_flag = 0
        rec['T1'] = cpt[0] if len(cpt) > 0 else 0
        if len(cpt) == 0:
            fit_flag = 1
        rec['T2'] = cpt[1] if len(cpt) > 1 else 0
        if len(cpt) < 2:
            fit_flag = 1
        rec['fit_flag'] = fit_flag

        if fit_flag == 0:
            t1 = int(np.min(np.where(tmean > rec['T1'])[0]))
            t2 = int(np.min(np.where(tmean > rec['T2'])[0]))
            rec['cv0'] = pcv[tmin:t1].mean()
            rec['cv1'] = pcv[t1:t2].mean()
            rec['cv2'] = pcv[t2:thatch].mean()

        rows.append(rec)

        fig, _ax = plt.subplots(2, 1, figsize=(10, 10))
        ax = np.ravel(_ax)

        ax[0].errorbar(tmean, pmean, yerr=pstd, fmt='bo', markersize=4)
        ax[0].plot(tfit, pfit, 'r-')
        for cdx in cpt:
            ax[0].axvline(cdx, color='k', linestyle='--', alpha=0.5)
        txt = r'$f(t) = %1.2f\,t^{%1.2f}\,e^{-%1.2f t} + %1.2f\,x^{%1.2f}$' % tuple(params)
        ax[0].text(0.6, 0.9, txt, size=12, transform=ax[0].transAxes)
        txt = r'$T_1$=%1.1f  $T_2$=%1.1f' % (rec['T1'], rec['T2'])
        ax[0].text(0.6, 0.8, txt, size=12, transform=ax[0].transAxes)
        ax[0].set_xlim(plot_trange)
        ax[0].set_ylim([0, 1])
        ax[0].set_xlabel('time (min)', fontsize=12)
        ax[0].set_ylabel('motility (a.u.)', fontsize=12)

        ax[1].plot(tmean, pcv, 'bo')
        for cdx in cpt:
            ax[1].axvline(cdx, color='k', linestyle='--', alpha=0.5)
        ax[1].set_xlim(plot_trange)
        ax[1].set_ylim([0, 1])
        ax[1].set_xlabel('time (min)', fontsize=12)
        ax[1].set_ylabel('coefficient of variation', fontsize=12)

        fout = aux.path_plot_motility_fit(idx, data_dir)
        plt.savefig(fout)
        logger.info(f'Saved plot: {fout}')
        plt.close()

    fit_path = aux.path_model_fit(data_dir)
    pd.DataFrame(rows, columns=FIT_COLS).round(3).to_csv(fit_path, index=False)
    logger.info(f'Saved fit parameters to: {fit_path}')


if __name__ == "__main__":
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__], isfunction) if not name.startswith('_')}

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m', '--mode',
                        choices=list(MODES.keys()),
                        required=True,
                        help='Function call')

    parser.add_argument('-d', '--data_dir',
                        dest='data_dir',
                        required=True,
                        help='Data directory (outputs written here)')

    parser.add_argument('--config',
                        dest='config',
                        required=True,
                        help='Path to .ini config file')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
