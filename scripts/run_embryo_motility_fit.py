#!/usr/bin/env python3
"""
@name: run_embryo_motility_fit.py
@description: Fits gamma motility curves to per-embryo proportion-pixel-change
traces. For each embryo in fold_stage.csv, bins the trace into per-burst
means, fits the gamma model, extracts critical time points T1/T2, and
computes coefficient-of-variation across motion phases. Saves per-embryo
fit plots and appends fit parameters back to fold_stage.csv.

Modes
-----
run  : Fit all embryos and save results to disk.
pipe : Pipeline mode with status logging (writes to pipe_status.csv).

Usage
-----
    python run_embryo_motility_fit.py -m run  -d <data_dir> [-c <config.ini>] [-t <image_type>]
    python run_embryo_motility_fit.py -m pipe -d <data_dir> [-c <config.ini>] [-t <image_type>]

Environment
-----------
EMOTILITY_CFG : Path to the default .ini config file (overridden by -c).

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
from pathlib import Path
import argparse
from inspect import getmembers, isfunction
from typing import Optional
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import embryo_motility as em
from embryo_motility import config_parser
from embryo_motility.logging import update_pipe, setup_logger
from embryo_motility.models import gamma


def run(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Fit gamma motility curves for all embryos and save results.

    Loads the proportion-pixel-change array, fold-stage table, and hatch-index
    array.  For each embryo not flagged for QC, bins the P-array into per-burst
    means, fits the gamma model over the fold→hatch interval, extracts critical
    time points T1/T2 and phase-averaged CVs, saves a diagnostic plot, and
    writes all fit parameters back to fold_stage.csv.

    Output files
    ------------
    * ``<data_dir>/results/motility_fit/mfit_<idx>.svg`` — per-embryo fit plot.
    * ``<data_dir>/processing/model_fit.csv`` — one row per embryo with columns:
      ``embryo_idx``, ``hatch_time``, ``A``, ``alpha``, ``beta``, ``B``,
      ``gamma``, ``T1``, ``T2``, ``cv0``, ``cv1``, ``cv2``, ``fit_flag``.

    Parameters
    ----------
    config : str
        Path to the ``.ini`` config file.
    image_type : str
        Section key within the config (e.g. ``'embryo_bf'``).
    data_dir : str
        Root data directory.
    **kwargs
        Ignored; absorbs extra arguments from ``argparse.Namespace``.
    """
    cfg = config_parser.config(config, image_type)
    fparams = config_parser.motility_fit_params(config)
    period = config_parser.burst_size(cfg) - 1  # P-array frames per burst

    if logger is None:
        logger = setup_logger(data_dir, 'embryo-motility-fit')

    proportion_path = em.path_pixel_proportion(data_dir)
    logger.info(f'Loading proportion pixel change: {proportion_path}')
    P = np.load(proportion_path)  # (N_embryos, N_frames)

    fold_path = em.path_fold_stage(data_dir)
    logger.info(f'Loading fold stage: {fold_path}')
    df = pd.read_csv(fold_path)  # read-only; results go to model_fit.csv

    hatch_path = em.path_hatch_index(data_dir)
    logger.info(f'Loading hatch index: {hatch_path}')
    hatch_df = pd.read_csv(hatch_path)
    col = 'corr_hatch_index' if 'corr_hatch_index' in hatch_df.columns else 'hatch_index'
    hatch_idx = hatch_df[col].to_numpy(dtype=int)  # (N_embryos,) frame index in P

    N = P.shape[1] // period  # number of complete bursts

    plot_tmpl = config_parser.path_plot_motility_fit(cfg)
    plot_dir = Path(data_dir) / Path(plot_tmpl).parent
    plot_dir.mkdir(parents=True, exist_ok=True)
    fout = str(Path(data_dir) / plot_tmpl)

    FIT_COLS = ['embryo_idx', 'hatch_time', 'A', 'alpha', 'beta', 'B', 'gamma',
                'T1', 'T2', 'cv0', 'cv1', 'cv2', 'fit_flag']
    rows = []
    fold_col = 'corr_t_fold_burst' if 'corr_t_fold_burst' in df.columns else 't_fold_burst'

    for _, row in df.iterrows():
        if row['flagged_for_qc']:
            continue

        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col]) * period   # fold frame index in P
        hdx = int(hatch_idx[idx])                  # hatch frame index in P

        logger.info(f'Fitting embryo {idx}')
        
        ## Claude: this needs to be moved

        # --- bin P into per-burst mean / std ---
        pmean = np.zeros(N - 1)
        pstd  = np.zeros(N - 1)
        tmean = np.zeros(N - 1)
        for i in range(N - 1):
            i0, i1 = i * period, (i + 1) * period
            pmean[i] = P[idx, i0:i1].mean()
            pstd[i]  = P[idx, i0:i1].std()
            tmean[i] = (i0 + i1) / 2.0  # mean frame index within burst

        # Convert frame indices → real time (minutes)
        tmean = fparams['dt'] * (tmean - fdx) + fparams['fold_time']
        hatch_time = fparams['dt'] * (hdx - fdx) + fparams['fold_time']

        rec = {c: 0.0 for c in FIT_COLS}
        rec['embryo_idx'] = idx
        rec['hatch_time'] = hatch_time

        # Select fitting window: fold_time → min(hatch_time, trange upper bound)
        tmin_candidates = np.where(tmean >= fparams['fold_time'])[0]
        tmax_candidates = np.where(tmean < min(hatch_time, fparams['trange'][1]))[0]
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

        # Coefficient of variation (computed on un-shifted pmean)
        pcv = pstd / np.maximum(pmean, 1e-10)

        # Baseline-subtract the fit window
        p = pmean[tmin:tmax]
        pmean = pmean - p.min()
        p = p - p.min()
        tfit = tmean[tmin:tmax]

        # --- fit gamma model ---
        params = gamma.motion_fit_params(p, time=tfit)
        pfit   = gamma.motion_fit(tfit, params)
        cpt    = gamma.motion_critical_points(tfit, params)
        cpt    = cpt[cpt > fparams['cpt_thresh']]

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

        # --- diagnostic plot ---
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
        ax[0].set_xlim(fparams['plot_trange'])
        ax[0].set_ylim([0, 1])
        ax[0].set_xlabel('time (min)', fontsize=12)
        ax[0].set_ylabel('motility (a.u.)', fontsize=12)

        ax[1].plot(tmean, pcv, 'bo')
        for cdx in cpt:
            ax[1].axvline(cdx, color='k', linestyle='--', alpha=0.5)
        ax[1].set_xlim(fparams['plot_trange'])
        ax[1].set_ylim([0, 1])
        ax[1].set_xlabel('time (min)', fontsize=12)
        ax[1].set_ylabel('coefficient of variation', fontsize=12)

        plt.savefig(fout % idx)
        logger.info(f'Saved plot: {fout % idx}')
        plt.close()

    fit_path = em.path_model_fit(data_dir)
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FIT_COLS).round(3).to_csv(fit_path, index=False)
    logger.info(f'Saved fit parameters to: {fit_path}')

def motility(
            config: str,
            image_type: str,
            data_dir: str,
            logger: Optional[logging.Logger] = None,
            **kwargs) -> None:
    """Fit gamma motility curves for all embryos using pre-shaped burst arrays.

    Expects the proportion-pixel-change array to be pre-shaped as
    ``(N_embryos, N_bursts, N_frames_per_burst)`` so that per-burst mean and
    std are computed vectorially before the per-embryo loop.  For each embryo
    not flagged for QC, fits the gamma model over the fold→hatch interval,
    extracts critical time points T1/T2 and phase-averaged CVs, saves a
    diagnostic plot, and writes all fit parameters to model_fit.csv.

    Output files
    ------------
    * ``<data_dir>/results/motility_fit/mfit_<idx>.svg`` — per-embryo fit plot.
    * ``<data_dir>/processing/model_fit.csv`` — one row per embryo with columns:
      ``embryo_idx``, ``hatch_time``, ``A``, ``alpha``, ``beta``, ``B``,
      ``gamma``, ``T1``, ``T2``, ``cv0``, ``cv1``, ``cv2``, ``fit_flag``.

    Parameters
    ----------
    config : str
        Path to the ``.ini`` config file.
    image_type : str
        Section key within the config (e.g. ``'embryo_bf'``).
    data_dir : str
        Root data directory.
    logger : logging.Logger, optional
        Logger instance; created if not provided.
    **kwargs
        Ignored; absorbs extra arguments from ``argparse.Namespace``.
    """
    cfg = config_parser.config(config, image_type)
    fparams = config_parser.motility_fit_params(config)
    period = config_parser.burst_size(cfg) - 1  # P-array frames per burst

    if logger is None:
        logger = setup_logger(data_dir, 'embryo-motility-fit')

    proportion_path = em.path_pixel_proportion(data_dir)
    logger.info(f'Loading proportion pixel change: {proportion_path}')
    P = np.load(proportion_path)  # (N_embryos, N_bursts, N_frames_per_burst)

    n_burst = P.shape[1]
    Pmean = P.mean(axis=2)
    Pstd = P.std(axis=2)


    fold_path = em.path_fold_stage(data_dir)
    logger.info(f'Loading fold stage: {fold_path}')
    df = pd.read_csv(fold_path)  # read-only; results go to model_fit.csv

    hatch_path = em.path_hatch_index(data_dir)
    logger.info(f'Loading hatch index: {hatch_path}')
    hatch_df = pd.read_csv(hatch_path)
    col = 'corr_hatch_index' if 'corr_hatch_index' in hatch_df.columns else 'hatch_index'
    hatch_idx = hatch_df[col].to_numpy(dtype=int)  # (N_embryos,) frame index in P

    N = P.shape[1] // period  # number of complete bursts

    FIT_COLS = ['embryo_idx', 'hatch_time', 'A', 'alpha', 'beta', 'B', 'gamma',
                'T1', 'T2', 'cv0', 'cv1', 'cv2', 'fit_flag']
    rows = []
    fold_col = 'corr_t_fold_burst' if 'corr_t_fold_burst' in df.columns else 't_fold_burst'

    for _, row in df.iterrows():
        if row['flagged_for_qc']:
            continue

        idx = int(row['embryo_idx'])
        fdx = int(row[fold_col])   # fold frame index in P
        hdx = int(hatch_idx[idx])  # hatch frame index in P

        logger.info(f'Fitting embryo {idx}')

        tmean = np.arange(n_burst)

        # --- per-burst mean / std (vectorised; replaces manual binning loop) ---
        pmean = Pmean[idx]   # (n_burst,)
        pstd  = Pstd[idx]    # (n_burst,)

        # Convert burst indices → real time (minutes)
        # Mid-point frame of burst i is i*period + period/2; fdx is in frame units
        tmean = fparams['dt'] * (tmean - fdx) + fparams['fold_time']
        hatch_time = fparams['dt'] * (hdx - fdx) + fparams['fold_time']

        rec = {c: 0.0 for c in FIT_COLS}
        rec['embryo_idx'] = idx
        rec['hatch_time'] = hatch_time

        # Select fitting window: fold_time → min(hatch_time, trange upper bound)
        tmin_candidates = np.where(tmean >= fparams['fold_time'])[0]
        tmax_candidates = np.where(tmean < min(hatch_time, fparams['trange'][1]))[0]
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

        # Coefficient of variation (computed on un-shifted pmean)
        pcv = pstd / np.maximum(pmean, 1e-10)

        # Baseline-subtract the fit window
        p = pmean[tmin:tmax]
        pmean = pmean - p.min()
        p = p - p.min()
        tfit = tmean[tmin:tmax]

        # --- fit gamma model ---
        params = gamma.motion_fit_params(p, time=tfit)
        pfit   = gamma.motion_fit(tfit, params)
        cpt    = gamma.motion_critical_points(tfit, params)
        cpt    = cpt[cpt > fparams['cpt_thresh']]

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

        # --- diagnostic plot ---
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
        ax[0].set_xlim(fparams['plot_trange'])
        ax[0].set_ylim([0, 1])
        ax[0].set_xlabel('time (min)', fontsize=12)
        ax[0].set_ylabel('motility (a.u.)', fontsize=12)

        ax[1].plot(tmean, pcv, 'bo')
        for cdx in cpt:
            ax[1].axvline(cdx, color='k', linestyle='--', alpha=0.5)
        ax[1].set_xlim(fparams['plot_trange'])
        ax[1].set_ylim([0, 1])
        ax[1].set_xlabel('time (min)', fontsize=12)
        ax[1].set_ylabel('coefficient of variation', fontsize=12)
        
        fout = em.path_plot_motility_fit(idx,data_dir)
        plt.savefig(fout)
        logger.info(f'Saved plot: {fout}')
        plt.close()

    fit_path = em.path_model_fit(data_dir)
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FIT_COLS).round(3).to_csv(fit_path, index=False)
    logger.info(f'Saved fit parameters to: {fit_path}')


def pipe(
        config: str,
        image_type: str,
        data_dir: str,
        pipe_log: str,
        pipe_tag: str,
        **kwargs) -> None:

    assert pipe_log is not None, "Path to pipe log is not specified, use --pipe_log"
    assert pipe_tag is not None, "Pipe tag is not specified, use --pipe_tag"

    logger = setup_logger(data_dir, 'embryo-motility-fit')
    logger.info("Initiating...")
    run(config, image_type, data_dir, logger=logger)
    update_pipe(pipe_log, pipe_tag, 'completed', 1)
    logger.info("Completed.")


if __name__ == "__main__":
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__]) if isfunction(obj)}

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m', '--mode',
                        action='store',
                        choices=list(MODES.keys()),
                        required=True,
                        help='Function call')

    parser.add_argument('-c', '--config',
                        dest='config',
                        action='store',
                        default=em.EMOTILITY_CFG,
                        required=False,
                        help='Path to .ini config file')

    parser.add_argument('-t', '--image_type',
                        dest='image_type',
                        action='store',
                        default='embryo_bf',
                        required=False,
                        help='Imaging type')

    parser.add_argument('-d', '--dir',
                        dest='data_dir',
                        action='store',
                        default=None,
                        required=True,
                        help='Data directory')

    parser.add_argument('--pipe_log',
                        dest='pipe_log',
                        action='store',
                        default=None,
                        required=False,
                        help='Path to pipe log file.')

    parser.add_argument('--pipe_tag',
                        dest='pipe_tag',
                        action='store',
                        default=None,
                        required=False,
                        help='Pipe tag')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
