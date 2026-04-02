#!/usr/bin/env python3

"""
@name: run_embryo_hatch.py
@description: Detects embryo hatch times from proportion pixel change data using
a pre-trained classifier. For each embryo, applies the classifier to its
proportion-pixel-change trace and finds the first run of consecutive predicted
hatch frames. Saves a hatch-index array to disk.

Modes
-----
run  : Detect hatch times and save results to disk.
pipe : Pipeline mode with status logging (writes to pipe_status.csv).

Usage
-----
    python run_embryo_hatch.py -m run  -d <data_dir> [-c <config.ini>] [-t <image_type>]
    python run_embryo_hatch.py -m pipe -d <data_dir> [-c <config.ini>] [-t <image_type>]

Environment
-----------
EMOTILITY_CFG : Path to the default .ini config file (overridden by -c).

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging
import pickle
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import embryo_motility as em
from embryo_motility import config_parser
from embryo_motility.logging import update_pipe, setup_logger


def _find_consecutive_ones(arr: np.ndarray, num_ones: int = 5) -> int:
    """Return the index of the first run of *num_ones* consecutive predicted-hatch frames.

    Parameters
    ----------
    arr : np.ndarray, shape (N,)
        Binary prediction array (1 = hatch, 0 = not hatch).
    num_ones : int
        Minimum run length required to call a hatch.

    Returns
    -------
    int
        Index of the first frame in the first qualifying run, or -1 if none found.
    """
    template = np.ones(num_ones)
    for i in range(len(arr) - (num_ones - 1)):
        if np.all(arr[i:i + num_ones] == template):
            return i
    return -1


def run(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Detect hatch times and save results to disk.

    Loads the hatch classifier and proportion-pixel-change array, runs
    per-embryo inference, and writes one output file:

    * ``<data_dir>/processing/hatch_index.npy`` — hatch frame index per embryo.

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
    model_path = config_parser.path_model_hatch(cfg)
    
    if logger is None:
        logger = setup_logger(data_dir, 'embryo-hatch')

    logger.info(f'Loading hatch model: {model_path}')
    with open(model_path, 'rb') as f:
        clf = pickle.load(f)

    rois_path = em.path_rois(data_dir)
    logger.info(f'Loading rois: {rois_path}')
    num_embryos = np.load(rois_path).shape[0]
    hatch_idx = np.zeros(num_embryos, dtype=int)

    burst_size = None
    for i in tqdm(range(num_embryos), desc='Hatch::embryos'):
        norm_path = em.path_pixel_norm(i, data_dir)
        N = np.load(norm_path)
        if burst_size is None:
            num_bursts, burst_size = N.shape  # [num_bursts, burst_size]
        pred = clf.predict(N.flatten().reshape(-1, 1))
        hatch_idx[i] = _find_consecutive_ones(pred, num_ones=5)
    
    fout = em.path_hatch_index(data_dir)
    with open(fout, 'w') as f:
        f.write('embryo_idx,hatch_index,corr_hatch_index,hatch_burst_index,corr_hatch_burst_index\n')
        for i, idx in enumerate(hatch_idx):
            hatch_burst_idx = idx // burst_size
            f.write(f'{i},{idx},{idx},{hatch_burst_idx},{hatch_burst_idx}\n')
    logger.info(f'Saved hatch index to: {fout}')


def plot_hatch_validation(P: np.ndarray, hatch_idx: np.ndarray, hatch_burst_idx: np.ndarray, plot_path) -> list:
    """Plot proportion-pixel-change traces with vertical hatch-index markers and burst images.

    Parameters
    ----------
    P : np.ndarray, shape (N_embryos, N_frames)
        Proportion pixel change traces.
    hatch_idx : np.ndarray, shape (N_embryos,)
        Hatch frame index per embryo (-1 means no hatch detected).
    hatch_burst_idx : np.ndarray, shape (N_embryos,)
        Corrected hatch burst index per embryo (corr_hatch_burst_index).
    plot_path : str or Path
        Output file path (parent directory is created if needed).

    Returns
    -------
    list of Path
        Paths of saved figures.
    """
    burst_data = np.load(em.path_tmp_burst_data(), mmap_mode='r')
    burst_size = burst_data.shape[2]

    rows, cols_per_embryo = 5, 5
    page_size = rows * cols_per_embryo
    num_embryos = P.shape[0]
    plot_path = Path(plot_path)
    multi_page = num_embryos > page_size
    saved_paths = []

    for page_num, page_start in enumerate(range(0, num_embryos, page_size)):
        page_end = min(page_start + page_size, num_embryos)
        fig, axes = plt.subplots(rows, cols_per_embryo * 2, figsize=(20, 10))

        for ax in axes.flatten():
            ax.axis('off')

        for i, embryo_idx in enumerate(range(page_start, page_end)):
            row = i // cols_per_embryo
            col_pair = i % cols_per_embryo
            trace_ax = axes[row, col_pair * 2]
            img_ax = axes[row, col_pair * 2 + 1]

            hidx = hatch_idx[embryo_idx]
            burst_idx = hatch_burst_idx[embryo_idx]

            trace_start = burst_idx * burst_size
            trace_ax.axis('on')
            p = P[embryo_idx,:,:].mean(axis=1)
            trace_ax.plot(p, color='steelblue', linewidth=0.8)
            if hidx >= 0:
                trace_ax.axvline(x=burst_idx, color='red', linewidth=1.5, linestyle='--')
            trace_ax.set_title(f'Embryo {embryo_idx}  hatch={hidx}', fontsize=7)
            trace_ax.set_xticks([])
            trace_ax.set_yticks([])
            sub_burst_idx = hidx % burst_size 
            A = burst_data[embryo_idx, burst_idx, sub_burst_idx, :, :]
            img_ax.axis('on')
            img_ax.imshow(A, cmap='gray')
            img_ax.set_title(f'burst={burst_idx}', fontsize=7)
            img_ax.set_xticks([])
            img_ax.set_yticks([])

        plt.tight_layout()

        if multi_page:
            save_path = plot_path.with_stem(f'{plot_path.stem}_{page_num + 1}')
        else:
            save_path = plot_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths


def validate(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Plot proportion-pixel-change traces with hatch-index markers and save figures.

    Loads ``hatch_index.npy`` and ``proportion_pixel_change.npy`` from *data_dir*
    and writes validation plots to ``<data_dir>/validation/embryo_hatch.png``.

    Parameters
    ----------
    config : str
        Path to the ``.ini`` config file (unused, kept for CLI uniformity).
    image_type : str
        Section key within the config (unused, kept for CLI uniformity).
    data_dir : str
        Root data directory.
    **kwargs
        Ignored.
    """
    if logger is None: logger = setup_logger(data_dir, 'embryo-hatch')
    proportion_path = em.path_pixel_proportion(data_dir)
    P = np.load(proportion_path)

    hatch_path = em.path_hatch_index(data_dir)
    with open(hatch_path) as f:
        next(f)  # skip header
        rows = [line.split(',') for line in f]
    hatch_idx = np.array([int(r[2]) for r in rows])
    hatch_burst_idx = np.array([int(r[4]) for r in rows])

    plot_path = em.path_validation_hatch(data_dir)
    saved_paths = plot_hatch_validation(P, hatch_idx, hatch_burst_idx, plot_path)
    for f in saved_paths:
        logger.info(f'Saved validation to {f}')


def pipe(
        config: str,
        image_type: str,
        data_dir: str,
        pipe_status: str,
        pipe_tag: str,
        **kwargs) -> None:

    assert pipe_status is not None, "Path to pipe status is not specified, use --pipe_status"
    assert pipe_tag is not None, "Pipe tag is not specified, use --pipe_tag"

    logger = setup_logger(data_dir, 'embryo-hatch')
    logger.info("Initiating...")
    run(config, image_type, data_dir, logger=logger)
    validate(config, image_type, data_dir, logger=logger)
    update_pipe(pipe_status, pipe_tag, 'completed', 1)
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
                default='standard',
                required=False,
                help='Imaging type')

    parser.add_argument('-d', '--dir',
                dest='data_dir',
                action='store',
                default=None,
                required=True,
                help='Data directory')

    parser.add_argument('--pipe_status',
                dest='pipe_status',
                action='store',
                default=None,
                required=False,
                help='Path to pipe status file.')

    parser.add_argument('--pipe_tag',
                dest='pipe_tag',
                action='store',
                default=None,
                required=False,
                help='Pipe tag')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
