#!/usr/bin/env python3

"""
@name: run_embryo_hatch.py
@description: Detects embryo hatch times from proportion pixel change data using
a pre-trained classifier. For each embryo, applies the classifier to its
proportion-pixel-change trace and finds the first run of consecutive predicted
hatch frames. Saves a hatch-index CSV to disk.

Modes
-----
run      : Detect hatch times and save results to disk.
validate : Regenerate validation plots from saved predictions.

Usage
-----
    python run_embryo_hatch.py -m run \\
        -d <data_dir> \\
        --model_path <hatch_clf.pkl>

    python run_embryo_hatch.py -m validate \\
        -d <data_dir> \\
        --burst_data <burst_data.npy>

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

from embryo_motility import aux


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
        data_dir: str,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Detect hatch times and save results to disk.

    Loads the hatch classifier and per-embryo pixel-norm arrays, runs
    inference, and writes one output file:

    * ``<data_dir>/processing/hatch_index.csv``

    Parameters
    ----------
    data_dir : str
        Root data directory.
    model_path : str
        Path to the pickled hatch classifier.
    """
    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-hatch')

    logger.info(f'Loading hatch model: {model_path}')
    with open(model_path, 'rb') as f:
        clf = pickle.load(f)

    rois_path = aux.path_rois(data_dir)
    logger.info(f'Loading rois: {rois_path}')
    num_embryos = np.load(rois_path).shape[0]
    hatch_idx = np.zeros(num_embryos, dtype=int)

    burst_size = None
    for i in tqdm(range(num_embryos), desc='Hatch::embryos'):
        norm_path = aux.path_pixel_norm(i, data_dir)
        N = np.load(norm_path)
        if burst_size is None:
            num_bursts, burst_size = N.shape
        pred = clf.predict(N.flatten().reshape(-1, 1))
        hatch_idx[i] = _find_consecutive_ones(pred, num_ones=5)

    fout = aux.path_hatch_index(data_dir)
    with open(fout, 'w') as f:
        f.write('embryo_idx,hatch_index,corr_hatch_index,hatch_burst_index,corr_hatch_burst_index\n')
        for i, idx in enumerate(hatch_idx):
            hatch_burst_idx = idx // burst_size
            f.write(f'{i},{idx},{idx},{hatch_burst_idx},{hatch_burst_idx}\n')
    logger.info(f'Saved hatch index to: {fout}')


def _plot_hatch_validation(
        P: np.ndarray,
        hatch_idx: np.ndarray,
        hatch_burst_idx: np.ndarray,
        plot_path,
        burst_data: str) -> list:
    burst_arr = np.load(burst_data, mmap_mode='r')
    burst_size = burst_arr.shape[2]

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

            trace_ax.axis('on')
            p = P[embryo_idx, :, :].mean(axis=1)
            trace_ax.plot(p, color='steelblue', linewidth=0.8)
            if hidx >= 0:
                trace_ax.axvline(x=burst_idx, color='red', linewidth=1.5, linestyle='--')
            trace_ax.set_title(f'Embryo {embryo_idx}  hatch={hidx}', fontsize=7)
            trace_ax.set_xticks([])
            trace_ax.set_yticks([])

            sub_burst_idx = hidx % burst_size
            A = burst_arr[embryo_idx, burst_idx, sub_burst_idx, :, :]
            img_ax.axis('on')
            img_ax.imshow(A, cmap='gray')
            img_ax.set_title(f'burst={burst_idx}', fontsize=7)
            img_ax.set_xticks([])
            img_ax.set_yticks([])

        plt.tight_layout()
        save_path = plot_path.with_stem(f'{plot_path.stem}_{page_num + 1}') if multi_page else plot_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths


def validate(
        data_dir: str,
        burst_data: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Regenerate validation plots from saved predictions.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    burst_data : str
        Path to burst data .npy array [N, T, burst_size, H, W].
    """
    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-hatch')

    P = np.load(aux.path_pixel_proportion(data_dir))

    hatch_path = aux.path_hatch_index(data_dir)
    with open(hatch_path) as f:
        next(f)  # skip header
        rows = [line.split(',') for line in f]
    hatch_idx = np.array([int(r[2]) for r in rows])
    hatch_burst_idx = np.array([int(r[4]) for r in rows])

    plot_path = aux.path_validation_hatch(data_dir)
    saved_paths = _plot_hatch_validation(P, hatch_idx, hatch_burst_idx, plot_path, burst_data)
    for f in saved_paths:
        logger.info(f'Saved validation to {f}')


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

    parser.add_argument('--model_path',
                        dest='model_path',
                        required=False,
                        default=None,
                        help='Path to pickled hatch classifier (required for run mode)')

    parser.add_argument('--burst_data',
                        dest='burst_data',
                        required=False,
                        default=None,
                        help='Path to burst data .npy array [N, T, burst_size, H, W] (required for validate mode)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
